"""1: stylize a live-action storyboard frame into an anime-style frame, locally on CPU (task TASK-022).

Spec: wiki concepts/layer-1-look-lock and concepts/input-paths.

The generator is a pluggable backend. The intended one is FastSD CPU (OpenVINO, LCM-LoRA, img2img + ControlNet LineArt);
it is a separate program with its own install, so it is driven as a command: the template in `--command` (or the
LVE_FASTSD_CMD environment variable) is run with {input} {control} {output} {prompt} {strength} {steps} {width} {height}
filled in, and must leave the stylized image at {output}. Write paths in the template with forward slashes (the template is split
like a POSIX shell line, so backslashes would be eaten). The tool does not guess another program's command line.

What this module owns and tests:
  * the frame is scaled to at most 768 px on its long side (sides a multiple of 8, what the diffusion models need);
  * the LineArt control image (white lines on black) is made here with OpenCV, so the structure of the shot is fixed
    by the real frame and not left to the model;
  * the checkpoint and its LICENSE are recorded with the result, and a generator run without them is refused
    (free-local-only-stack: nothing enters the pipeline with an unknown licence);
  * the run time is measured against the budget, and the result is checked for size.

A built-in `cartoon` backend (bilateral flattening + colour quantisation + ink lines) needs no model. It is a stand-in so
the rest of the pipeline can be exercised, not the anime look itself, and the record says so.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.project import append_event, resolve_project, sha256_file
from layered_engine.contracts import selected

MAX_SIDE = 768
BUDGET_SECONDS = 300          # "a few minutes at most" for one 768 px frame on the E14
DEFAULT_PROMPT = "anime style, clean line art, flat colours, cel shading, detailed background"
DEFAULT_STRENGTH = 0.6        # img2img denoising strength: lower keeps the photograph, higher draws more freely
DEFAULT_STEPS = 4             # LCM-LoRA needs 2-8 steps
ENV_COMMAND = "LVE_FASTSD_CMD"


def fit_size(width: int, height: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Size with the long side at most `max_side` and both sides a multiple of 8."""
    scale = min(1.0, max_side / max(width, height))
    return max(8, int(width * scale) // 8 * 8), max(8, int(height * scale) // 8 * 8)


def lineart(bgr: np.ndarray) -> np.ndarray:
    """ControlNet LineArt control image: white lines on black, from the frame's own edges."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 40, 7)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 9, 6)
    lines = cv2.bitwise_not(edges)
    lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))      # drop single-pixel noise
    return cv2.cvtColor(lines, cv2.COLOR_GRAY2BGR)


# -- backends -----------------------------------------------------------------------------------------------------

class CartoonBackend:
    """No model: flat colour regions and ink lines. A pipeline stand-in, not the anime look."""

    name = "cartoon"
    generative = False

    def run(self, image: np.ndarray, control: np.ndarray, prompt: str, strength: float, steps: int) -> np.ndarray:
        flat = image
        for _ in range(3):
            flat = cv2.bilateralFilter(flat, 9, 40, 9)
        levels = 8
        quant = (flat.astype(np.float32) // (256 // levels) * (256 // levels) + (256 // levels) // 2).astype(np.uint8)
        ink = cv2.GaussianBlur(control[..., 0], (3, 3), 0).astype(np.float32) / 255.0
        return np.clip(quant.astype(np.float32) * (1.0 - 0.85 * ink[..., None]), 0, 255).astype(np.uint8)


class CommandBackend:
    """FastSD CPU (or any program with the same contract) run as a command line."""

    generative = True

    def __init__(self, template: str | None = None, name: str = "fastsd-cpu", timeout: int = 3600):
        self.template = template or os.environ.get(ENV_COMMAND)
        self.name = name
        self.timeout = timeout
        if not self.template:
            raise UserError(f"no stylizer command: install FastSD CPU (MIT, github.com/rupeshs/fastsdcpu), then give its command "
                            f"line with --command or {ENV_COMMAND}, using the placeholders {{input}} {{control}} "
                            f"{{output}} {{prompt}} {{strength}} {{steps}} {{width}} {{height}}")

    def run(self, image: np.ndarray, control: np.ndarray, prompt: str, strength: float, steps: int) -> np.ndarray:
        h, w = image.shape[:2]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cv2.imwrite(str(tmp / "input.png"), image)
            cv2.imwrite(str(tmp / "control.png"), control)
            values = {"input": str(tmp / "input.png"), "control": str(tmp / "control.png"), "output": str(tmp / "output.png"),
                      "prompt": prompt, "strength": strength, "steps": steps, "width": w, "height": h}
            args = [part.format(**values) for part in shlex.split(self.template)]
            try:
                done = subprocess.run(args, capture_output=True, text=True, timeout=self.timeout)
            except FileNotFoundError as exc:
                raise UserError(f"cannot run the stylizer {args[0]!r}: {exc}") from exc
            except subprocess.TimeoutExpired as exc:
                raise UserError(f"the stylizer did not finish within {self.timeout} s") from exc
            if done.returncode != 0:
                raise UserError(f"the stylizer failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}")
            out = cv2.imread(str(tmp / "output.png"), cv2.IMREAD_COLOR)
            if out is None:
                raise UserError("the stylizer finished but wrote no readable image to {output}")
            return out


def make_backend(kind: str, command: str | None = None):
    if kind == "cartoon":
        return CartoonBackend()
    if kind == "fastsd":
        return CommandBackend(command)
    raise UserError(f"unknown stylize backend {kind!r}: choose fastsd or cartoon")


# -- running ------------------------------------------------------------------------------------------------------

def stylize_frame(bgr: np.ndarray, backend, prompt: str = DEFAULT_PROMPT, strength: float = DEFAULT_STRENGTH,
                  steps: int = DEFAULT_STEPS, max_side: int = MAX_SIDE) -> dict:
    """{image, control, size, seconds} for one frame."""
    if not 0.0 < strength <= 1.0:
        raise UserError("strength must be above 0 and at most 1")
    h, w = bgr.shape[:2]
    size = fit_size(w, h, max_side)
    small = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    control = lineart(small)
    t0 = time.perf_counter()
    out = backend.run(small, control, prompt, strength, steps)
    seconds = round(time.perf_counter() - t0, 2)
    if out.shape[:2] != (size[1], size[0]):
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA if out.shape[1] > size[0] else cv2.INTER_CUBIC)
    return {"image": out, "control": control, "size": list(size), "seconds": seconds}


def stylize_shot(project_dir: Path, shot_id: str, backend, checkpoint: str | None = None, license_text: str | None = None,
                 license_url: str | None = None, prompt: str = DEFAULT_PROMPT, strength: float = DEFAULT_STRENGTH,
                 steps: int = DEFAULT_STEPS, frame: int | None = None) -> dict:
    """Stylize a shot's storyboard frame into shots/<id>/look/stylized_vNNN/first_frame.png (+ stylize.json)."""
    project_dir = Path(project_dir)
    generative = getattr(backend, "generative", True)
    if generative and not (checkpoint and license_text):
        raise UserError("record the checkpoint and its licence before generating: pass --checkpoint <name or file> and "
                        "--license <licence of that checkpoint> (read it on the model's page; unknown means do not use it)")
    shot = next((s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"unknown shot {shot_id}")
    if not selected(shot) or not shot.get("storyboard"):
        raise UserError(f"{shot_id} has no storyboard frame (rejected shots need an override at Gate 0 first)")
    entry = next((e for e in shot["storyboard"] if frame is None or e["f"] == frame), None)
    if entry is None:
        raise UserError(f"{shot_id} has no storyboard frame {frame}")
    source = project_dir / entry["file"]
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise UserError(f"cannot read {source}")
    res = stylize_frame(bgr, backend, prompt, strength, steps)
    folder = project_dir / "shots" / shot_id / "look"
    folder.mkdir(parents=True, exist_ok=True)
    out_dir = folder / f"stylized_v{len(list(folder.glob('stylized_v[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir()
    cv2.imwrite(str(out_dir / "first_frame.png"), res["image"])
    cv2.imwrite(str(out_dir / "control_lineart.png"), res["control"])
    record = {"shot": shot_id, "source": entry["file"], "source_frame": entry["f"], "source_sha256": sha256_file(source),
              "backend": backend.name, "generative": generative,
              "checkpoint": checkpoint, "license": license_text, "license_url": license_url,
              "prompt": prompt, "strength": strength, "steps": steps, "size": res["size"], "seconds": res["seconds"],
              "budget_seconds": BUDGET_SECONDS, "within_budget": res["seconds"] <= BUDGET_SECONDS,
              "note": None if generative else "stand-in without a model: flat colours and ink lines, not the anime look",
              "files": {"frame": "first_frame.png", "control": "control_lineart.png"}}
    (out_dir / "stylize.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "look_stylize", shot=shot_id, folder=out_dir.relative_to(project_dir).as_posix(),
                 backend=backend.name, checkpoint=checkpoint, license=license_text, seconds=res["seconds"])
    return {**record, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("stylize", help="1: turn a live-action storyboard frame into an anime-style frame (FastSD CPU)")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--backend", choices=["fastsd", "cartoon"], default="fastsd",
                   help="fastsd = FastSD CPU through --command; cartoon = model-free stand-in")
    p.add_argument("--command", default=None, help=f"stylizer command template (or {ENV_COMMAND})")
    p.add_argument("--checkpoint", default=None, help="the checkpoint / LoRA used (recorded)")
    p.add_argument("--license", dest="license_text", default=None, help="that checkpoint's licence (recorded; required to generate)")
    p.add_argument("--license-url", default=None)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--frame", type=int, default=None, help="storyboard frame number (default: the shot's)")

    def run(args):
        res = stylize_shot(resolve_project(args.project), args.shot, make_backend(args.backend, args.command), args.checkpoint,
                           args.license_text, args.license_url, args.prompt, args.strength, args.steps, args.frame)
        print(f"{res['shot']} frame {res['source_frame']}: {res['size'][0]}x{res['size'][1]} in {res['seconds']} s "
              f"({'within' if res['within_budget'] else 'OVER'} the {res['budget_seconds']} s budget) -> {res['folder']}/first_frame.png")
        if res["note"]:
            print(f"  note: {res['note']}")
        else:
            print(f"  checkpoint {res['checkpoint']}, licence {res['license']}")

    p.set_defaults(func=run)
