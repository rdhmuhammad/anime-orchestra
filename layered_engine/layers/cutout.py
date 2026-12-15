"""2a — cut characters out of a storyboard frame (task TASK-014).

Spec: wiki concepts/layer-2-cutouts-and-clean-plate, patterns/assets/cutout-alpha-rules.
rembg gives one soft mask for everything salient; it is split into one layer per character, the alpha is smoothed
by a 1 px blur (alpha channel only), and the edge colours are decontaminated: F = (C - (1 - a) B) / a with B the
clean plate (or, until TASK-015 has made one, an estimate from the surrounding background). Output is straight-alpha
RGBA at the frame's full resolution, written to a new versioned folder (approved files are never overwritten).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from layered_engine import workspace
from layered_engine.contracts import selected
from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.project import append_event, load_project, resolve_project

MODELS = {"anime": "isnet-anime", "human": "u2net_human_seg", "general": "isnet-general-use",
          "birefnet": "birefnet-general-lite"}
ALPHA_BLUR_SIGMA = 1.0     # px, alpha channel only (rules: 1-2 px)
SOLID = 0.98               # alpha at or above this keeps its colour untouched
FLOOR = 0.1                # below this the unmixing divides by almost nothing: colour is bled in from the subject instead
CORE = 0.5                 # alpha at or above this counts as reliable foreground colour
GROUP_GAP_PCT = 1.5        # pieces closer than this (share of the frame width) belong to one character
MIN_AREA_PCT = 0.5         # smaller pieces are specks, not characters

_sessions: dict[tuple[str, str], object] = {}


def models_dir() -> Path:
    root = workspace.resolve_workspace()
    return root / workspace.load_config(root)["models_dir"]


def get_session(model: str = "birefnet", directory: Path | None = None):
    """rembg session for `model` ('anime', 'human', 'general'); weights live in the workspace models folder."""
    if model not in MODELS:
        raise UserError(f"unknown cutout model {model!r}; choose from {', '.join(MODELS)}")
    directory = Path(directory) if directory else models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    key = (MODELS[model], str(directory))
    if key not in _sessions:
        # rembg keeps weights in <U2NET_HOME>/models/<name>/: with the workspace's `models` folder that is its parent
        os.environ["U2NET_HOME"] = str(directory.parent if directory.name == "models" else directory)
        from rembg import new_session

        _sessions[key] = new_session(MODELS[model], providers=["CPUExecutionProvider"])
    return _sessions[key]


def predict_alpha(bgr: np.ndarray, session) -> np.ndarray:
    """Soft foreground probability 0..1 at the frame's resolution (no thresholding, no mask post-processing)."""
    from PIL import Image
    from rembg import remove

    mask = remove(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), session=session, only_mask=True,
                  post_process_mask=False)
    return np.asarray(mask, np.float32) / 255.0


def split_characters(alpha: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """One (region mask, bbox) per character: pieces closer than GROUP_GAP_PCT (hair, hands) stay together."""
    h, w = alpha.shape
    core = (alpha >= CORE).astype(np.uint8)
    gap = max(int(w * GROUP_GAP_PCT / 100), 1)
    joined = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    out = []
    for i in range(1, n):
        members = (labels == i) & (core > 0)
        if members.sum() < MIN_AREA_PCT / 100 * w * h:
            continue
        region = cv2.dilate((labels == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ys, xs = np.nonzero(members)
        out.append((region, (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))))
    out.sort(key=lambda r: r[1][0])                    # left to right
    return out


def _normalized_blur(values: np.ndarray, weight: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    num = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)
    return num, den


def estimate_background(bgr: np.ndarray, alpha: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Colour of the background next to the subject: blur of the pixels that are clearly not foreground."""
    weight = (alpha < FLOOR).astype(np.float32)
    est = np.zeros(bgr.shape, np.float32)
    known = np.zeros(alpha.shape, np.float32)
    for s in (sigma, sigma * 3, sigma * 10):            # widen until every pixel has a neighbour estimate
        num, den = _normalized_blur(bgr.astype(np.float32), weight, s)
        fill = (den > 1e-3) & (known == 0)
        est[fill] = num[fill] / den[fill][..., None]
        known[fill] = 1
    est[known == 0] = bgr[known == 0]
    return est


def decontaminate(bgr: np.ndarray, alpha: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Foreground colour with the background removed from soft edge pixels, bled outwards under empty alpha."""
    c = bgr.astype(np.float32)
    f = c.copy()
    mid = (alpha >= FLOOR) & (alpha < SOLID)
    a = np.clip(alpha, FLOOR, 1.0)[..., None]
    unmixed = (c - (1.0 - a) * background.astype(np.float32)) / a
    f[mid] = np.clip(unmixed[mid], 0, 255)
    # transparent pixels keep a plausible colour (nearest subject colour), so resampling never pulls in black
    weight = (alpha >= CORE).astype(np.float32)
    bled = np.zeros_like(f)
    seen = np.zeros(alpha.shape, bool)
    for sigma in (2.0, 6.0, 16.0):
        num, den = _normalized_blur(f, weight, sigma)
        fill = (den > 1e-3) & ~seen
        bled[fill] = num[fill] / den[fill][..., None]
        seen |= fill
    empty = alpha < FLOOR
    f[empty] = bled[empty]
    return np.clip(f, 0, 255)


def build_layer(bgr: np.ndarray, alpha: np.ndarray, background: np.ndarray | None = None) -> np.ndarray:
    """BGRA uint8 with straight alpha. `background` is the clean plate behind the subject if known.

    The colour comes from the model's own alpha; only the alpha channel is then blurred. Blurring first would grow
    the alpha outwards over pure background pixels and unmixing those would paint a ghost ring of the old background.
    """
    alpha = np.clip(alpha, 0, 1).astype(np.float32)
    bg = background if background is not None else estimate_background(bgr, alpha)
    color = decontaminate(bgr, alpha, bg)
    soft = cv2.GaussianBlur(alpha, (0, 0), ALPHA_BLUR_SIGMA)                    # alpha only: colours stay sharp
    return np.dstack([np.rint(color), np.rint(soft * 255)]).astype(np.uint8)


def predict_alpha_in_box(bgr: np.ndarray, session, box: tuple[int, int, int, int]) -> np.ndarray:
    """Alpha of the one figure inside `box` (x, y, w, h in frame pixels), full canvas, zero elsewhere.

    The model looks for the most salient subject; a small or distant figure is missed in the whole frame but found
    once the crop is mostly that figure (a box is the cheapest 'prompt' a person can give at Gate 2).
    """
    h, w = bgr.shape[:2]
    x, y, bw, bh = box
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise UserError(f"box {list(box)} is empty or outside the {w}x{h} frame")
    out = np.zeros((h, w), np.float32)
    out[y0:y1, x0:x1] = predict_alpha(bgr[y0:y1, x0:x1], session)
    return out


def _bbox_of(alpha: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(alpha >= CORE)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def cut_frame(bgr: np.ndarray, session, plate: np.ndarray | None = None, alpha: np.ndarray | None = None,
              boxes: list[tuple[int, int, int, int]] | None = None) -> list[dict]:
    """Characters found in `bgr`: [{layer: BGRA, bbox, area_pct}], left to right.

    Without `boxes` the whole frame is segmented and split into characters. With `boxes` each box is one character,
    cut from its own crop. `alpha` skips the model (tests): one mask for the frame, or a list matching `boxes`.
    """
    found = []
    if boxes:
        masks = alpha if isinstance(alpha, list) else [None] * len(boxes)
        for box, given in zip(boxes, masks):
            a = given if given is not None else predict_alpha_in_box(bgr, session, box)
            bbox = _bbox_of(a)
            if bbox is None:
                continue
            layer = build_layer(bgr, a, plate)
            found.append({"layer": layer, "bbox": bbox, "box": list(box),
                          "area_pct": round(100 * float((layer[..., 3] > 127).mean()), 2)})
        return sorted(found, key=lambda c: c["bbox"][0])
    if alpha is None:
        alpha = predict_alpha(bgr, session)
    for region, bbox in split_characters(alpha):
        layer = build_layer(bgr, np.where(region, alpha, 0.0).astype(np.float32), plate)
        found.append({"layer": layer, "bbox": list(bbox), "area_pct": round(100 * float((layer[..., 3] > 127).mean()), 2)})
    return found


def _next_version(folder: Path) -> Path:
    n = len([p for p in folder.glob("v[0-9][0-9][0-9]") if p.is_dir()]) + 1
    return folder / f"v{n:03d}"


def cut_shot(project_dir: Path, shot_id: str, model: str = "birefnet", frame: int | None = None,
             boxes: list[tuple[int, int, int, int]] | None = None) -> dict:
    """Cut the characters out of a shot's storyboard frame into shots/<id>/layers/vNNN/char_NN.png."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    shot = next((s for s in doc["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"unknown shot {shot_id}")
    if not selected(shot) or not shot.get("storyboard"):
        raise UserError(f"{shot_id} has no storyboard frame (rejected shots need an override at Gate 0 first)")
    entry = next((e for e in shot["storyboard"] if frame is None or e["f"] == frame), None)
    if entry is None:
        raise UserError(f"{shot_id} has no storyboard frame {frame}")
    bgr = cv2.imread(str(project_dir / entry["file"]), cv2.IMREAD_COLOR)
    session = get_session(model)                      # first use downloads the weights: not part of the timing
    from layered_engine.layers.clean_plate import latest_plate

    plate_file = latest_plate(project_dir, shot_id)
    plate = cv2.imread(str(plate_file), cv2.IMREAD_COLOR) if plate_file else None
    t0 = time.perf_counter()
    found = cut_frame(bgr, session, plate, boxes=boxes)
    seconds = round(time.perf_counter() - t0, 2)
    out_dir = _next_version(project_dir / "shots" / shot_id / "layers")
    out_dir.mkdir(parents=True)
    characters = []
    for i, c in enumerate(found, start=1):
        path = out_dir / f"char_{i:02d}.png"
        cv2.imwrite(str(path), c["layer"])
        characters.append({"id": f"char_{i:02d}", "file": path.relative_to(project_dir).as_posix(),
                           "bbox": c["bbox"], "area_pct": c["area_pct"], **({"box": c["box"]} if "box" in c else {})})
    result = {"shot": shot_id, "frame": entry["f"], "source": entry["file"], "model": MODELS[model],
              "canvas": [bgr.shape[1], bgr.shape[0]], "decontaminated_with": "clean_plate" if plate is not None
              else "estimated_background", "boxes": [list(b) for b in boxes or []], "alpha_blur_sigma": ALPHA_BLUR_SIGMA, "seconds": seconds,
              "warnings": [] if characters else [
                  f"no character found by {MODELS[model]}: " + ("it is trained on crisp cel-style drawings and misses soft or photographic frames; try --model birefnet, or "
                  "--box X Y W H around the figure" if model == "anime" else "mark the figure with --box X Y W H, or check the frame")],
              "characters": characters}
    (out_dir / "cutout.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "layers_cutout", shot=shot_id, files=[c["file"] for c in characters],
                 model=MODELS[model], characters=len(characters), seconds=seconds)
    return {**result, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("cutout", help="2a: cut the characters out of a shot's storyboard frame (rembg)")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--model", choices=sorted(MODELS), default="birefnet",
                   help="birefnet = BiRefNet lite (default), anime = isnet-anime (crisp cel art only), human, general")
    p.add_argument("--box", nargs=4, type=int, action="append", metavar=("X", "Y", "W", "H"),
                   help="cut the figure inside this box (frame pixels); repeat for several figures")
    p.add_argument("--frame", type=int, default=None, help="storyboard frame number (default: the shot's)")

    def run(args):
        res = cut_shot(resolve_project(args.project), args.shot, args.model, args.frame,
                       [tuple(b) for b in args.box] if args.box else None)
        print(f"{res['shot']} frame {res['frame']}: {len(res['characters'])} character(s) in {res['seconds']} s "
              f"-> {res['folder']} ({res['decontaminated_with'].replace('_', ' ')})")
        for w in res["warnings"]:
            print(f"  warning: {w}")
        for c in res["characters"]:
            print(f"  {c['id']}: bbox {c['bbox']}, {c['area_pct']}% of the frame")

    p.set_defaults(func=run)
