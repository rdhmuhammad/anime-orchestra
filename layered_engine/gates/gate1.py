"""Gate 1 — approve the first frame of a shot and declare its camera intent (task TASK-030). UI-free.

Spec: wiki concepts/approval-gates, concepts/layer-1-look-lock, patterns/contracts/timeline-json.

A shot's candidates for the locked first frame are its storyboard frame (an anime clip: the frame *is* the look) and
every version made by the edits Gate 1 allows, each in its own folder under `shots/<id>/look/`:

    stylized_vNNN   text re-roll (FastSD CPU, or the stand-in)      -> look.stylize
    painted_vNNN    manual paint-over: a repainted copy uploaded
    inpainted_vNNN  region inpaint: LaMa fills a rectangle

None of them touches another; the storyboard frame and earlier versions stay as they are. Approving copies the chosen
candidate into `look/locked_vNNN/first_frame.png` next to a `scene_spec.json` with the declared camera intent, and writes
`gates/gate_1_vNNN.json`. Layer 2 sizes its plates from that intent.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.gates import common, gate0
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate
from layered_engine.look import stylize
from layered_engine.project import append_event, load_project, now_iso, sha256_file

GATE = 1
LOOK = "look"
JITTER_PCT = 0.3        # of the frame: slack the suggested camera intent adds to the measured pan (see default_camera_intent)


def _shot(project_dir: Path, shot_id: str) -> dict:
    shot = next((s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"unknown shot {shot_id}")
    if not contracts.selected(shot) or not shot.get("storyboard"):
        raise UserError(f"{shot_id} has no storyboard frame: rejected shots need an override at Gate 0 first")
    return shot


def look_dir(project_dir: Path, shot_id: str) -> Path:
    return Path(project_dir) / "shots" / shot_id / LOOK


# -- candidates ------------------------------------------------------------------------------------------------------

def candidates(project_dir: Path, shot_id: str) -> list[dict]:
    """Every first-frame candidate of the shot, oldest first: the storyboard frame, then each version made at Gate 1."""
    project_dir = Path(project_dir)
    shot = _shot(project_dir, shot_id)
    sb = shot["storyboard"][0]
    out = [{"id": "storyboard", "kind": "storyboard", "file": sb["file"], "frame": sb["f"],
            "label": f"storyboard frame {sb['f']}"}]
    root = look_dir(project_dir, shot_id)
    for kind in ("stylized", "painted", "inpainted"):
        for folder in sorted(root.glob(f"{kind}_v[0-9][0-9][0-9]")):
            if (folder / "first_frame.png").is_file():
                out.append({"id": folder.name, "kind": kind, "file": common.rel(project_dir, folder / "first_frame.png"),
                            "frame": sb["f"], "label": folder.name.replace("_", " ")})
    return out


def candidate(project_dir: Path, shot_id: str, candidate_id: str) -> dict:
    for c in candidates(project_dir, shot_id):
        if c["id"] == candidate_id:
            return c
    raise UserError(f"{shot_id} has no first-frame candidate {candidate_id!r}")


def read_candidate(project_dir: Path, shot_id: str, candidate_id: str) -> np.ndarray:
    c = candidate(project_dir, shot_id, candidate_id)
    img = cv2.imread(str(Path(project_dir) / c["file"]), cv2.IMREAD_COLOR)
    if img is None:
        raise UserError(f"cannot read {c['file']}")
    return img


# -- camera intent ---------------------------------------------------------------------------------------------------

def default_camera_intent(project_dir: Path, shot_id: str, size: tuple[int, int] | None = None) -> dict:
    """The intake's measurement of the shot's camera, as a starting intent the user can change."""
    project_dir = Path(project_dir)
    shot = _shot(project_dir, shot_id)
    cam = shot.get("camera") or {}
    if size is None:
        h, w = read_candidate(project_dir, shot_id, "storyboard").shape[:2]
        size = (w, h)
    pan = cam.get("pan_pct") or [0.0, 0.0]
    move = cam.get("move") if cam.get("move") in contracts.CAMERA_MOVES else "hold"
    # the camera path is keyed relative to the shot's first frame, so measurement noise at that frame counts twice: the measured pan
    # alone is too tight (found by the Phase 4 run: a 0.12 % vertical pan keyed to -1.1 px against an envelope of 0.5)
    margin = [JITTER_PCT * size[0] / 100, JITTER_PCT * size[1] / 100]
    offset = [0.0, 0.0] if move == "hold" else [round(abs(pan[0]) * size[0] / 100 + margin[0], 1), round(abs(pan[1]) * size[1] / 100 + margin[1], 1)]
    return {"move": move, "max_offset_px": offset, "max_scale": 1.0}


def check_camera_intent(project_dir: Path, intent: dict, size: tuple[int, int]) -> dict:
    """The intent in its stored form, or a UserError naming everything wrong with it."""
    limit = load_project(project_dir)["intake"]["camera"]["max_pan_pct"]
    if isinstance(intent, dict) and isinstance(intent.get("max_offset_px"), (list, tuple)):
        intent = {**intent, "max_offset_px": [float(v) if isinstance(v, (int, float)) else v for v in intent["max_offset_px"]]}
    problems = contracts.validate_camera_intent(intent, size, limit)
    if problems:
        raise UserError("; ".join(problems))
    return {"move": intent["move"], "max_offset_px": [round(float(v), 2) for v in intent["max_offset_px"]],
            "max_scale": float(intent.get("max_scale", 1.0))}


# -- the edits Gate 1 allows (each writes a new version) ---------------------------------------------------------------

def reroll(project_dir: Path, shot_id: str, backend, checkpoint: str | None = None, license_text: str | None = None,
           license_url: str | None = None, prompt: str = stylize.DEFAULT_PROMPT, strength: float = stylize.DEFAULT_STRENGTH,
           steps: int = stylize.DEFAULT_STEPS, note: str = "") -> dict:
    """Text re-roll: stylize the storyboard frame again with a new prompt/strength. A new `stylized_vNNN` appears."""
    project_dir = Path(project_dir)
    _shot(project_dir, shot_id)
    res = stylize.stylize_shot(project_dir, shot_id, backend, checkpoint, license_text, license_url, prompt, strength, steps)
    append_event(project_dir, "gate_1_reroll", shot=shot_id, folder=res["folder"], prompt=prompt, strength=strength,
                 steps=steps, backend=res["backend"], note=note)
    return res


def _new_version(project_dir: Path, shot_id: str, kind: str, image: np.ndarray, record: dict) -> dict:
    folder = common.new_folder(look_dir(project_dir, shot_id), f"{kind}_v")
    cv2.imwrite(str(folder / "first_frame.png"), image)
    record = {"shot": shot_id, "kind": kind, "time": now_iso(), "size": [image.shape[1], image.shape[0]], **record}
    (folder / f"{kind}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {**record, "id": folder.name, "folder": common.rel(project_dir, folder),
            "file": common.rel(project_dir, folder / "first_frame.png")}


def paint_over(project_dir: Path, shot_id: str, image: np.ndarray | str | Path, base: str = "storyboard",
               note: str = "") -> dict:
    """Manual paint-over: keep a hand-repainted copy of candidate `base` (same size) as a new candidate."""
    project_dir = Path(project_dir)
    if not isinstance(image, np.ndarray):
        loaded = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if loaded is None:
            raise UserError(f"cannot read the repainted frame {image}")
        image = loaded
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    original = read_candidate(project_dir, shot_id, base)
    if image.shape[:2] != original.shape[:2]:
        raise UserError(f"the repainted frame is {image.shape[1]}x{image.shape[0]} but {base} is "
                        f"{original.shape[1]}x{original.shape[0]}: paint over a copy at the same size")
    if np.array_equal(image, original):
        raise UserError("the repainted frame is identical to the one it replaces")
    base_c = candidate(project_dir, shot_id, base)
    res = _new_version(project_dir, shot_id, "painted", image,
                       {"base": base, "base_file": base_c["file"], "base_sha256": sha256_file(project_dir / base_c["file"])})
    append_event(project_dir, "gate_1_paint_over", shot=shot_id, base=base, folder=res["folder"], note=note)
    return res


def inpaint_region(project_dir: Path, shot_id: str, box: tuple[int, int, int, int], base: str = "storyboard",
                   runner=None, note: str = "") -> dict:
    """Region inpaint: fill the rectangle `box` (x, y, w, h in pixels of candidate `base`) with LaMa."""
    project_dir = Path(project_dir)
    img = read_candidate(project_dir, shot_id, base)
    h, w = img.shape[:2]
    x, y, bw, bh = (int(v) for v in box)
    if bw < 1 or bh < 1 or x < 0 or y < 0 or x + bw > w or y + bh > h:
        raise UserError(f"the region {list(box)} must lie inside the {w}x{h} frame and have an area")
    hole = np.zeros((h, w), np.uint8)
    hole[y:y + bh, x:x + bw] = 255
    filled, info = clean_plate.inpaint(img, hole, runner)
    base_c = candidate(project_dir, shot_id, base)
    res = _new_version(project_dir, shot_id, "inpainted", filled,
                       {"base": base, "base_file": base_c["file"], "base_sha256": sha256_file(project_dir / base_c["file"]),
                        "region": [x, y, bw, bh], "model": "LaMa (onnxruntime CPU)", "crops": info})
    append_event(project_dir, "gate_1_inpaint", shot=shot_id, base=base, region=[x, y, bw, bh], folder=res["folder"], note=note)
    return res


# -- approval --------------------------------------------------------------------------------------------------------

def latest_scene_spec(project_dir: Path, shot_id: str) -> dict | None:
    """The scene_spec of the shot's newest approval, or None."""
    rec = common.latest_record(project_dir, shot_id, GATE)
    return json.loads((Path(project_dir) / rec["scene_spec"]).read_text(encoding="utf-8")) if rec else None


def status(project_dir: Path, shot_id: str) -> str:
    """"approved", "changed" (an approved file or the shot's storyboard frame is not what was approved) or "not approved"."""
    state = common.record_status(project_dir, shot_id, GATE)
    if state != "approved":
        return state
    rec = common.latest_record(project_dir, shot_id, GATE)
    sb = _shot(Path(project_dir), shot_id)["storyboard"][0]
    return "approved" if sb["file"] == rec["source"]["file"] and sha256_file(Path(project_dir) / sb["file"]) == rec["source"]["sha256"] \
        else "changed"


def approve(project_dir: Path, shot_id: str, candidate_id: str = "storyboard", camera_intent: dict | None = None,
            note: str = "") -> dict:
    """Lock the candidate as the shot's first frame, with its camera intent. Returns the approval record."""
    project_dir = Path(project_dir)
    if not gate0.is_approved(project_dir):
        raise UserError("Gate 0 is not approved (or the plan changed since): approve the intake before the first frame")
    shot = _shot(project_dir, shot_id)
    chosen = candidate(project_dir, shot_id, candidate_id)
    image = read_candidate(project_dir, shot_id, candidate_id)
    h, w = image.shape[:2]
    intent = check_camera_intent(project_dir, camera_intent or default_camera_intent(project_dir, shot_id, (w, h)), (w, h))
    folder = common.new_folder(look_dir(project_dir, shot_id), "locked_v")
    shutil.copy2(project_dir / chosen["file"], folder / "first_frame.png")
    spec = {"version": 1, "shot": shot_id, "width": w, "height": h, "aspect": round(w / h, 6), "focal_px": float(w),
            "horizon_y": None, "camera_intent": intent,
            "first_frame": {"file": "first_frame.png", "sha256": sha256_file(folder / "first_frame.png"),
                            "candidate": candidate_id, "source_file": chosen["file"]}}
    contracts.check(contracts.validate_scene_spec(spec))
    (folder / "scene_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    sb = shot["storyboard"][0]
    files = common.hash_files(project_dir, [chosen["file"], common.rel(project_dir, folder / "first_frame.png"),
                                            common.rel(project_dir, folder / "scene_spec.json")])
    record = {"gate": GATE, "time": now_iso(), "shot": shot_id,
              "candidate": {"id": candidate_id, "kind": chosen["kind"], "file": chosen["file"]},
              "source": {"file": sb["file"], "frame": sb["f"], "sha256": sha256_file(project_dir / sb["file"])},
              "locked": common.rel(project_dir, folder), "scene_spec": common.rel(project_dir, folder / "scene_spec.json"),
              "camera_intent": intent, "files": files, "note": note}
    path = common.write_new_json(common.gates_dir(project_dir, shot_id), "gate_1", record)
    append_event(project_dir, "gate_1_approved", shot=shot_id, candidate=candidate_id, camera_intent=intent,
                 inputs_hash=f"sha256:{files[chosen['file']]}", files=[common.rel(project_dir, path), record["scene_spec"]], note=note)
    return record
