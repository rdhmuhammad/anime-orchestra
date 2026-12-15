"""0b — shot detection with PySceneDetect (task TASK-006).

Spec: wiki patterns/intake/shot-detection. AdaptiveDetector finds cuts; HashDetector cross-checks; a flash filter
drops "cuts" where the picture after a short bright/odd spike matches the picture before it (anime impact flashes).
Writes intake/shots.json with shot ranges (status "pending" until the camera check runs).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scenedetect import SceneManager, open_video
from scenedetect.detectors import AdaptiveDetector, HashDetector

from layered_engine import media
from layered_engine.project import append_event, load_project, resolve_project

SHOTS_NAME = "intake/shots.json"
THUMBS_NAME = "intake/thumbs.npy"
FLASH_WINDOW = 6          # frames searched on each side of a cut for the "same picture" test
FLASH_SIMILAR = 12.0      # mean abs diff (0-255) on 64x36 thumbnails below which two frames are "the same shot"
HASH_CONFIRM_TOL = 2      # frames


def load_thumbs(project_dir: Path) -> np.ndarray:
    """Cached 64x36 thumbnails of every proxy frame (intake/thumbs.npy)."""
    project_dir = Path(project_dir)
    path = project_dir / THUMBS_NAME
    proj = load_project(project_dir)
    if path.is_file():
        thumbs = np.load(path)
        if len(thumbs) == proj["proxy"]["frames"]:
            return thumbs
    thumbs = media.thumbnails(project_dir / proj["proxy"]["file"])
    np.save(path, thumbs)
    return thumbs


def _run_detector(proxy: Path, detector) -> list[int]:
    video = open_video(str(proxy))
    manager = SceneManager()
    manager.add_detector(detector)
    manager.detect_scenes(video)
    # cut = first frame of every scene after the first (get_cut_list is deprecated in 0.7)
    return [start.frame_num for start, _ in manager.get_scene_list()[1:]]


def frame_diff(thumbs: np.ndarray, a: int, b: int) -> float:
    return float(np.abs(thumbs[a].astype(np.int16) - thumbs[b].astype(np.int16)).mean())


def is_flash(thumbs: np.ndarray, cut: int, window: int = FLASH_WINDOW, similar: float = FLASH_SIMILAR) -> bool:
    """True when some frame shortly after `cut` matches some frame shortly before it: a flash, not a cut."""
    n = len(thumbs)
    before = range(max(0, cut - window), cut)
    after = range(cut, min(n, cut + window + 1))
    return any(frame_diff(thumbs, b, a) < similar for b in before for a in after if a - b > 1)


def detect_cuts(proxy: Path, thumbs: np.ndarray, cfg: dict) -> dict:
    min_len = int(cfg["min_scene_len"])
    adaptive = _run_detector(proxy, AdaptiveDetector(adaptive_threshold=float(cfg["adaptive_threshold"]),
                                                     min_scene_len=min_len))
    hashed = _run_detector(proxy, HashDetector(threshold=float(cfg["hash_threshold"]), min_scene_len=min_len))
    cuts, flashes = [], []
    for c in adaptive:
        if is_flash(thumbs, c):
            flashes.append({"f": c})
            continue
        cuts.append({"f": c, "hash_confirmed": any(abs(c - h) <= HASH_CONFIRM_TOL for h in hashed)})
    return {"cuts": cuts, "flashes": flashes, "adaptive_raw": adaptive, "hash_raw": hashed}


def shots_from_cuts(cuts: list[int], frames: int) -> list[dict]:
    bounds = [0] + sorted(c for c in cuts if 0 < c < frames) + [frames]
    return [{"id": f"shot_{i + 1:03d}", "start_f": s, "end_f": e - 1, "status": "pending"}
            for i, (s, e) in enumerate(zip(bounds, bounds[1:])) if e > s]


def detect_shots(project_dir: Path) -> dict:
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    if "proxy" not in proj:
        from layered_engine.intake.normalize import make_proxy
        make_proxy(project_dir)
        proj = load_project(project_dir)
    proxy = project_dir / proj["proxy"]["file"]
    cfg = proj["intake"]["detector"]
    thumbs = load_thumbs(project_dir)
    found = detect_cuts(proxy, thumbs, cfg)
    frames = len(thumbs)
    doc = {
        "source": proj["source"]["file"],
        "source_sha256": proj["source"]["sha256"],
        "fps": proj["fps"],
        "analysis_res": [proj["proxy"]["width"], proj["proxy"]["height"]],
        "frames": frames,
        "detector": {**cfg, "cross_check": "HashDetector", "flash_filter": {"window": FLASH_WINDOW,
                                                                            "similar": FLASH_SIMILAR}},
        "cuts": found["cuts"],
        "flashes": found["flashes"],
        "shots": shots_from_cuts([c["f"] for c in found["cuts"]], frames),
    }
    write_shots(project_dir, doc)
    append_event(project_dir, "intake_shots", inputs_hash=f"sha256:{proj['source']['sha256']}",
                 files=[SHOTS_NAME], shots=len(doc["shots"]), flashes=len(doc["flashes"]))
    return doc


def read_shots(project_dir: Path) -> dict:
    return json.loads((Path(project_dir) / SHOTS_NAME).read_text(encoding="utf-8"))


def write_shots(project_dir: Path, doc: dict) -> None:
    (Path(project_dir) / SHOTS_NAME).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def add_cli(steps) -> None:
    p = steps.add_parser("shots", help="0b: detect hard cuts and write intake/shots.json")
    p.add_argument("project")

    def run(args):
        doc = detect_shots(resolve_project(args.project))
        print(f"{len(doc['shots'])} shots, {len(doc['cuts'])} cuts, {len(doc['flashes'])} flash(es) ignored")
        for s in doc["shots"]:
            print(f"  {s['id']}: frames {s['start_f']}-{s['end_f']}")

    p.set_defaults(func=run)
