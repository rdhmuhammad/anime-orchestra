"""0c′ — flag big moving objects such as a passing tram (task TASK-035).

Spec: wiki decisions/big-movers-become-3d-props, patterns/intake/camera-background-check.
Per selected shot: stabilise every frame onto the shot's first frame with the camera path the camera check saved,
take the per-pixel median over time as the background, and call "moving" whatever differs from it. The largest
connected blob per frame is followed; a run of frames where it covers at least MIN_AREA_PCT of the frame, and travels,
is a big mover. The shot is not rejected for it: later layers either render it as a 3D prop (Layer 3b) or leave it.
Intake cannot tell a tram from a close-up character, so every large travelling object is flagged for Gate 0.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from layered_engine import media, overlays
from layered_engine.contracts import selected
from layered_engine.errors import UserError
from layered_engine.intake import camera_check
from layered_engine.intake.shots import SHOTS_NAME, read_shots, write_shots
from layered_engine.project import append_event, load_project, resolve_project

MIN_AREA_PCT = 6.0       # the largest moving blob must cover at least this share of the frame ...
MIN_RUN_FRAMES = 12      # ... for at least this many frames (0.5 s at 24 fps) ...
MIN_TRAVEL_PCT = 10.0    # ... while its centre travels at least this far (share of frame width or height)
MAX_AREA_PCT = 85.0      # bigger than this is a global change (fade, exposure), not an object
MAX_GAP = 2              # frames below the area threshold that do not break a run
DIFF_THRESHOLD = 25      # gray levels after a 5x5 blur
FLASH_JUMP = 30.0        # mean-brightness jump: the frame is a flash, ignored
BG_SAMPLES = 60          # frames sampled for the median background
PATH_STEP = 4            # frames between stored path points


def _blob(gray: np.ndarray, world: np.ndarray, bg: np.ndarray, keep: np.ndarray | None):
    """Largest moving blob of one frame: (area_fraction, x, y, w, h, cx, cy) as fractions of the frame, or None."""
    h, w = gray.shape
    warped = cv2.warpAffine(gray, world, (w, h))
    valid = cv2.warpAffine(np.full_like(gray, 255), world, (w, h), flags=cv2.INTER_NEAREST) > 0
    diff = cv2.absdiff(cv2.GaussianBlur(warped, (5, 5), 0), bg)
    fg = (((diff > DIFF_THRESHOLD) & valid).astype(np.uint8)) * 255
    if keep is not None:
        fg &= keep
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = (int(v) for v in stats[i])
    return (area / (w * h), x / w, y / h, bw / w, bh / h, centroids[i][0] / w, centroids[i][1] / h)


def detect_shot(frames: list[np.ndarray], world: list, keeps: list | None = None) -> list[dict]:
    """Big movers of one shot. `frames` gray analysis-size frames, `world` the shot's camera path (2x3 or None per
    frame, from camera_check). Frame numbers in the result are relative to the shot's first frame."""
    n = len(frames)
    known = [i for i, m in enumerate(world) if m is not None]
    if n < MIN_RUN_FRAMES or not known:
        return []
    keeps = keeps or [None] * n
    poses = [np.array(world[min(known, key=lambda j: abs(j - k))], np.float32) for k in range(n)]
    h, w = frames[0].shape
    means = np.array([float(f.mean()) for f in frames])
    normal = np.abs(means - np.median(means)) <= FLASH_JUMP
    step = max(1, n // BG_SAMPLES)
    stack = []
    for k in range(0, n, step):
        if not normal[k]:
            continue
        warped = cv2.warpAffine(frames[k], poses[k], (w, h)).astype(np.float32)
        valid = cv2.warpAffine(np.full_like(frames[k], 255), poses[k], (w, h), flags=cv2.INTER_NEAREST) > 0
        stack.append(np.where(valid, warped, np.nan))
    if not stack:
        return []
    bg = np.nan_to_num(np.nanmedian(np.stack(stack), axis=0), nan=128.0).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (5, 5), 0)

    blobs = [_blob(frames[k], poses[k], bg, keeps[k]) if normal[k] else None for k in range(n)]
    big = [b is not None and MIN_AREA_PCT <= 100 * b[0] <= MAX_AREA_PCT for b in blobs]
    runs, start, last = [], None, None
    for k in range(n):
        if big[k]:
            if start is None:
                start = k
            last = k
        elif start is not None and k - last > MAX_GAP:
            runs.append((start, last))
            start = None
    if start is not None:
        runs.append((start, last))

    movers = []
    for a, b in runs:
        if b - a + 1 < MIN_RUN_FRAMES:
            continue
        pts = [(k, blobs[k]) for k in range(a, b + 1) if big[k]]
        travel = 100 * max(abs(pts[-1][1][5] - pts[0][1][5]), abs(pts[-1][1][6] - pts[0][1][6]))
        if travel < MIN_TRAVEL_PCT:
            continue
        path = [{"f": k, "x": round(v[1], 3), "y": round(v[2], 3), "w": round(v[3], 3), "h": round(v[4], 3)}
                for i, (k, v) in enumerate(pts) if i % PATH_STEP == 0 or (k, v) == pts[-1]]
        movers.append({"start_f": a, "end_f": b, "peak_area_pct": round(100 * max(v[0] for _, v in pts), 1),
                       "travel_pct": round(travel, 1), "path": path})
    return movers


def detect(project_dir: Path, only: set[str] | None = None) -> dict:
    """Flag big movers in the selected shots (all, or only those ids). Writes `big_movers` into shots.json."""
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    doc = read_shots(project_dir)
    try:
        paths = camera_check.read_paths(project_dir)
    except FileNotFoundError:
        raise UserError("no camera path yet: run the camera check first (`lve intake camera`)") from None
    size = tuple(paths["size"])
    masks = proj.get("overlay_masks") or []
    proxy = project_dir / proj["proxy"]["file"]
    flagged = []
    for shot in doc["shots"]:
        if only is not None and shot["id"] not in only:
            continue
        if not selected(shot):
            shot.pop("big_movers", None)        # fast pans and moving backgrounds have no usable background
            continue
        entry = paths["shots"].get(shot["id"])
        if entry is None or entry["start_f"] != shot["start_f"]:
            raise UserError(f"camera path of {shot['id']} is out of date: run the camera check again")
        frames, keeps = [], []
        for f, gray in enumerate(media.iter_frames(proxy, gray=True, start=shot["start_f"], stop=shot["end_f"] + 1),
                                 start=shot["start_f"]):
            frames.append(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))
            keeps.append(overlays.keep_mask(masks, f, *size))
        found = detect_shot(frames, entry["world"], keeps)
        for i, m in enumerate(found, start=1):
            m["id"] = f"mover_{i}"
            m["start_f"] += shot["start_f"]
            m["end_f"] += shot["start_f"]
            for p in m["path"]:
                p["f"] += shot["start_f"]
        shot["big_movers"] = found
        if found:
            flagged.append(shot["id"])
    doc["movers_check"] = {"min_area_pct": MIN_AREA_PCT, "min_run_frames": MIN_RUN_FRAMES,
                           "min_travel_pct": MIN_TRAVEL_PCT, "method": "median background after camera stabilisation"}
    write_shots(project_dir, doc)
    append_event(project_dir, "intake_movers", files=[SHOTS_NAME], flagged=flagged,
                 **({"only": sorted(only)} if only is not None else {}))
    return doc


def add_cli(steps) -> None:
    p = steps.add_parser("movers", help="0c′: flag big moving objects (a passing tram) for Gate 0")
    p.add_argument("project")

    def run(args):
        doc = detect(resolve_project(args.project))
        for s in doc["shots"]:
            for m in s.get("big_movers", []):
                print(f"  {s['id']}: {m['id']} frames {m['start_f']}-{m['end_f']}, up to {m['peak_area_pct']}% of "
                      f"the frame, travels {m['travel_pct']}%")
        if not any(s.get("big_movers") for s in doc["shots"]):
            print("  no big movers")

    p.set_defaults(func=run)
