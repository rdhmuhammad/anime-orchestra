"""2d — pan plate stitched from the source shot (task TASK-019).

Spec: wiki decisions/stitch-pan-plate-from-source, concepts/multiplane-camera.

A slow (<= 10 %) truck shows more background over the shot than any single frame holds. Instead of painting the
rest, every frame is warped into one wide canvas using the camera path of the camera check (frame -> frame 0), the
characters are left out (Layer 2 segmentation, grown, plus the project's overlay masks), and each canvas pixel takes
the temporal median of the frames that saw it. Only pixels no frame saw - typically where a character stood in every
frame - are filled by LaMa, and only those (clean_plate.inpaint leaves every other pixel untouched).

The plate is built from the analysis proxy, so its resolution is the proxy's. MAX_SAMPLES evenly spaced frames are
used: a median over 48 frames is as clean as one over 700 and fits in memory.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from layered_engine import media, overlays
from layered_engine.errors import UserError
from layered_engine.intake import camera_check
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate
from layered_engine.project import append_event, load_project, resolve_project

MAX_SAMPLES = 48           # frames in the median stack
EDGE_PX = 3                # frame border ignored: warping blends it with the empty canvas
GROW_PX = 6                # character masks grown by this many proxy px (edge halo, motion between key frames)
MAX_CANVAS_WIDTHS = 3.0    # canvas wider/taller than this many frames: the camera path is wrong, refuse
MATCH_BAD_DIFF = 25        # gray levels: a pixel of the re-rendered frame this far from the source is "off"
MATCH_WARN_PCT = 2.0       # more off pixels than this (median over frames): ghosts or misalignment, warn
SUBDIR = "pan_plate_v"


# -- geometry ----------------------------------------------------------------------------------------------------

def to_proxy_scale(path_entry: list, scale: float = camera_check.ANALYSIS_SCALE) -> np.ndarray:
    """3x3 matrix, frame -> frame 0, in proxy pixels, from a 2x3 matrix stored in analysis pixels."""
    T = np.vstack([np.asarray(path_entry, float), [0.0, 0.0, 1.0]])
    S = np.diag([scale, scale, 1.0])
    return np.linalg.inv(S) @ T @ S


def canvas_for(transforms: list[np.ndarray], width: int, height: int, inset: int = EDGE_PX) -> tuple[int, int, float, float]:
    """(canvas width, height, origin x, origin y): the union of the frame rectangles in frame-0 coordinates, each
    shrunk by `inset` (the border that is never trusted, so the canvas has no permanently empty rim)."""
    x0, y0, x1, y1 = inset, inset, width - inset, height - inset
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
    pts = np.hstack([(T @ corners)[:2] for T in transforms])
    x0, y0 = np.ceil(pts.min(axis=1))      # rounded inwards: no rim of pixels that no frame covers
    x1, y1 = np.floor(pts.max(axis=1))
    return int(x1 - x0), int(y1 - y0), float(-x0), float(-y0)


def sample_indices(n: int, limit: int = MAX_SAMPLES) -> list[int]:
    """`limit` evenly spaced positions of n items, first and last always included."""
    if n <= limit:
        return list(range(n))
    return sorted({int(round(i)) for i in np.linspace(0, n - 1, limit)})


# -- the stitch --------------------------------------------------------------------------------------------------

def temporal_median(stack: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel median of the valid samples. stack (N,H,W,3) uint8, valid (N,H,W) bool -> (image, sample count).

    Invalid samples are pushed to the end of the sort, so the median sits at the middle of the first `count` entries;
    with an even count the two middle values are averaged. Pixels with no valid sample are 0.
    """
    count = valid.sum(axis=0)
    ordered = np.sort(np.where(valid[..., None], stack, 255).astype(np.uint8), axis=0)
    lo = np.clip((count - 1) // 2, 0, None)[None, ..., None]
    hi = np.clip(count // 2, 0, len(stack) - 1)[None, ..., None]
    a = np.take_along_axis(ordered, np.broadcast_to(lo, (1,) + ordered.shape[1:3] + (3,)), axis=0)[0]
    b = np.take_along_axis(ordered, np.broadcast_to(hi, (1,) + ordered.shape[1:3] + (3,)), axis=0)[0]
    median = ((a.astype(np.uint16) + b.astype(np.uint16) + 1) // 2).astype(np.uint8)
    median[count == 0] = 0
    return median, count


def stitch(frames: list[np.ndarray], transforms: list[np.ndarray], keeps: list[np.ndarray | None]) -> dict:
    """Warp `frames` (BGR, proxy size) into one canvas by `transforms` (frame -> frame 0, 3x3) and take the median.

    `keeps[i]` is a uint8 mask (255 = background, 0 = character/overlay) or None. Returns the plate (uncompleted),
    `seen` (bool canvas mask), per-pixel `count`, and the canvas geometry.
    """
    h, w = frames[0].shape[:2]
    cw, ch, ox, oy = canvas_for(transforms, w, h)
    if cw > MAX_CANVAS_WIDTHS * w or ch > MAX_CANVAS_WIDTHS * h:
        raise UserError(f"the camera path spans {cw}x{ch} px for {w}x{h} frames: it is wrong, run the camera check again")
    inside = np.zeros((h, w), np.uint8)
    inside[EDGE_PX:h - EDGE_PX, EDGE_PX:w - EDGE_PX] = 255
    stack = np.zeros((len(frames), ch, cw, 3), np.uint8)
    valid = np.zeros((len(frames), ch, cw), bool)
    mats = []
    for i, (frame, T, keep) in enumerate(zip(frames, transforms, keeps)):
        M = (np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], float) @ T)[:2]
        mats.append(M)
        stack[i] = cv2.warpAffine(frame, M, (cw, ch), flags=cv2.INTER_LINEAR)
        ok = inside if keep is None else cv2.bitwise_and(inside, keep)
        valid[i] = cv2.warpAffine(ok, M, (cw, ch), flags=cv2.INTER_NEAREST) > 127
    plate, count = temporal_median(stack, valid)
    return {"plate": plate, "count": count, "seen": count > 0, "size": (cw, ch), "origin": (ox, oy), "mats": mats,
            "stack_valid": valid}


def source_match(plate: np.ndarray, frames: list[np.ndarray], mats: list[np.ndarray], valid: np.ndarray) -> dict:
    """How well the plate re-renders the source: per frame, over pixels the plate was built from (not characters),
    the mean gray difference and the share of pixels more than MATCH_BAD_DIFF off. Ghosts and misalignment raise both."""
    h, w = frames[0].shape[:2]
    gray_plate = cv2.GaussianBlur(cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    means, bads = [], []
    for frame, M, v in zip(frames, mats, valid):
        back = cv2.warpAffine(gray_plate, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mask = cv2.warpAffine(v.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 127
        if not mask.any():
            continue
        diff = cv2.absdiff(back, cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0))[mask]
        means.append(float(diff.mean()))
        bads.append(100.0 * float((diff > MATCH_BAD_DIFF).mean()))
    return {"mean_abs": round(float(np.median(means)), 2) if means else 0.0,
            "bad_pct": round(float(np.median(bads)), 2) if bads else 0.0}


def character_keep(masks: list[np.ndarray | None], k: int, grow_px: int = GROW_PX) -> np.ndarray | None:
    """keep-mask (255 = background) for frame k from the sparse character masks: the union of the key frames on both
    sides, grown. None when the shot was not segmented."""
    keys = [i for i, m in enumerate(masks) if m is not None]
    if not keys:
        return None
    before = max((i for i in keys if i <= k), default=keys[0])
    after = min((i for i in keys if i >= k), default=keys[-1])
    char = cv2.bitwise_or(masks[before], masks[after])
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
    return cv2.bitwise_not(cv2.dilate(char, grow))


# -- per shot ----------------------------------------------------------------------------------------------------

def make_pan_plate(project_dir: Path, shot_id: str, segment="auto", runner=None, max_samples: int = MAX_SAMPLES) -> dict:
    """Stitch the shot's pan plate into shots/<id>/layers/pan_plate_vNNN/pan_plate.png.

    `segment` is a callable proxy BGR frame -> soft alpha 0..1 (characters), "auto" for the camera check's model, or
    None for no character masking. `runner` is the LaMa runner for never-seen pixels (default: the real model).
    """
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    shot = next((s for s in doc["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"no shot {shot_id} in {project_dir.name}")
    if shot.get("status") != "accepted":
        raise UserError(f"{shot_id} is {shot.get('status', 'not checked')}: only accepted shots get a plate")
    try:
        entry = camera_check.read_paths(project_dir)["shots"].get(shot_id)
    except FileNotFoundError:
        raise UserError("no camera path yet: run the camera check first (`lve intake camera`)") from None
    if entry is None or entry["start_f"] != shot["start_f"]:
        raise UserError(f"camera path of {shot_id} is out of date: run the camera check again")
    path = entry["world"]
    proj = load_project(project_dir)
    if segment == "auto":
        segment = camera_check.character_masker(project_dir, proj["intake"]["camera"].get("character_model", camera_check.CHARACTER_MODEL))
    masks = proj.get("overlay_masks") or []

    usable = [k for k, m in enumerate(path) if m is not None]
    if not usable:
        raise UserError(f"{shot_id} has no measurable frames")
    wanted = {usable[i] for i in sample_indices(len(usable), max_samples)}
    proxy = project_dir / proj["proxy"]["file"]
    frames: dict[int, np.ndarray] = {}
    chars: list[np.ndarray | None] = []
    for k, bgr in enumerate(media.iter_frames(proxy, start=shot["start_f"], stop=shot["end_f"] + 1)):
        if segment is not None and k % camera_check.MASK_EVERY == 0:
            chars.append(((segment(bgr) >= camera_check.MASK_ALPHA) * 255).astype(np.uint8))
        else:
            chars.append(None)
        if k in wanted:
            frames[k] = bgr
    order = sorted(frames)
    h, w = frames[order[0]].shape[:2]
    keeps = []
    for k in order:
        char = character_keep(chars, k)
        ov = overlays.keep_mask(masks, shot["start_f"] + k, w, h)
        keeps.append(char if ov is None else (ov if char is None else cv2.bitwise_and(char, ov)))
    transforms = [to_proxy_scale(path[k]) for k in order]

    t0 = time.perf_counter()
    result = stitch([frames[k] for k in order], transforms, keeps)
    plate, seen = result["plate"], result["seen"]
    hole = ((~seen) * 255).astype(np.uint8)
    filled_info: list[dict] = []
    if hole.any():
        plate, filled_info = clean_plate.inpaint(plate, hole, runner)
    match = source_match(plate, [frames[k] for k in order], result["mats"], result["stack_valid"])
    seconds = round(time.perf_counter() - t0, 2)

    layers_dir = project_dir / "shots" / shot_id / "layers"
    out_dir = layers_dir / f"{SUBDIR}{len(list(layers_dir.glob(SUBDIR + '[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir(parents=True)
    cv2.imwrite(str(out_dir / "pan_plate.png"), plate)
    cv2.imwrite(str(out_dir / "hole_mask.png"), hole)
    cw, ch = result["size"]
    hole_pct = round(100 * float((hole > 0).mean()), 3)
    warnings = []
    if match["bad_pct"] > MATCH_WARN_PCT:
        warnings.append(f"the re-rendered frames are off by more than {MATCH_BAD_DIFF} grey levels on {match['bad_pct']} % of pixels: "
                        f"check the plate for ghosts or a wrong camera path")
    warnings += [f"never-seen area {i['box']} fills {i['hole_in_crop_pct']} % of its crop: expect a weak fill"
                 for i in filled_info if i["hole_in_crop_pct"] > clean_plate.BIG_HOLE_PCT]
    record = {"shot": shot_id, "start_f": shot["start_f"], "size": [cw, ch], "frame_size": [w, h],
              "origin": [round(result["origin"][0], 3), round(result["origin"][1], 3)],
              "frames_used": [shot["start_f"] + k for k in order], "characters_masked": segment is not None,
              "overlay_masks": len(masks), "hole_pct": hole_pct, "filled_by": "LaMa" if filled_info else None,
              "source_match": match, "seconds": seconds, "warnings": warnings,
              "frame_to_canvas": {str(shot["start_f"] + k): [[round(float(v), 4) for v in row] for row in M]
                                  for k, M in zip(order, result["mats"])}}
    (out_dir / "pan_plate.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "layers_pan_plate", shot=shot_id, file=(out_dir / "pan_plate.png").relative_to(project_dir).as_posix(),
                 size=[cw, ch], hole_pct=hole_pct, seconds=seconds)
    return {**record, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("panplate", help="2d: stitch the wide background plate of a panning shot from its own frames")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_002")
    p.add_argument("--samples", type=int, default=MAX_SAMPLES, help=f"frames in the median (default {MAX_SAMPLES})")
    p.add_argument("--no-characters", action="store_true", help="do not mask characters (no segmentation model)")

    def run(args):
        res = make_pan_plate(resolve_project(args.project), args.shot, None if args.no_characters else "auto",
                             max_samples=args.samples)
        print(f"{res['shot']}: {res['size'][0]}x{res['size'][1]} plate from {len(res['frames_used'])} frames, "
              f"{res['hole_pct']} % never seen{' (LaMa)' if res['filled_by'] else ''}, "
              f"source match {res['source_match']['bad_pct']} % off -> {res['folder']}/pan_plate.png")
        for w in res["warnings"]:
            print(f"  warning: {w}")

    p.set_defaults(func=run)
