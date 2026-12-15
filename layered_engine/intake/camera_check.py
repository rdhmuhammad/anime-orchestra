"""0c — camera & background check per shot (task TASK-007).

Spec: wiki patterns/intake/camera-background-check, decisions/reject-heavy-camera-and-moving-backgrounds.

For each consecutive frame pair inside a shot (proxy, half size, gray):
  * global motion prev→cur: ORB + RANSAC similarity (dx, dy, scale, rotation); phaseCorrelate fallback,
  * background residual: share of pixels still changing after warping prev onto cur.
Per shot: extent of the cumulative camera path, median residual → accept / reject with a readable reason.
Overlay masks (burned-in logos/captions, TASK-034) are excluded from feature detection and from the residual.
Character masks (TASK-018): the cutout model runs on the proxy every MASK_EVERY frames, the masks of the two
surrounding key frames are united (and grown) for the frames in between, and the result is ignored like an overlay.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from layered_engine import media, overlays
from layered_engine.intake.shots import read_shots, write_shots, SHOTS_NAME
from layered_engine.project import append_event, load_project, resolve_project

ANALYSIS_SCALE = 0.5        # of the proxy
DIFF_THRESHOLD = 25         # gray levels, after a 5x5 blur, for a pixel to count as "changed"
FLASH_JUMP = 30.0           # mean-brightness jump that marks a pair as a flash and skips it
MIN_INLIERS = 15
HOLD_PCT = 2.0              # below this translation extent the camera move is "hold" (handheld drift)
RELIABLE_INLIERS = 30       # fewer matches than this: background mostly hidden, frame left out of the path
RE_KEY_SHIFT = 0.3          # move the reference frame once the camera is 30% of a frame away from it
MAX_UNRELIABLE_PCT = 50.0   # more unmeasurable frames than this: reject, camera motion unknown
PATH_NAME = "intake/camera_path.json"
PATH_MEDIAN = 5             # frames: a camera path is smooth, so single-frame estimate spikes are filtered out

MASK_EVERY = 4              # frames between segmentation runs (the model is the slow part)
MASK_ALPHA = 0.3            # soft foreground probability above this counts as character
MASK_GROW_PX = 9            # analysis pixels: covers the edge halo and the motion between two key frames
CHARACTER_MODEL = "anime"   # key of layers.cutout.MODELS; project.json intake.camera.character_model overrides, null = off

_orb = cv2.ORB_create(nfeatures=800)
_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def estimate_motion(prev: np.ndarray, cur: np.ndarray, keep_prev: np.ndarray | None = None,
                    keep_cur: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """2x3 similarity matrix mapping prev → cur, and the number of RANSAC inliers (0 = fallback used).

    keep_* are optional uint8 masks (255 = analyse, 0 = ignore, e.g. a burned-in logo) for each image.
    """
    kp1, d1 = _orb.detectAndCompute(prev, keep_prev)
    kp2, d2 = _orb.detectAndCompute(cur, keep_cur)
    if d1 is not None and d2 is not None and len(kp1) >= MIN_INLIERS and len(kp2) >= MIN_INLIERS:
        matches = _matcher.match(d1, d2)
        if len(matches) >= MIN_INLIERS:
            src = np.float32([kp1[m.queryIdx].pt for m in matches])
            dst = np.float32([kp2[m.trainIdx].pt for m in matches])
            M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is not None and inliers is not None and int(inliers.sum()) >= MIN_INLIERS:
                return M, int(inliers.sum())
    win = cv2.createHanningWindow(prev.shape[::-1], cv2.CV_32F)
    a, b = prev.astype(np.float32), cur.astype(np.float32)
    if keep_prev is not None or keep_cur is not None:   # fill ignored areas with the mean so they carry no signal
        a = np.where(keep_prev == 0, a[keep_prev != 0].mean(), a) if keep_prev is not None else a
        b = np.where(keep_cur == 0, b[keep_cur != 0].mean(), b) if keep_cur is not None else b
    (dx, dy), _ = cv2.phaseCorrelate(a, b, win)
    return np.float32([[1, 0, dx], [0, 1, dy]]), 0


def residual_fraction(prev: np.ndarray, cur: np.ndarray, M: np.ndarray, keep_prev: np.ndarray | None = None,
                      keep_cur: np.ndarray | None = None) -> float:
    h, w = cur.shape
    warped = cv2.warpAffine(prev, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ones = np.full_like(prev, 255)
    if keep_prev is not None:
        ones = keep_prev                    # ignored pixels of the previous frame are not valid after warping either
    valid = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST)
    if keep_cur is not None:
        valid = cv2.bitwise_and(valid, keep_cur)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    diff = cv2.absdiff(cv2.GaussianBlur(cur, (5, 5), 0), cv2.GaussianBlur(warped, (5, 5), 0))
    n = int(valid.sum())
    return float(((diff > DIFF_THRESHOLD) & valid).sum()) / n if n else 0.0


def decompose(M: np.ndarray) -> tuple[float, float, float, float]:
    a, b = float(M[0, 0]), float(M[1, 0])
    return float(M[0, 2]), float(M[1, 2]), math.hypot(a, b), math.degrees(math.atan2(b, a))


def _h(M: np.ndarray) -> np.ndarray:
    return np.vstack([M, [0.0, 0.0, 1.0]])


def _median_filter(values: list[float], width: int = PATH_MEDIAN) -> list[float]:
    """Sliding median. Frames the matcher got wrong for a moment (parallax makes the similarity fit flip between near
    and far objects) otherwise decide a shot's extent on their own. The ends are padded by odd reflection so a steady
    pan keeps its full extent instead of losing a frame of motion at each end."""
    v = np.asarray(values, float)
    half = min(width // 2, len(v) - 1)
    if half < 1:
        return [float(x) for x in v]
    padded = np.pad(v, half, mode="reflect", reflect_type="odd")
    return [float(np.median(padded[i:i + 2 * half + 1])) for i in range(len(v))]


def analyse_pairs(frames: list[np.ndarray], keeps: list[np.ndarray | None] | None = None) -> dict:
    """Camera path extent and residual for one shot's frames (gray, analysis size).

    Every frame is registered to a reference frame (frame 0) instead of being chained frame to frame: chaining
    accumulates sub-pixel error into fake pans and rotations on static shots. The reference only moves on when the
    camera has travelled far from it (RE_KEY_SHIFT of the frame), never just because matching got weak: weak matching
    usually means a big moving object (a passing train) covers the background, and re-keying onto those frames
    turns the object's motion into fake camera motion (real-clip test, 2026-12-14). Frames with fewer than
    RELIABLE_INLIERS matches are left out of the camera path and reported as `unreliable_pct`.
    Flat frames (white-out) and frames far from the reference brightness (impact flash) are skipped.
    `keeps` holds one overlay keep-mask per frame (or None): masked areas are ignored for matching and residual.
    """
    keeps = keeps or [None] * len(frames)
    h, w = frames[0].shape
    ref, keep_ref, ref_to_world = frames[0], keeps[0], np.eye(3)
    world = [np.eye(3)]                     # frame -> frame-0 coordinates, per usable frame
    usable = [0]
    unreliable = 0
    for k in range(1, len(frames)):
        cur = frames[k]
        if float(cur.std()) < 4.0 or abs(float(cur.mean()) - float(ref.mean())) > FLASH_JUMP:
            continue
        M, inliers = estimate_motion(ref, cur, keep_ref, keeps[k])
        if inliers < RELIABLE_INLIERS:
            unreliable += 1
            continue
        cur_to_world = ref_to_world @ np.linalg.inv(_h(M))
        world.append(cur_to_world)
        usable.append(k)
        if abs(M[0, 2]) > RE_KEY_SHIFT * w or abs(M[1, 2]) > RE_KEY_SHIFT * h:
            ref, keep_ref, ref_to_world = cur, keeps[k], cur_to_world  # overlap with the reference is getting thin
    path: list = [None] * len(frames)        # frame k -> frame-0 coordinates (2x3), None where not measurable
    for idx, T in zip(usable, world):
        path[idx] = [[round(float(v), 5) for v in row] for row in T[:2]]
    xs, ys, scales, rots, residuals = [], [], [], [], []
    for T in world:
        inv = np.linalg.inv(T)               # frame-0 -> frame k
        dx, dy, s, r = decompose(inv[:2])
        xs.append(dx), ys.append(dy), scales.append(s), rots.append(r)
    for (i, Ti), (j, Tj) in zip(zip(usable, world), zip(usable[1:], world[1:])):
        if j != i + 1:
            continue
        rel = (np.linalg.inv(Tj) @ Ti)[:2]   # frame i -> frame j
        residuals.append(residual_fraction(frames[i], frames[j], rel.astype(np.float32), keeps[i], keeps[j]))
    xs, ys, scales, rots = (_median_filter(v) for v in (xs, ys, scales, rots))
    return {
        "pan_pct": [100.0 * (max(xs) - min(xs)) / w, 100.0 * (max(ys) - min(ys)) / h],
        "scale_pct": 100.0 * (max(scales) - min(scales)),
        "rot_deg": max(rots) - min(rots),
        "bg_residual_pct": 100.0 * float(np.median(residuals)) if residuals else 0.0,
        "unreliable_pct": 100.0 * unreliable / max(len(frames) - 1, 1),
        "path": path,
    }


def classify(metrics: dict, cfg: dict) -> tuple[str, str | None, str]:
    """Return (status, reason, move)."""
    reasons = []
    pan = max(metrics["pan_pct"])
    if pan > cfg["max_pan_pct"]:
        reasons.append(f"pan {pan:.0f}% > {cfg['max_pan_pct']:g}%")
    if metrics["scale_pct"] > cfg["max_scale_pct"]:
        reasons.append(f"zoom {metrics['scale_pct']:.1f}% > {cfg['max_scale_pct']:g}%")
    if metrics["rot_deg"] > cfg["max_rot_deg"]:
        reasons.append(f"rotation {metrics['rot_deg']:.1f}° > {cfg['max_rot_deg']:g}°")
    if metrics["bg_residual_pct"] > cfg["max_bg_residual_pct"]:
        reasons.append(f"background moving {metrics['bg_residual_pct']:.1f}% > {cfg['max_bg_residual_pct']:g}%")
    if metrics.get("unreliable_pct", 0.0) > MAX_UNRELIABLE_PCT:
        reasons.append(f"camera unmeasurable: background hidden in {metrics['unreliable_pct']:.0f}% of frames")
    move = "hold" if pan < HOLD_PCT else "truck"
    return ("rejected", "; ".join(reasons), move) if reasons else ("accepted", None, move)


def character_masker(project_dir: Path, model: str | None):
    """Callable proxy BGR frame -> soft alpha 0..1, or None when masking is off or the model weights are not
    installed (nothing is downloaded here: the check then runs unmasked, as before TASK-018)."""
    if not model:
        return None
    from layered_engine.layers import cutout

    try:
        directory = cutout.models_dir()
        name = cutout.MODELS[model]
    except Exception:
        return None
    if not (directory / name / f"{name}.onnx").is_file():
        return None
    session = cutout.get_session(model, directory)
    return lambda bgr: cutout.predict_alpha(bgr, session)


def character_keeps(masks: list[np.ndarray | None], keeps: list, every: int = MASK_EVERY) -> list:
    """Per-frame keep-masks (255 analyse / 0 ignore) from sparse character masks.

    `masks[k]` is a binary uint8 character mask (255 = character) at analysis size for frames the model ran on,
    else None. Frame k ignores the union of the key frames on both sides of it, so a character that walked
    between two key frames is still covered. Overlay keep-masks are combined (a pixel is analysed only if both agree).
    """
    n = len(masks)
    key_idx = [i for i, m in enumerate(masks) if m is not None]
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MASK_GROW_PX + 1, 2 * MASK_GROW_PX + 1))
    out = []
    for k in range(n):
        if not key_idx:
            out.append(keeps[k])
            continue
        before = max((i for i in key_idx if i <= k), default=key_idx[0])
        after = min((i for i in key_idx if i >= k), default=key_idx[-1])
        char = cv2.dilate(cv2.bitwise_or(masks[before], masks[after]), grow)
        keep = cv2.bitwise_not(char)
        out.append(keep if keeps[k] is None else cv2.bitwise_and(keep, keeps[k]))
    return out


def check_shots(project_dir: Path, only: set[str] | None = None) -> dict:
    """Camera & background check. `only` limits the analysis to those shot ids (Gate 0 cut edits)."""
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    cfg = proj["intake"]["camera"]
    doc = read_shots(project_dir)
    proxy = project_dir / proj["proxy"]["file"]
    size = (round(proj["proxy"]["width"] * ANALYSIS_SCALE), round(proj["proxy"]["height"] * ANALYSIS_SCALE))
    masks = proj.get("overlay_masks") or []
    model = cfg.get("character_model", CHARACTER_MODEL)
    segment = character_masker(project_dir, model)

    class Shot:
        """Frames of one shot, collected while the proxy is decoded once, in order."""

        def __init__(self) -> None:
            self.frames: list[np.ndarray] = []
            self.keeps: list[np.ndarray | None] = []
            self.chars: list[np.ndarray | None] = []

        def add(self, f: int, bgr: np.ndarray) -> None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            self.frames.append(cv2.resize(gray, size, interpolation=cv2.INTER_AREA))
            self.keeps.append(overlays.keep_mask(masks, f, *size))
            char = None
            if segment is not None and len(self.chars) % MASK_EVERY == 0:   # proxy-resolution frame only
                alpha = cv2.resize(segment(bgr), size, interpolation=cv2.INTER_AREA)
                char = ((alpha >= MASK_ALPHA) * 255).astype(np.uint8)
            self.chars.append(char)

        def all_keeps(self) -> list:
            return character_keeps(self.chars, self.keeps) if segment is not None else self.keeps

    paths: dict[str, dict] = {}

    def keep_path(shot: dict, cur: Shot) -> None:
        paths[shot["id"]] = {"start_f": shot["start_f"], "world": _finish(shot, cur.frames, cur.all_keeps(), cfg)}

    if only is None:                      # one sequential pass over the whole proxy
        shot_iter = iter(doc["shots"])
        shot = next(shot_iter, None)
        cur = Shot()
        for f, bgr in enumerate(media.iter_frames(proxy)):
            while shot is not None and f > shot["end_f"]:
                keep_path(shot, cur)
                cur, shot = Shot(), next(shot_iter, None)
            if shot is None:
                break
            cur.add(f, bgr)
        if shot is not None:
            keep_path(shot, cur)
    else:
        for shot in doc["shots"]:
            if shot["id"] in only:
                cur = Shot()
                for f, bgr in enumerate(media.iter_frames(proxy, start=shot["start_f"], stop=shot["end_f"] + 1),
                                        start=shot["start_f"]):
                    cur.add(f, bgr)
                keep_path(shot, cur)
    doc["camera_check"] = {**cfg, "analysis_scale": ANALYSIS_SCALE, "diff_threshold": DIFF_THRESHOLD,
                           "overlay_masks": masks, "character_masks": {"model": model if segment is not None else None, "every": MASK_EVERY}}
    write_shots(project_dir, doc)
    write_paths(project_dir, size, paths, merge=only is not None, keep_ids={s["id"] for s in doc["shots"]})
    rejected = [s for s in doc["shots"] if s["status"] == "rejected"]
    append_event(project_dir, "intake_camera_check", files=[SHOTS_NAME], accepted=len(doc["shots"]) - len(rejected),
                 rejected=len(rejected), **({"only": sorted(only)} if only is not None else {}))
    return doc


def write_paths(project_dir: Path, size: tuple[int, int], paths: dict, merge: bool, keep_ids: set[str]) -> None:
    """intake/camera_path.json: per shot and frame the 2x3 matrix taking that frame into the shot's first frame."""
    file = Path(project_dir) / PATH_NAME
    old = read_paths(project_dir)["shots"] if merge and file.is_file() else {}
    shots = {sid: v for sid, v in {**old, **paths}.items() if sid in keep_ids}
    doc = {"analysis_scale": ANALYSIS_SCALE, "size": list(size), "shots": shots}
    file.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")


def read_paths(project_dir: Path) -> dict:
    return json.loads((Path(project_dir) / PATH_NAME).read_text(encoding="utf-8"))


def _finish(shot: dict, frames: list[np.ndarray], keeps: list, cfg: dict) -> list:
    """Classify one shot and return its camera path (see analyse_pairs)."""
    if len(frames) < 2:
        metrics = {"pan_pct": [0.0, 0.0], "scale_pct": 0.0, "rot_deg": 0.0, "bg_residual_pct": 0.0,
                   "unreliable_pct": 0.0, "path": [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]] * len(frames)}
    else:
        metrics = analyse_pairs(frames, keeps)
    status, reason, move = classify(metrics, cfg)
    shot["camera"] = {"move": move, "pan_pct": [round(v, 2) for v in metrics["pan_pct"]],
                      "scale_pct": round(metrics["scale_pct"], 2), "rot_deg": round(metrics["rot_deg"], 2),
                      "unreliable_pct": round(metrics["unreliable_pct"], 1)}
    shot["bg_residual_pct"] = round(metrics["bg_residual_pct"], 2)
    shot["status"] = status
    if reason:
        shot["reason"] = reason
    else:
        shot.pop("reason", None)
    return metrics["path"]


def add_cli(steps) -> None:
    p = steps.add_parser("camera", help="0c: camera & background check; accept or reject each shot")
    p.add_argument("project")

    def run(args):
        doc = check_shots(resolve_project(args.project))
        for s in doc["shots"]:
            cam = s["camera"]
            print(f"  {s['id']}: {s['status']:8s} {cam['move']:5s} pan {cam['pan_pct'][0]:.1f}%/"
                  f"{cam['pan_pct'][1]:.1f}% residual {s['bg_residual_pct']:.1f}%"
                  + (f" — {s['reason']}" if s.get("reason") else ""))

    p.set_defaults(func=run)
