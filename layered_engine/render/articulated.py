"""Articulated character renderer: parts + spline keyframes -> frames (task TASK-025, the Phase 2 done test).

Spec: wiki concepts/layer-3a-motion-extraction (Phase 2 done test) and concepts/layer-4-composite-and-encode.

This is the Python reference renderer: forward kinematics on the part tree, premultiplied bilinear warps, plain
straight-alpha 'over' onto the clean plate. The browser preview (web/preview) implements the same maths for the GUI;
this one exists so tests and the gate checks can measure what the viewer shows.

Transform of a part (rest image -> frame): A_part = A_parent . Rot(pivot_part, delta_part), the root also gets the
character's translation. delta = local angle now (from the splines) - local angle at rest (stored with the parts).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from layered_engine import rig
from layered_engine.errors import UserError
from layered_engine.motion import spline
from layered_engine.project import append_event, resolve_project

PIXEL_COVERED = 250          # alpha (0..255) from which a pixel counts as solid
GAP_ERODE_PX = 2             # joint checks look this far inside the silhouette (edge pixels are soft by design)
GAP_ANGLES = (-45, 45)
POSED_DISC_SHARE = 0.7       # per-frame check: the inner part of the cap disc (bilinear sampling blurs the cap's own rim)
STALL_SHARE = 0.1            # a key that is not a turning point may move at least this share of its neighbours' speed
MIN_MOVING = {"deg": 0.15, "frame_fraction": 0.0005}   # per frame: slower than this a segment counts as "not moving"


# -- kinematics -----------------------------------------------------------------------------------------------------

def rotation_about(pivot, degrees: float) -> np.ndarray:
    """3x3 rotation about `pivot`; a positive angle turns the same way atan2(dy, dx) grows (clockwise on screen)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    px, py = pivot
    return np.array([[c, -s, px - c * px + s * py], [s, c, py - s * px - c * py], [0.0, 0.0, 1.0]])


def translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def transforms(parts: dict, deltas: dict[str, float], offset=(0.0, 0.0)) -> dict[str, np.ndarray]:
    """Part -> 3x3 matrix taking rest-image coordinates to the posed frame. `parts[p]` has pivot_xy and parent."""
    out: dict[str, np.ndarray] = {}
    for p in rig.depth_first(parts):
        parent = parts[p].get("parent")
        base = out[parent] if parent in out else translation(*offset)
        out[p] = base @ rotation_about(parts[p]["pivot_xy"], deltas.get(p, 0.0))
    return out


def draw_order(parts: dict) -> list[str]:
    return sorted(parts, key=lambda p: rig.Z_ORDER.index(p))


def render_parts(parts: dict, mats: dict[str, np.ndarray], size: tuple[int, int], background=None) -> np.ndarray:
    """BGR frame (over `background`, a BGR image) or, with none, a float BGRA premultiplied canvas converted to uint8 BGRA."""
    w, h = size
    canvas = np.zeros((h, w, 4), np.float32)
    for p in draw_order(parts):
        img = parts[p]["layer"]
        a = img[..., 3:4].astype(np.float32) / 255.0
        premult = np.concatenate([img[..., :3].astype(np.float32) * a, a * 255.0], axis=2)
        m = mats[p]
        if not np.allclose(m, np.eye(3), atol=1e-9):
            premult = cv2.warpAffine(premult, m[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        inv = 1.0 - premult[..., 3:4] / 255.0
        canvas = premult + canvas * inv
    alpha = canvas[..., 3:4] / 255.0
    if background is not None:
        out = canvas[..., :3] + (1.0 - alpha) * background.astype(np.float32)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    color = np.divide(canvas[..., :3], alpha, out=np.zeros_like(canvas[..., :3]), where=alpha > 1e-6)
    return np.clip(np.rint(np.concatenate([color, canvas[..., 3:4]], axis=2)), 0, 255).astype(np.uint8)


# -- the joint gap test (TASK-023 acceptance) -----------------------------------------------------------------------

def joint_gap_test(layer: np.ndarray, parts: dict, angles=GAP_ANGLES) -> dict:
    """Rotate each part about its pivot by each angle and count solid pixels around the joint that stop being covered.

    `parts[p]` needs layer, pivot_xy, parent and cap_radius. The region checked is the cap disc around the pivot, limited
    to pixels well inside the original silhouette; the rest pose must cover it fully, and so must every rotation.
    """
    h, w = layer.shape[:2]
    solid = (layer[..., 3] >= PIXEL_COVERED).astype(np.uint8)
    inside = cv2.erode(solid, np.ones((2 * GAP_ERODE_PX + 1,) * 2, np.uint8)).astype(bool)
    yy, xx = np.mgrid[0:h, 0:w]
    results = []
    for p, info in parts.items():
        if info.get("parent") is None:
            continue
        px, py = info["pivot_xy"]
        region = inside & (np.hypot(xx - px, yy - py) <= max(info["cap_radius"], 1.0))
        total = int(region.sum())
        for angle in angles:
            canvas = render_parts(parts, transforms(parts, {p: float(angle)}), (w, h))
            missing = int((region & (canvas[..., 3] < PIXEL_COVERED)).sum())
            results.append({"part": p, "angle": angle, "checked_px": total, "missing_px": missing})
    worst = max((r["missing_px"] for r in results), default=0)
    return {"angles": list(angles), "worst_gap_px": worst, "passed": worst == 0, "results": results}


# -- driving the parts from motion ----------------------------------------------------------------------------------

def load_rig(parts_folder: Path) -> dict:
    """{doc, size, parts} from shots/<id>/layers/parts_vNNN/, parts keyed by rig part name with their images."""
    parts_folder = Path(parts_folder)
    doc = json.loads((parts_folder / "parts.json").read_text(encoding="utf-8"))
    parts = {}
    for p, info in doc["parts"].items():
        parent = info["parent_id"][len(doc["character"]) + 1:] if info["parent_id"] else None
        img = cv2.imread(str(parts_folder / info["file"]), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            raise UserError(f"{parts_folder / info['file']} is not a readable RGBA image")
        parts[p] = {**info, "parent": parent, "layer": img}
    return {"doc": doc, "size": tuple(doc["canvas"]), "parts": parts}


def pose_for_frames(rig_data: dict, motion: dict, char_id: str, frames) -> list[tuple[dict, tuple[float, float]]]:
    """(angle deltas, root offset in px) per frame, from the spline channels and the rest pose."""
    frames = np.asarray(list(frames), dtype=np.float64)
    channels = motion["characters"][char_id]["channels"]
    w, h = rig_data["size"]
    rest_root = rig_data["doc"]["rest_root"]
    sampled = {n: spline.evaluate(c["keys"], frames, c["interpolation"], c.get("hold_frames", ())) for n, c in channels.items()}
    out = []
    for i in range(len(frames)):
        deltas = {p: float(rig.wrap180(sampled[p][i] - info["rest_angle_deg"]))
                  for p, info in rig_data["parts"].items() if p in sampled}
        offset = ((float(sampled["root_x"][i]) - rest_root[0]) * w, (float(sampled["root_y"][i]) - rest_root[1]) * h) \
            if "root_x" in sampled and "root_y" in sampled else (0.0, 0.0)
        out.append((deltas, offset))
    return out


def render_motion(rig_data: dict, motion: dict, char_id: str, plate: np.ndarray | None = None, frames=None):
    """Yield posed BGR frames (over `plate`) for the given frame numbers (default: every frame of the motion)."""
    frames = list(range(motion["duration_frames"]) if frames is None else frames)
    for (deltas, offset) in pose_for_frames(rig_data, motion, char_id, frames):
        mats = transforms(rig_data["parts"], deltas, offset)
        yield render_parts(rig_data["parts"], mats, rig_data["size"], plate)


def smoothness(motion: dict, char_id: str) -> dict:
    """No stop-and-go: velocity is continuous at every key, and no key stalls a movement that goes on through it."""
    report = {}
    for name, ch in motion["characters"][char_id]["channels"].items():
        keys = ch["keys"]
        jump = spline.max_velocity_jump(keys, ch["interpolation"])
        stalls = 0
        checked = 0
        for i in range(1, len(keys) - 1):
            before = keys[i]["v"] - keys[i - 1]["v"]
            after = keys[i + 1]["v"] - keys[i]["v"]
            speed_b = abs(before) / (keys[i]["f"] - keys[i - 1]["f"])
            speed_a = abs(after) / (keys[i + 1]["f"] - keys[i]["f"])
            if before * after <= 0 or min(speed_a, speed_b) < MIN_MOVING.get(ch.get("unit"), 0.15):
                continue                                      # a turning point or a quiet stretch may stop
            checked += 1
            f = keys[i]["f"]
            v = float(abs(spline.evaluate(keys, f + 1e-3, ch["interpolation"]) - spline.evaluate(keys, f - 1e-3, ch["interpolation"]))[0] / 2e-3)
            if v < STALL_SHARE * min(speed_a, speed_b):
                stalls += 1
        report[name] = {"keys": len(keys), "max_velocity_jump": round(jump, 6), "pass_through_keys": checked, "stalled_keys": stalls}
    return {"channels": report, "passed": all(c["max_velocity_jump"] < 1e-2 and c["stalled_keys"] == 0 for c in report.values())}


def frame_gap_check(rig_data: dict, motion: dict, char_id: str, frames=None, sample_every: int = 1) -> dict:
    """In the rendered frames, solid pixels around every joint (cap disc) must still be solid after posing."""
    parts = rig_data["parts"]
    w, h = rig_data["size"]
    frames = list(range(motion["duration_frames"]) if frames is None else frames)[::sample_every]
    base = np.zeros((h, w, 3), np.uint8)
    posed = pose_for_frames(rig_data, motion, char_id, frames)
    yy, xx = np.mgrid[0:h, 0:w]
    regions = {}
    for p, info in parts.items():
        if info["parent"] is None:
            continue
        solid = np.zeros((h, w), np.uint8)
        for q in (p, info["parent"]):
            solid |= (parts[q]["layer"][..., 3] >= PIXEL_COVERED).astype(np.uint8)
        inside = cv2.erode(solid, np.ones((2 * GAP_ERODE_PX + 1,) * 2, np.uint8)).astype(bool)
        px, py = info["pivot_xy"]
        regions[p] = np.argwhere(inside & (np.hypot(xx - px, yy - py) <= max(POSED_DISC_SHARE * info["cap_radius"], 1.0)))
    worst, worst_at = 0, None
    for f, (deltas, offset) in zip(frames, posed):
        mats = transforms(parts, deltas, offset)
        alpha = render_parts(parts, mats, (w, h))[..., 3]
        for p, pts in regions.items():
            if not len(pts):
                continue
            moved = (mats[parts[p]["parent"]] @ np.vstack([pts[:, 1], pts[:, 0], np.ones(len(pts))]))[:2]
            xi, yi = np.rint(moved[0]).astype(int), np.rint(moved[1]).astype(int)
            on = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            missing = int((alpha[yi[on], xi[on]] < PIXEL_COVERED).sum())
            if missing > worst:
                worst, worst_at = missing, {"frame": f, "part": p}
    return {"frames_checked": len(frames), "worst_missing_px": worst, "worst_at": worst_at, "passed": worst == 0}


# -- project level ------------------------------------------------------------------------------------------------

def latest_motion(project_dir: Path, shot_id: str) -> Path:
    from layered_engine.layers.clean_plate import latest_version

    folder = latest_version(Path(project_dir) / "shots" / shot_id / "motion")
    if folder is None or not (folder / "motion_keyframes.json").is_file():
        raise UserError(f"{shot_id} has no motion: run `lve pose {Path(project_dir).name} {shot_id}` first")
    return folder / "motion_keyframes.json"


def _writer(path: Path, size, fps):
    from layered_engine import media

    try:
        return media.VideoWriter(path, size[0], size[1], fps), None
    except Exception:                                         # no FFmpeg: OpenCV's mp4v is good enough for a preview
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        return None, vw


def make_preview(project_dir: Path, shot_id: str, motion_file: Path | None = None, parts_version: str | None = None,
                 fps: float = 24.0, web: bool = True) -> dict:
    """Render the articulated character over the clean plate to shots/<id>/preview/rig_vNNN/ (preview.mp4 + report.json
    and, with `web`, the browser preview that plays the same keyframes)."""
    from layered_engine.layers.parts import latest_parts

    project_dir = Path(project_dir)
    layers_dir = project_dir / "shots" / shot_id / "layers"
    parts_folder = layers_dir / parts_version if parts_version else latest_parts(project_dir, shot_id)
    rig_data = load_rig(parts_folder)
    motion_path = Path(motion_file) if motion_file else latest_motion(project_dir, shot_id)
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    from layered_engine import contracts

    contracts.check(contracts.validate_motion_keyframes(motion))
    char_id = rig_data["doc"]["character"]
    if char_id not in motion["characters"]:
        raise UserError(f"{motion_path.name} has no motion for {char_id} (it has {', '.join(motion['characters'])})")
    from layered_engine.layers.clean_plate import latest_plate

    plate_file = latest_plate(project_dir, shot_id)
    plate = cv2.imread(str(plate_file), cv2.IMREAD_COLOR) if plate_file else None
    w, h = rig_data["size"]
    if plate is None:
        plate = np.full((h, w, 3), 96, np.uint8)
    elif plate.shape[:2] != (h, w):
        raise UserError(f"the clean plate is {plate.shape[1]}x{plate.shape[0]} but the parts are {w}x{h}")
    out_root = project_dir / "shots" / shot_id / "preview"
    out_root.mkdir(parents=True, exist_ok=True)
    out_dir = out_root / f"rig_v{len(list(out_root.glob('rig_v[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir()
    t0 = time.perf_counter()
    writer, cv_writer = _writer(out_dir / "preview.mp4", (w, h), fps)
    n = 0
    try:
        for frame in render_motion(rig_data, motion, char_id, plate):
            (writer.write if writer else cv_writer.write)(frame)
            n += 1
    finally:
        if writer:
            writer.close()
        else:
            cv_writer.release()
    seconds = round(time.perf_counter() - t0, 2)
    smooth = smoothness(motion, char_id)
    gaps = frame_gap_check(rig_data, motion, char_id)
    report = {"shot": shot_id, "character": char_id, "parts": parts_folder.name,
              "motion": motion_path.relative_to(project_dir).as_posix() if project_dir in motion_path.parents else str(motion_path),
              "frames": n, "fps": fps, "render_seconds": seconds, "smoothness": smooth, "joint_gaps": gaps,
              "passed": smooth["passed"] and gaps["passed"]}
    if web:
        from layered_engine.render import web_preview

        report["web"] = web_preview.write(out_dir, rig_data, motion, char_id, parts_folder, plate_file, fps)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "render_rig_preview", shot=shot_id, folder=out_dir.relative_to(project_dir).as_posix(),
                 frames=n, passed=report["passed"], seconds=seconds)
    return {**report, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("rig-preview", help="Phase 2 done test: drive the character parts from the pose splines, render a 24 fps preview")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--motion", default=None, help="a motion_keyframes.json (default: the shot's newest)")
    p.add_argument("--parts", default=None, help="parts version folder, e.g. parts_v002 (default: newest)")
    p.add_argument("--no-web", action="store_true", help="skip the browser preview")

    def run(args):
        res = make_preview(resolve_project(args.project), args.shot, Path(args.motion) if args.motion else None,
                           args.parts, web=not args.no_web)
        s, g = res["smoothness"], res["joint_gaps"]
        print(f"{res['shot']} {res['character']}: {res['frames']} frames in {res['render_seconds']} s -> {res['folder']}/preview.mp4")
        for name, c in s["channels"].items():
            print(f"  {name:12s} {c['keys']:3d} keys  velocity jump {c['max_velocity_jump']:.4f}  stalled keys {c['stalled_keys']}")
        print(f"smoothness: {'ok' if s['passed'] else 'FAIL'}   joint gaps: worst {g['worst_missing_px']} px over "
              f"{g['frames_checked']} frames ({'ok' if g['passed'] else 'FAIL'})")
        if res.get("web"):
            print(f"browser preview: open {res['folder']}/{res['web']['entry']}")
        if not res["passed"]:
            raise UserError("the preview failed its checks: see report.json")

    p.set_defaults(func=run)
