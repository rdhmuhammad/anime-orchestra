"""Camera track, pinhole projection and the automatic coverage test (task TASK-021, Phase 1b done test).

Spec: wiki patterns/rendering/pinhole-multiplane-projection, patterns/contracts/timeline-json.

The camera path measured at intake (one 2x3 matrix per frame, frame -> frame-0 coordinates) becomes the single shared
camera of `timeline.json`: a few Catmull-Rom keys (`cam_x`, `cam_y`, `cam_z`, `zoom`, `roll_deg`) that reproduce the path
within CAMERA_TOL_PX. Planes are then projected with the pinhole rule

    screen = (plane_xy - cam_xy) * f / (z - cam_z)

written so that the reference plane (the one the pan plate was stitched on) moves exactly with the measured path and
every other plane slides by `cam * z_ref / z` (the same number `depth_planes.parallax_px` budgeted the fills for).

Two checks, both written to a report:
  * coverage (hard fail): for every frame of the track, every pixel of the frame must be covered by some plane's
    `valid_alpha` once the planes are projected. The failing frames are listed; Gate 2 cannot pass while there are any.
  * framing: the re-rendered pan (all planes at the reference depth, so only the camera framing is compared) must match
    the source frames within FRAMING_TOL_PX, measured by phase correlation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from layered_engine import media
from layered_engine.errors import UserError
from layered_engine.intake import camera_check
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate
from layered_engine.layers.pan_plate import EDGE_PX, to_proxy_scale
from layered_engine.project import append_event, load_project, resolve_project

CAMERA_TOL_PX = 0.25        # the keyed track may deviate this far from the measured path (px)
FRAMING_TOL_PX = 3.0        # re-rendered pan vs source frame: "within a few px"
FRAMING_SAMPLES = 12
COVERAGE_MARGIN_PX = EDGE_PX    # the stitched canvas never trusts this rim of a frame, so coverage is judged inside it
SUBDIR = "camera_test_v"
CHANNELS = ("cam_x", "cam_y", "cam_z", "zoom", "roll_deg")
REST = {"cam_x": 0.0, "cam_y": 0.0, "cam_z": 0.0, "zoom": 1.0, "roll_deg": 0.0}


# -- camera track ------------------------------------------------------------------------------------------------

def catmull_rom(key_f: list[float], values: list[float], frames: np.ndarray) -> np.ndarray:
    """Cubic Hermite through the keys with Catmull-Rom tangents (finite differences over the actual key spacing)."""
    f = np.asarray(key_f, float)
    v = np.asarray(values, float)
    frames = np.asarray(frames, float)
    if len(f) == 1:
        return np.full(frames.shape, v[0])
    m = np.empty_like(v)
    m[0] = (v[1] - v[0]) / (f[1] - f[0])
    m[-1] = (v[-1] - v[-2]) / (f[-1] - f[-2])
    if len(f) > 2:
        m[1:-1] = (v[2:] - v[:-2]) / (f[2:] - f[:-2])
    i = np.clip(np.searchsorted(f, frames, side="right") - 1, 0, len(f) - 2)
    dt = f[i + 1] - f[i]
    t = np.clip((frames - f[i]) / dt, 0.0, 1.0)
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * v[i] + (t3 - 2 * t2 + t) * dt * m[i]
            + (-2 * t3 + 3 * t2) * v[i + 1] + (t3 - t2) * dt * m[i + 1])


def evaluate(keys: list[dict], frames) -> dict[str, np.ndarray]:
    """Every channel of the camera at `frames` (0-based frame numbers of the shot)."""
    kf = [k["f"] for k in keys]
    return {c: catmull_rom(kf, [k[c] for k in keys], np.asarray(frames, float)) for c in CHANNELS}


def path_positions(path: list, scale: float = camera_check.ANALYSIS_SCALE) -> np.ndarray:
    """(n, 2) camera position per frame: where the frame's top-left corner sits in frame-0 pixels. Frames that could
    not be measured (None) are interpolated from their neighbours."""
    pos = np.full((len(path), 2), np.nan)
    for k, entry in enumerate(path):
        if entry is not None:
            T = to_proxy_scale(entry, scale)
            pos[k] = T[0, 2], T[1, 2]
    good = ~np.isnan(pos[:, 0])
    if not good.any():
        raise UserError("the shot has no measurable camera frames")
    idx = np.arange(len(path))
    for c in range(2):
        pos[:, c] = np.interp(idx, idx[good], pos[good, c])
    return pos


def fit_keys(pos: np.ndarray, tol: float = CAMERA_TOL_PX) -> list[dict]:
    """Fewest keys (added where the error is worst) so that Catmull-Rom through them follows `pos` within `tol` px."""
    n = len(pos)
    pos = pos - pos[0]                                      # key 0 is the rest pose: the first frame is the reference
    chosen = sorted({0, n - 1})
    frames = np.arange(n)
    while True:
        keys = [_key(f, pos[f]) for f in chosen]
        cur = evaluate(keys, frames)
        err = np.hypot(cur["cam_x"] - pos[:, 0], cur["cam_y"] - pos[:, 1])
        worst = int(np.argmax(err))
        if err[worst] <= tol or worst in chosen or len(chosen) >= n:
            return keys
        chosen = sorted(chosen + [worst])


def _key(f: int, xy) -> dict:
    return {"f": int(f), "cam_x": round(float(xy[0]), 3), "cam_y": round(float(xy[1]), 3), "cam_z": 0.0, "zoom": 1.0,
            "roll_deg": 0.0}


def camera_block(keys: list[dict], envelope: dict) -> dict:
    """The `camera` object of timeline.json (wiki patterns/contracts/timeline-json)."""
    return {"projection": "pinhole", "f": 1.0, "move": envelope["move"], "interpolation": "catmull-rom", "keys": keys,
            "envelope_ref": "scene_spec.json#camera_intent", "envelope": envelope}


# -- projection --------------------------------------------------------------------------------------------------

def plane_matrix(z: float, z_ref: float, cam: dict, offset, center, cam_f: float = 1.0) -> np.ndarray:
    """2x3 matrix: pixel p of a plane image at depth `z` -> screen pixel, for the camera state `cam`.

    `offset` is plane pixel -> frame-0 pixel (frame-0 = the frame the pan plate was stitched around); the focal length
    is `cam_f * zoom * z_ref`, so the reference plane at rest is the identity. Dolly (`cam_z`), zoom and roll act about
    the frame centre `center`.
    """
    zoom = cam_f * cam["zoom"]
    denom = z - cam["cam_z"]
    if denom <= 1e-6:
        raise UserError(f"the camera has passed the plane at z={z}: dolly is out of range")
    s = zoom * z / denom                                       # scale of the plane on screen
    shift = np.array([cam["cam_x"], cam["cam_y"]]) * zoom * z_ref / denom   # parallax slide: cam * z_ref / z at rest
    th = np.deg2rad(cam["roll_deg"])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    off = np.asarray(offset, float)
    ctr = np.asarray(center, float)
    A = s * R
    b = R @ (s * (off - ctr) - shift) + ctr
    return np.hstack([A, b[:, None]])


def cam_at(track: dict[str, np.ndarray], k: int) -> dict:
    return {c: float(track[c][k]) for c in CHANNELS}


def render_frame(planes: list[dict], cam: dict, size: tuple[int, int], z_ref: float, parallax: bool = True, extend_first: bool = True):
    """Composite the planes (far to near, straight alpha in, premultiplied warp) -> (bgr uint8, alpha uint8).

    `extend_first`: the farthest plane repeats its rim past its edge (the stitched canvas is never allowed to show a hole);
    turn it off when the list holds only nearer planes (a foreground set rendered on its own)."""
    w, h = size
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    acc = np.zeros((h, w, 3), np.float32)
    cover = np.zeros((h, w), np.float32)
    for i, p in enumerate(planes):
        z = p["z"] if parallax else z_ref
        M = plane_matrix(z, z_ref, cam, p["offset"], center)
        rgba = p["rgba"].astype(np.float32)
        a = rgba[..., 3:4] / 255.0
        pre = np.concatenate([rgba[..., :3] * a, a], axis=2)
        border = cv2.BORDER_REPLICATE if i == 0 and extend_first else cv2.BORDER_CONSTANT      # the farthest plane extends the stitch rim
        warped = cv2.warpAffine(pre, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)
        wa = warped[..., 3]
        acc = warped[..., :3] + acc * (1 - wa[..., None])
        cover = wa + cover * (1 - wa)
    rgb = np.where(cover[..., None] > 1e-4, acc / np.maximum(cover[..., None], 1e-4), 0)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), np.rint(cover * 255).astype(np.uint8)


# -- loading the planes --------------------------------------------------------------------------------------------

def load_planes(project_dir: Path, shot_id: str, planes_dir: Path | None = None) -> dict:
    """{'planes': [{id, z, offset, rgba, valid}] far to near, 'z_ref', 'frame_size', 'source'}.

    The newest depth-plane set; without one, the pan plate (or clean plate) alone as a single flat plane.
    """
    project_dir = Path(project_dir)
    layers = project_dir / "shots" / shot_id / "layers"
    folder = Path(planes_dir) if planes_dir else clean_plate.latest_version(layers, "planes_v")
    pan = clean_plate.latest_version(layers, "pan_plate_v")
    info = json.loads((pan / "pan_plate.json").read_text(encoding="utf-8")) if pan and (pan / "pan_plate.json").is_file() else None
    if folder is not None and (folder / "depth_planes.json").is_file():
        rec = json.loads((folder / "depth_planes.json").read_text(encoding="utf-8"))
        planes = []
        for e in rec["planes"]:
            rgba = cv2.imread(str(folder / e["file"]), cv2.IMREAD_UNCHANGED)
            valid = cv2.imread(str(folder / e["valid_alpha"]), cv2.IMREAD_GRAYSCALE)
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4 or valid is None:
                raise UserError(f"cannot read plane {e['id']} in {folder}")
            planes.append({"id": e["id"], "z": float(e["depth_z"]), "offset": e["canvas_offset"], "rgba": rgba, "valid": valid})
        planes.sort(key=lambda p: -p["z"])
        return {"planes": planes, "z_ref": float(rec["z_ref"]), "source": folder.relative_to(project_dir).as_posix(),
                "frame_size": info["frame_size"] if info else None}
    src = (pan / "pan_plate.png") if info else clean_plate.latest_plate(project_dir, shot_id)
    if src is None or not src.is_file():
        raise UserError(f"{shot_id} has no planes or plate yet: run `lve depthplanes` (or `lve panplate`) first")
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    offset = [-info["origin"][0], -info["origin"][1]] if info else [0.0, 0.0]
    full = np.full((h, w), 255, np.uint8)
    return {"planes": [{"id": "bg", "z": 1.0, "offset": offset, "rgba": np.dstack([bgr, full]), "valid": full}], "z_ref": 1.0,
            "source": src.relative_to(project_dir).as_posix(), "frame_size": info["frame_size"] if info else None}


# -- tests -----------------------------------------------------------------------------------------------------------

def coverage_test(planes: list[dict], track: dict[str, np.ndarray], size: tuple[int, int], z_ref: float,
                  margin: int = COVERAGE_MARGIN_PX) -> dict:
    """Project every plane's `valid_alpha` for every frame; a frame fails when any pixel inside the margin is covered by no plane.

    The bilinear warp with a zero border means a pixel counts when it lands on valid plane pixels (the same sampling
    the render uses, so a pixel that blends with a valid one is covered; anything farther than that from the plane is not). Nearer planes are valid only where they own content, so what matters is the union: the farthest plane has
    to be extended (canvas) and filled (disocclusion) wherever a nearer plane slides away.
    """
    w, h = size
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    n = len(track["cam_x"])
    inner = np.zeros((h, w), bool)
    inner[margin:h - margin, margin:w - margin] = True
    failing = []
    for k in range(n):
        cam = cam_at(track, k)
        covered = np.zeros((h, w), bool)
        for p in planes:
            M = plane_matrix(p["z"], z_ref, cam, p["offset"], center)
            covered |= cv2.warpAffine(p["valid"], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        missing = int((inner & ~covered).sum())
        if missing:
            ys, xs = np.nonzero(inner & ~covered)
            failing.append({"frame": k, "uncovered_px": missing, "uncovered_pct": round(100 * missing / int(inner.sum()), 3),
                            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    return {"frames": n, "failing_frames": failing, "passed": not failing}


def framing_test(project_dir: Path, shot: dict, planes: list[dict], track: dict[str, np.ndarray], z_ref: float,
                 samples: int = FRAMING_SAMPLES, out_dir: Path | None = None) -> dict:
    """Re-render the pan (flat: every plane at the reference depth) and measure its shift against the source frames."""
    proj = load_project(project_dir)
    n = len(track["cam_x"])
    picks = sorted({int(round(v)) for v in np.linspace(0, n - 1, min(samples, n))})
    wanted = set(picks)
    errors, rows = [], []
    for k, bgr in enumerate(media.iter_frames(project_dir / proj["proxy"]["file"], start=shot["start_f"], stop=shot["end_f"] + 1)):
        if k not in wanted:
            continue
        h, w = bgr.shape[:2]
        out, alpha = render_frame(planes, cam_at(track, k), (w, h), z_ref, parallax=False)
        a = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((w, h), cv2.CV_32F))
        err = float(np.hypot(dx, dy))
        errors.append(err)
        rows.append({"frame": k, "dx": round(float(dx), 2), "dy": round(float(dy), 2), "error_px": round(err, 2)})
        if out_dir is not None and k in (picks[0], picks[len(picks) // 2], picks[-1]):
            cv2.imwrite(str(out_dir / f"rerender_{k:04d}.png"), np.hstack([bgr, out]))     # source | re-render
    return {"samples": rows, "max_error_px": round(max(errors), 2) if errors else 0.0,
            "median_error_px": round(float(np.median(errors)), 2) if errors else 0.0,
            "passed": bool(errors) and max(errors) <= FRAMING_TOL_PX}


# -- per shot ----------------------------------------------------------------------------------------------------------

def make_camera_track(project_dir: Path, shot_id: str) -> dict:
    """Key the measured camera path and (re)write shots/<id>/timeline.json. Returns {'timeline', 'track', 'keys', 'pos'}."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    shot = next((s for s in doc["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"no shot {shot_id} in {project_dir.name}")
    try:
        entry = camera_check.read_paths(project_dir)["shots"].get(shot_id)
    except FileNotFoundError:
        raise UserError("no camera path yet: run the camera check first (`lve intake camera`)") from None
    if entry is None or entry["start_f"] != shot["start_f"]:
        raise UserError(f"camera path of {shot_id} is out of date: run the camera check again")
    proj = load_project(project_dir)
    pos = path_positions(entry["world"])
    keys = fit_keys(pos)
    n = len(pos)
    rel = pos - pos[0]
    envelope = {"move": "truck" if float(np.abs(rel).max()) > 1.0 else "hold",
                "max_offset_px": [round(float(rel[:, 0].min()), 2), round(float(rel[:, 0].max()), 2)],
                "max_offset_y_px": [round(float(rel[:, 1].min()), 2), round(float(rel[:, 1].max()), 2)], "max_scale": 1.0}
    return {"shot": shot, "n": n, "keys": keys, "pos": rel, "fps": proj["fps"], "envelope": envelope,
            "track": evaluate(keys, np.arange(n))}


def write_timeline(project_dir: Path, shot_id: str, made: dict, loaded: dict, size: tuple[int, int]) -> Path:
    """shots/<id>/timeline.json: the master timeline with the background planes and the shared camera."""
    tracks = [{"id": p["id"], "type": "background_plane", "z_index": i, "blend_mode": "normal", "opacity": 1.0,
               "depth_z": p["z"], "shader_uniforms": {}} for i, p in enumerate(loaded["planes"])]
    timeline = {"width": size[0], "height": size[1], "fps": made["fps"], "total_frames": made["n"], "tracks": tracks,
                "audio": [], "render_range": [0, made["n"] - 1], "z_ref": loaded["z_ref"],
                "camera": camera_block(made["keys"], made["envelope"])}
    path = Path(project_dir) / "shots" / shot_id / "timeline.json"
    path.write_text(json.dumps(timeline, indent=2) + "\n", encoding="utf-8")
    return path


def run_camera_test(project_dir: Path, shot_id: str, planes_dir: Path | None = None, samples: int = FRAMING_SAMPLES) -> dict:
    """Phase 1b done test: key the camera, write timeline.json, run the coverage test and the framing check."""
    project_dir = Path(project_dir)
    t0 = time.perf_counter()
    made = make_camera_track(project_dir, shot_id)
    loaded = load_planes(project_dir, shot_id, planes_dir)
    proj = load_project(project_dir)
    first = next(media.iter_frames(project_dir / proj["proxy"]["file"], start=made["shot"]["start_f"], stop=made["shot"]["start_f"] + 1))
    h, w = first.shape[:2]
    size = (w, h)
    timeline = write_timeline(project_dir, shot_id, made, loaded, size)

    layers_dir = project_dir / "shots" / shot_id / "layers"
    out_dir = layers_dir / f"{SUBDIR}{len(list(layers_dir.glob(SUBDIR + '[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir(parents=True)
    cov = coverage_test(loaded["planes"], made["track"], size, loaded["z_ref"])
    frm = framing_test(project_dir, made["shot"], loaded["planes"], made["track"], loaded["z_ref"], samples, out_dir)
    err = np.hypot(made["track"]["cam_x"] - made["pos"][:, 0], made["track"]["cam_y"] - made["pos"][:, 1])
    track_err = round(float(err.max()), 3)
    report = {"shot": shot_id, "planes": [p["id"] for p in loaded["planes"]], "source": loaded["source"], "frame_size": [w, h],
              "keys": len(made["keys"]), "frames": made["n"], "track_error_px": track_err, "envelope": made["envelope"],
              "coverage": cov, "framing": frm, "timeline": timeline.relative_to(project_dir).as_posix(),
              "seconds": round(time.perf_counter() - t0, 2),
              "passed": cov["passed"] and frm["passed"] and track_err <= CAMERA_TOL_PX + 1e-6}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "render_camera_test", shot=shot_id, folder=out_dir.relative_to(project_dir).as_posix(),
                 passed=report["passed"], failing_frames=len(cov["failing_frames"]), max_framing_error_px=frm["max_error_px"])
    return {**report, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("camera-test", help="Phase 1b done test: key the camera track, project the planes, run the coverage test")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_002")
    p.add_argument("--planes", default=None, help="a planes_vNNN folder (default: the shot's newest)")
    p.add_argument("--samples", type=int, default=FRAMING_SAMPLES, help="source frames compared for the framing check")

    def run(args):
        res = run_camera_test(resolve_project(args.project), args.shot, Path(args.planes) if args.planes else None, args.samples)
        c, f = res["coverage"], res["framing"]
        print(f"  camera: {res['keys']} keys for {res['frames']} frames, track error {res['track_error_px']} px, timeline -> {res['timeline']}")
        print(f"  coverage: {len(c['failing_frames'])} failing of {c['frames']} frames")
        for bad in c["failing_frames"][:10]:
            print(f"    frame {bad['frame']}: {bad['uncovered_px']} px uncovered ({bad['uncovered_pct']} %) in {bad['box']}")
        print(f"  framing: max {f['max_error_px']} px, median {f['median_error_px']} px (limit {FRAMING_TOL_PX:g})")
        print(f"{'PASSED' if res['passed'] else 'FAILED'}  ({res['seconds']} s) -> {res['folder']}/")
        if not res["passed"]:
            raise UserError("camera test failed: Gate 2 cannot pass (see the failing frames above)")

    p.set_defaults(func=run)
