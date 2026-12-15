"""3a: pose landmarks -> joint-angle splines, written as motion_keyframes.json (task TASK-024).

Spec: wiki concepts/layer-3a-motion-extraction, decisions/splines-not-smoothstep, patterns/contracts/motion-json.

The pose model is a pluggable backend (`detect(frame_bgr, timestamp_ms) -> (33, 3) array of x, y, visibility, or None`).
The real one is MediaPipe Pose Landmarker in VIDEO mode; tests drive the same code with a synthetic backend. Everything
after detection is deterministic numpy:

  landmarks -> pixel joints -> local joint angles per frame (rig.py) -> gaps filled, unwrapped, lightly smoothed
  -> greedy spline fit (a few keys per second instead of 24) -> motion_keyframes.json (Catmull-Rom, one tangent per key)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from layered_engine import contracts, media, rig
from layered_engine.errors import UserError
from layered_engine.motion import spline
from layered_engine.project import append_event, load_project, resolve_project

TOLERANCE_DEG = 1.0        # the spline may differ from the smoothed measurement by this much at any frame
TOLERANCE_ROOT = 0.002     # ... and by this fraction of the frame for the root position
SMOOTH_SIGMA = 1.0         # frames; removes landmark jitter without blunting a 3-frame gesture
MIN_PART_FRAMES = 0.5      # a part is tracked when it is visible in at least this share of the frames
ENV_POSE_PYTHON = "LVE_POSE_PYTHON"
POSE_MODEL_FILE = "pose_landmarker_lite.task"
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/"
                  "pose_landmarker_lite.task")


# -- backends -----------------------------------------------------------------------------------------------------

class MediaPipeBackend:
    """MediaPipe Pose Landmarker (Apache-2.0), VIDEO mode, one person, CPU."""

    name = "mediapipe-pose-landmarker-lite"

    def __init__(self, model_path: Path):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise UserError(f"MediaPipe is not importable in this Python (set {ENV_POSE_PYTHON} to a separate environment that has it)") from exc
        model_path = Path(model_path)
        if not model_path.is_file():
            raise UserError(f"the pose model {model_path} is missing: download {POSE_MODEL_URL} to that path "
                            f"(about 6 MB, Apache-2.0)")
        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO, num_poses=1)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        import cv2

        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(image, int(timestamp_ms))
        if not result.pose_landmarks:
            return None
        return np.array([[p.x, p.y, p.visibility] for p in result.pose_landmarks[0]], dtype=np.float64)

    def close(self) -> None:
        self._landmarker.close()


class WorkerBackend:
    """MediaPipe in a separate Python (see mediapipe_worker.py): the whole clip in one process, or a single image."""

    name = "mediapipe-pose-landmarker-lite"

    def __init__(self, python: str, model_path: Path, worker: Path | None = None):
        self.python = str(python)
        self.model = Path(model_path)
        self.worker = Path(worker) if worker else Path(__file__).with_name("mediapipe_worker.py")
        if not self.model.is_file():
            raise UserError(f"the pose model {self.model} is missing: download {POSE_MODEL_URL} to that path "
                            f"(about 6 MB, Apache-2.0)")

    def _run(self, *extra: str) -> np.ndarray:
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "landmarks.npy"
            args = [self.python, str(self.worker), "--model", str(self.model), "--out", str(out), *extra]
            try:
                done = subprocess.run(args, capture_output=True, text=True, timeout=3600)
            except FileNotFoundError as exc:
                raise UserError(f"cannot run {self.python!r} ({ENV_POSE_PYTHON}): {exc}") from exc
            if done.returncode != 0 or not out.is_file():
                raise UserError(f"the pose worker failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}")
            return np.load(out).astype(np.float64)

    def detect_video(self, video: Path, start: int, stop: int, fps: float) -> np.ndarray:
        return self._run("--video", str(video), "--start", str(start), "--stop", str(stop), "--fps", str(fps))

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        import cv2
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "frame.png"
            cv2.imwrite(str(png), frame_bgr)
            rows = self._run("--image", str(png))
        return None if not len(rows) or np.isnan(rows[0]).all() else rows[0]


def default_backend():
    """MediaPipe in this Python when importable, else the separate Python named by LVE_POSE_PYTHON."""
    import importlib.util
    import os

    from layered_engine.layers.cutout import models_dir

    if importlib.util.find_spec("mediapipe") is not None:
        return MediaPipeBackend(models_dir() / POSE_MODEL_FILE)
    if os.environ.get(ENV_POSE_PYTHON):
        return WorkerBackend(os.environ[ENV_POSE_PYTHON], models_dir() / POSE_MODEL_FILE)
    raise UserError(f"MediaPipe is not available. It needs opencv-contrib-python, which clashes with the engine's "
                    f"opencv-python-headless, so give it its own environment: `uv venv .venv-pose` then "
                    f"`uv pip install --python .venv-pose mediapipe`, and set {ENV_POSE_PYTHON} to that environment's python")


def extract_landmarks(frames, backend, fps: float) -> np.ndarray:
    """(N, 33, 3) array of x, y (0..1 of the frame) and visibility; NaN rows where nothing was detected."""
    rows = []
    for i, frame in enumerate(frames):
        found = backend.detect(frame, round(i * 1000.0 / fps))
        rows.append(np.full((33, 3), np.nan) if found is None else np.asarray(found, dtype=np.float64))
    return np.stack(rows) if rows else np.zeros((0, 33, 3))


# -- landmarks -> channels ----------------------------------------------------------------------------------------

def _fill(values: np.ndarray) -> np.ndarray:
    """Linear interpolation across NaN gaps; the ends hold the nearest valid value."""
    ok = np.isfinite(values)
    if ok.all():
        return values.copy()
    idx = np.arange(len(values))
    return np.interp(idx, idx[ok], values[ok])


def joint_tracks(landmarks: np.ndarray, size: tuple[int, int]) -> tuple[dict, dict, dict]:
    """Per-frame local angles {part: array}, confidence {part: array} and root position (fraction of the frame)."""
    n = len(landmarks)
    w, h = size
    per_frame = []
    for t in range(n):
        pts = landmarks[t, :, :2] * np.array([w, h])
        joints, conf = rig.joints_from(pts, np.nan_to_num(landmarks[t, :, 2], nan=0.0))
        per_frame.append((joints, conf))
    seen = {p: sum(1 for j, _ in per_frame if all(x in j for x in rig.part_joints(p))) for p in rig.PARTS}
    present = [p for p in rig.PARTS if seen[p] >= MIN_PART_FRAMES * max(n, 1) and seen[p] > 0]
    if "torso" not in present:
        return {}, {}, {}
    angles = {p: np.full(n, np.nan) for p in present}
    confs = {p: np.zeros(n) for p in present}
    root = {"root_x": np.full(n, np.nan), "root_y": np.full(n, np.nan)}
    for t, (joints, conf) in enumerate(per_frame):
        if "pelvis" in joints:
            root["root_x"][t], root["root_y"][t] = joints["pelvis"][0] / w, joints["pelvis"][1] / h
        for p in present:
            chain = [p]
            parent = rig.effective_parent(p, present)
            if parent:
                chain.append(parent)
            if not all(j in joints for q in chain for j in rig.part_joints(q)):
                continue
            angles[p][t] = rig.local_angles(joints, chain)[p]
            confs[p][t] = min(conf[j] for q in chain for j in rig.part_joints(q))
    return angles, confs, root


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that extends the ends along their own trend (odd reflection), so a clip that starts or ends in
    mid-swing is not pulled towards a flat start."""
    pad = min(len(values) - 1, int(4 * sigma) + 1)
    wide = np.pad(values, pad, mode="reflect", reflect_type="odd")
    return gaussian_filter1d(wide, sigma, mode="nearest")[pad:len(wide) - pad]


def _wrapped_diff_unwrap(deg: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(deg)))


def to_channels(landmarks: np.ndarray, size: tuple[int, int], tolerance: float = TOLERANCE_DEG,
                smooth: float = SMOOTH_SIGMA) -> tuple[dict, list[str]]:
    """The channels object of one character, plus warnings."""
    angles, confs, root = joint_tracks(landmarks, size)
    if not angles:
        return {}, ["no torso was tracked (shoulders and hips are not visible): nothing to key"]
    warnings: list[str] = []
    channels: dict = {}
    for name, raw, conf, tol, unit in [(p, angles[p], confs[p], tolerance, "deg") for p in angles] + [
            (k, v, np.where(np.isfinite(v), 1.0, 0.0), TOLERANCE_ROOT, "frame_fraction") for k, v in root.items()]:
        if not np.isfinite(raw).any():
            warnings.append(f"{name}: never visible, left out")
            continue
        missing = int((~np.isfinite(raw)).sum())
        if missing:
            warnings.append(f"{name}: {missing} of {len(raw)} frame(s) had no reading and were interpolated")
        filled = _fill(raw)
        if unit == "deg":
            filled = _wrapped_diff_unwrap(filled)
        if smooth > 0 and len(filled) > 2:
            filled = _smooth(filled, smooth)
        frames = spline.fit(filled, tol)
        conf_s = gaussian_filter1d(conf, 1.0, mode="nearest") if len(conf) > 2 else conf
        channels[name] = {"interpolation": "catmull-rom", "unit": unit, "hold_frames": [],
                          "keys": [{"f": int(f), "v": round(float(filled[f]), 4), "c": round(float(np.clip(conf_s[f], 0, 1)), 3)}
                                   for f in frames]}
    return channels, warnings


def build_document(landmarks: np.ndarray, size: tuple[int, int], fps: float, char_id: str = "char_01",
                   source: dict | None = None, tolerance: float = TOLERANCE_DEG) -> dict:
    channels, warnings = to_channels(landmarks, size, tolerance)
    if not channels:
        raise UserError(warnings[0])
    doc = {"version": 1, "fps": fps, "duration_frames": int(len(landmarks)), "source": source or {},
           "warnings": warnings, "characters": {char_id: {"channels": channels}}}
    contracts.check(contracts.validate_motion_keyframes(doc))
    return doc


def sample(doc: dict, char_id: str, frames) -> dict[str, np.ndarray]:
    """Every channel's value at `frames`."""
    out = {}
    for name, ch in doc["characters"][char_id]["channels"].items():
        out[name] = spline.evaluate(ch["keys"], frames, ch["interpolation"], ch.get("hold_frames", ()))
    return out


# -- project level ------------------------------------------------------------------------------------------------

def extract_shot(project_dir: Path, shot_id: str, char_id: str = "char_01", backend=None,
                 tolerance: float = TOLERANCE_DEG) -> dict:
    """Run pose on the shot's frames of the analysis proxy and write shots/<id>/motion/vNNN/motion_keyframes.json."""
    from layered_engine.intake.shots import read_shots

    project_dir = Path(project_dir)
    shot = next((s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"unknown shot {shot_id}")
    if not contracts.selected(shot):
        raise UserError(f"{shot_id} is a rejected shot: it has no motion to extract (override it at Gate 0 first)")
    proj = load_project(project_dir)
    proxy = project_dir / proj["proxy"]["file"]
    fps = float(proj["proxy"]["fps"])
    size = (int(proj["proxy"]["width"]), int(proj["proxy"]["height"]))
    own = backend is None
    backend = backend or default_backend()
    t0 = time.perf_counter()
    try:
        if hasattr(backend, "detect_video"):
            landmarks = backend.detect_video(proxy, shot["start_f"], shot["end_f"] + 1, fps)
        else:
            landmarks = extract_landmarks(media.iter_frames(proxy, start=shot["start_f"], stop=shot["end_f"] + 1), backend, fps)
    finally:
        if own and hasattr(backend, "close"):
            backend.close()
    seconds = round(time.perf_counter() - t0, 2)
    detected = int(np.isfinite(landmarks[:, 0, 0]).sum())
    doc = build_document(landmarks, size, fps, char_id, {"shot": shot_id, "first_frame": shot["start_f"], "proxy": proj["proxy"]["file"],
                                                        "backend": getattr(backend, "name", "custom"),
                                                        "detected_frames": detected, "seconds": seconds}, tolerance)
    folder = project_dir / "shots" / shot_id / "motion"
    out = folder / f"v{len(list(folder.glob('v[0-9][0-9][0-9]'))) + 1:03d}" if folder.is_dir() else folder / "v001"
    out.mkdir(parents=True)
    (out / "motion_keyframes.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    np.save(out / "landmarks.npy", landmarks.astype(np.float32))
    rel = (out / "motion_keyframes.json").relative_to(project_dir).as_posix()
    append_event(project_dir, "motion_pose", shot=shot_id, file=rel, frames=len(landmarks), detected=detected,
                 keys=sum(len(c["keys"]) for c in doc["characters"][char_id]["channels"].values()), seconds=seconds)
    return {"shot": shot_id, "file": rel, "frames": len(landmarks), "detected": detected, "seconds": seconds, "doc": doc}


def check_file(path: Path) -> list[str]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {path}: {exc}"]
    problems = contracts.validate_motion_keyframes(doc)
    if problems:
        return problems
    for cid, char in doc["characters"].items():
        for name, ch in char["channels"].items():
            jump = spline.max_velocity_jump(ch["keys"], ch["interpolation"])
            if jump > 1e-2:
                problems.append(f"{cid}.{name}: velocity jumps by {jump:.3f} at a key (curve is not continuous)")
    return problems


def add_cli(sub) -> None:
    p = sub.add_parser("pose", help="3a: pose -> joint-angle spline keyframes (MediaPipe) for a shot")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--char", default="char_01", help="character id the motion belongs to")
    p.add_argument("--tolerance", type=float, default=TOLERANCE_DEG, help="spline fit tolerance in degrees")

    def run(args):
        res = extract_shot(resolve_project(args.project), args.shot, args.char, tolerance=args.tolerance)
        chans = res["doc"]["characters"][args.char]["channels"]
        print(f"{res['shot']}: pose found in {res['detected']} of {res['frames']} frames ({res['seconds']} s) -> {res['file']}")
        for name, ch in chans.items():
            print(f"  {name:12s} {len(ch['keys']):3d} keys")
        for w in res["doc"]["warnings"]:
            print(f"  warning: {w}")

    p.set_defaults(func=run)

    c = sub.add_parser("motion-check", help="validate a motion_keyframes.json (contract + velocity continuity)")
    c.add_argument("file")

    def run_check(args):
        problems = check_file(Path(args.file))
        if problems:
            raise UserError("motion check failed:\n  " + "\n  ".join(problems))
        print("motion_keyframes.json is valid, velocity is continuous at every key")

    c.set_defaults(func=run_check)
