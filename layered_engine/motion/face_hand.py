"""3d: hands, blinks and lip sync as sprite-swap tracks, written as face_hand_tracks.json (task TASK-027, Phase 2c).

Spec: wiki concepts/hands-faces-lip-sync, patterns/motion/sprite-swap-hysteresis, patterns/motion/rhubarb-mouth-mapping,
patterns/contracts/motion-json.

Hands, eyes and mouths are never deformed: a per-frame measurement is turned into the name of a pre-drawn sprite, and the
name only changes when it is worth it, like a cel animator's exposure sheet. Everything here is deterministic numpy; the
measurements come from outside:

  hands   MediaPipe Hand Landmarker (21 points)          -> 8-d feature (5 finger curls + palm normal) -> nearest sprite
  eyes    MediaPipe Face Landmarker blendshapes, or a seeded procedural blink (2-6 s apart, 5 frames long)
  mouth   Rhubarb Lip Sync cues (A-H, X) -> anime mouths held >= 2 frames and on 2s; without audio: jawOpen / mouthFunnel
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.motion import spline
from layered_engine.project import append_event, load_project, resolve_project

SWITCH_RATIO = 0.8           # a new sprite must be at least 20 % closer than the one on screen ...
HAND_MIN_HOLD = 3            # ... and the one on screen must have been shown this many frames
EYE_MIN_HOLD = 2
MOUTH_MIN_HOLD = 2
MOUTH_STEP = 2               # mouths change only on even frames ("on 2s")
BLINK_GAP_S = (2.0, 6.0)
BLINK_PATTERN = ("half", "closed", "closed", "closed", "half")
EYE_REFS = {"open": [0.0], "half": [0.5], "closed": [1.0]}
JAW_REFS = {"closed": [0.0, 0.0], "small": [0.15, 0.0], "mid": [0.4, 0.0], "wide": [0.8, 0.0], "o_small": [0.3, 0.8]}
RHUBARB_TO_ANIME = {"A": "closed", "B": "small", "C": "mid", "D": "wide", "E": "mid_round", "F": "o_small", "G": "small",
                    "H": "mid", "X": "closed"}
MOUTHS = ("closed", "small", "mid", "wide", "mid_round", "o_small")
ENV_RHUBARB = "LVE_RHUBARB"
WRIST_TOLERANCE_DEG = 1.0
FINGERS = {"thumb": (1, 2, 3), "index": (5, 6, 7), "middle": (9, 10, 11), "ring": (13, 14, 15), "pinky": (17, 18, 19)}


# -- the sprite-swap classifier -----------------------------------------------------------------------------------------

def classify(features, library: dict, ratio: float = SWITCH_RATIO, min_hold: int = HAND_MIN_HOLD) -> list[str]:
    """Sprite name per frame: the nearest reference vector, but a switch needs the newcomer to be `ratio` times as far
    as the current sprite and the current sprite to have been shown for `min_hold` frames. A frame with no reading
    (NaN) keeps whatever is on screen; leading frames with no reading take the first sprite that is read."""
    names = list(library)
    if not names:
        raise UserError("the sprite library is empty")
    refs = np.array([library[n] for n in names], dtype=np.float64)
    feats = np.asarray(features, dtype=np.float64).reshape(len(features), -1)
    if feats.size and feats.shape[1] != refs.shape[1]:
        raise UserError(f"features have {feats.shape[1]} values but the sprite library has {refs.shape[1]}")
    chosen: list[int | None] = []
    cur, held = None, 0
    for x in feats:
        if np.isfinite(x).all():
            dist = np.linalg.norm(refs - x, axis=1)
            best = int(np.argmin(dist))
            if cur is None:
                cur, held = best, 1
            elif best != cur and dist[best] <= ratio * dist[cur] and held >= min_hold:
                cur, held = best, 1
            else:
                held += 1
        elif cur is not None:
            held += 1
        chosen.append(cur)
    first = next((c for c in chosen if c is not None), 0)
    return [names[first if c is None else c] for c in chosen]


def nearest(features, library: dict) -> list[str]:
    """The plain nearest-sprite choice per frame, with no hysteresis (what flickers; used to measure the improvement)."""
    return classify(features, library, ratio=1.0, min_hold=0)


def runs(labels) -> list[tuple[int, int, str]]:
    """[(first frame, length, label)] for consecutive equal labels."""
    out: list[tuple[int, int, str]] = []
    for f, v in enumerate(labels):
        if out and out[-1][2] == v:
            out[-1] = (out[-1][0], out[-1][1] + 1, v)
        else:
            out.append((f, 1, v))
    return out


def step_keys(labels) -> list[dict]:
    return [{"f": int(f), "v": v} for f, _, v in runs(labels)]


def flicker(labels, min_hold: int) -> dict:
    """Short runs (a sprite shown for fewer than `min_hold` frames, the clip's last run excepted) and A-B-A flips."""
    rs = runs(labels)
    short = sum(1 for (_, n, _) in rs[:-1] if n < min_hold)
    flips = sum(1 for a, b, c in zip(rs, rs[1:], rs[2:]) if a[2] == c[2] and b[1] < min_hold)
    return {"switches": max(len(rs) - 1, 0), "short_runs": short, "flips": flips}


def hold_and_quantize(labels, min_hold: int, step: int = 1) -> list[str]:
    """Sample every `step` frames (so changes land on multiples of it), then absorb any run shorter than `min_hold` into
    the run before it (the first run into the one after)."""
    labels = list(labels)
    if step > 1:
        labels = [labels[(f // step) * step] for f in range(len(labels))]
    changed = True
    while changed:
        changed = False
        rs = runs(labels)
        for i, (f, n, _) in enumerate(rs[:-1] if len(rs) > 1 else []):
            if n < min_hold:
                labels[f:f + n] = [rs[i - 1][2] if i else rs[i + 1][2]] * n
                changed = True
                break
    return labels


# -- hands ------------------------------------------------------------------------------------------------------------

def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    d = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.arccos(np.clip(np.dot(u, v) / d, -1.0, 1.0))) if d > 1e-12 else np.pi


def hand_features(lm: np.ndarray) -> np.ndarray:
    """8 numbers from 21 hand landmarks: curl of each finger (0 straight .. 1 folded) and the unit palm normal."""
    lm = np.asarray(lm, dtype=np.float64)
    if lm.shape != (21, 3) or not np.isfinite(lm).all():
        return np.full(8, np.nan)
    curls = [1.0 - _angle(lm[a], lm[b], lm[c]) / np.pi for a, b, c in FINGERS.values()]
    n = np.cross(lm[5] - lm[0], lm[17] - lm[0])
    norm = np.linalg.norm(n)
    return np.array([*curls, *(n / norm if norm > 1e-12 else np.zeros(3))])


def hand_feature_track(landmarks: np.ndarray) -> np.ndarray:
    return np.array([hand_features(lm) for lm in landmarks]).reshape(len(landmarks), 8)


def wrist_rotation(landmarks: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Degrees the hand has turned in the picture plane since its first reading (wrist -> middle knuckle direction)."""
    w, h = size
    d = (landmarks[:, 9, :2] - landmarks[:, 0, :2]) * np.array([w, h])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    ok = np.isfinite(ang)
    if not ok.any():
        return np.full(len(ang), np.nan)
    return np.where(ok, (ang - ang[ok][0] + 180.0) % 360.0 - 180.0, np.nan)


def wrist_channel(landmarks: np.ndarray, size: tuple[int, int]) -> dict | None:
    from layered_engine.motion import pose

    raw = wrist_rotation(landmarks, size)
    if not np.isfinite(raw).any():
        return None
    filled = pose._wrapped_diff_unwrap(pose._fill(raw))
    if len(filled) > 2:
        filled = pose._smooth(filled, pose.SMOOTH_SIGMA)
    frames = spline.fit(filled, WRIST_TOLERANCE_DEG)
    return {"interpolation": "catmull-rom", "unit": "deg", "keys": [{"f": int(f), "v": round(float(filled[f]), 3)} for f in frames]}


# -- eyes ---------------------------------------------------------------------------------------------------------------

def blink_labels_from_blendshapes(scores, min_hold: int = EYE_MIN_HOLD) -> list[str]:
    """open / half / closed per frame from an eyeBlink blendshape score (0 open .. 1 shut), with hysteresis."""
    return classify(np.asarray(scores, dtype=np.float64).reshape(-1, 1), EYE_REFS, SWITCH_RATIO, min_hold)


def procedural_blinks(frames: int, fps: float, seed: int) -> tuple[list[str], list[int]]:
    """Seeded blink track for footage with no face to read: a 5-frame blink every 2-6 s. Returns (labels, blink start frames)."""
    rng = np.random.default_rng(seed)
    labels = ["open"] * frames
    starts: list[int] = []
    f = 0
    while True:
        f += max(int(round(rng.uniform(*BLINK_GAP_S) * fps)), 1)
        if f + len(BLINK_PATTERN) > frames:
            break
        labels[f:f + len(BLINK_PATTERN)] = BLINK_PATTERN
        starts.append(f)
        f += len(BLINK_PATTERN)
    return labels, starts


# -- mouth --------------------------------------------------------------------------------------------------------------

def read_rhubarb(doc: dict) -> list[dict]:
    cues = doc.get("mouthCues") if isinstance(doc, dict) else None
    if not isinstance(cues, list) or not cues:
        raise UserError("the Rhubarb file has no mouthCues")
    out = []
    for c in cues:
        if c.get("value") not in RHUBARB_TO_ANIME or not isinstance(c.get("start"), (int, float)) or not isinstance(c.get("end"), (int, float)):
            raise UserError(f"bad Rhubarb cue {c!r} (a mouth shape A-H or X with start and end in seconds)")
        out.append({"start": float(c["start"]), "end": float(c["end"]), "value": c["value"]})
    return sorted(out, key=lambda c: c["start"])


def mouth_from_rhubarb(cues: list[dict], frames: int, fps: float, offset_frames: int = 0, min_hold: int = MOUTH_MIN_HOLD,
                       step: int = MOUTH_STEP) -> list[str]:
    """Anime mouth per frame: the cue under frame f's time (shifted by `offset_frames`), on `step`s, held >= `min_hold`."""
    starts = np.array([c["start"] for c in cues])
    shapes = [RHUBARB_TO_ANIME[c["value"]] for c in cues]
    ends = [c["end"] for c in cues]
    raw = []
    for f in range(frames):
        t = (f - offset_frames) / fps + 1e-9
        i = int(np.searchsorted(starts, t, side="right")) - 1
        raw.append(shapes[i] if i >= 0 and t < ends[i] else "closed")
    return hold_and_quantize(raw, min_hold, step)


def mouth_from_blendshapes(jaw, funnel, pucker, offset_frames: int = 0, min_hold: int = MOUTH_MIN_HOLD, step: int = MOUTH_STEP) -> list[str]:
    """Without audio: jawOpen and the rounding of the lips (the larger of mouthFunnel and mouthPucker), quantized to the same mouths."""
    jaw, funnel, pucker = (np.asarray(a, dtype=np.float64) for a in (jaw, funnel, pucker))
    feats = np.stack([jaw, np.maximum(funnel, pucker)], axis=1)
    if offset_frames:                                   # frame f shows what the face did at f - offset (the rest before/after it)
        shifted = np.zeros_like(feats)
        n = len(feats)
        src = np.arange(n) - offset_frames
        ok = (src >= 0) & (src < n)
        shifted[ok] = feats[src[ok]]
        feats = shifted
    return hold_and_quantize(classify(feats, JAW_REFS, SWITCH_RATIO, 1), min_hold, step)


def rhubarb_command(command=None) -> list[str]:
    if command:
        return list(command) if isinstance(command, (list, tuple)) else [str(command)]
    env = os.environ.get(ENV_RHUBARB)
    if env:
        return shlex.split(env, posix=os.name != "nt")
    found = shutil.which("rhubarb")
    if found:
        return [found]
    raise UserError(f"Rhubarb Lip Sync is not installed: download it (MIT, github.com/DanielSWolf/rhubarb-lip-sync), put it on PATH or "
                    f"set {ENV_RHUBARB}; or pass its output with --rhubarb-json")


def run_rhubarb(audio: Path, dialog: Path | None = None, command=None, timeout: int = 900) -> dict:
    """`rhubarb -f json` on a WAV/OGG (English pocketSphinx recognizer; the dialog text, when given, makes it more accurate)."""
    audio = Path(audio)
    if not audio.is_file():
        raise UserError(f"no audio file at {audio}")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cues.json"
        args = [*rhubarb_command(command), "-f", "json", "--machineReadable", "-o", str(out)]
        if dialog:
            args += ["-d", str(dialog)]
        args.append(str(audio))
        try:
            done = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as exc:
            raise UserError(f"cannot run Rhubarb: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise UserError(f"Rhubarb did not finish in {timeout} s") from exc
        if done.returncode != 0 or not out.is_file():
            raise UserError(f"Rhubarb failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}")
        return json.loads(out.read_text(encoding="utf-8"))


# -- the document -------------------------------------------------------------------------------------------------------

def _step_channel(labels, min_hold: int, source: str | None = None, **extra) -> dict:
    out = {"interpolation": "step", "min_hold": min_hold}
    if source:
        out["source"] = source
    return {**out, **extra, "keys": step_keys(labels)}


def build_document(frames: int, fps: float, size: tuple[int, int], char_id: str = "char_01", *, hands: dict | None = None,
                   library: dict | None = None, wrist: bool = True, blink: dict | None = None, blink_seed: int = 1729,
                   rhubarb: dict | None = None, jaw: dict | None = None, lipsync_offset: int = 0,
                   lipsync_raw: str | None = None, source: dict | None = None) -> dict:
    """face_hand_tracks.json for one character.

    hands   {"hand_r": (T, 21, 3) landmarks, "hand_l": ...} classified against `library` {"hand_r": {sprite: 8-d vector}}
    blink   {"left": scores, "right": scores} blendshape eyeBlink scores; without it a seeded procedural blink is used
    rhubarb the parsed Rhubarb JSON (audio wins); jaw {"jawOpen", "mouthFunnel", "mouthPucker"} score arrays otherwise
    """
    if frames < 1 or fps <= 0:
        raise UserError("frames and fps must be above 0")
    track: dict = {}
    notes: list[str] = []
    for side, lms in (hands or {}).items():
        lms = np.asarray(lms, dtype=np.float64)
        if len(lms) != frames:
            raise UserError(f"{side} has {len(lms)} frames of landmarks but the clip has {frames}")
        refs = (library or {}).get(side)
        if not refs:
            notes.append(f"{side}: no sprite library, only the wrist rotation is keyed")
        entry: dict = {}
        if refs:
            entry["pose_id"] = _step_channel(classify(hand_feature_track(lms), refs, SWITCH_RATIO, HAND_MIN_HOLD), HAND_MIN_HOLD,
                                             "mediapipe-hand", library=sorted(refs))
        wr = wrist_channel(lms, size) if wrist else None
        if wr:
            entry["wrist_rot"] = wr
        if not np.isfinite(lms).any():
            notes.append(f"{side}: never detected")
        if entry:
            track[side] = entry
    if blink is not None:
        for eye, key in (("eye_l", "left"), ("eye_r", "right")):
            scores = np.asarray(blink[key], dtype=np.float64)
            if len(scores) != frames:
                raise UserError(f"the blink scores have {len(scores)} frames but the clip has {frames}")
            track[eye] = _step_channel(blink_labels_from_blendshapes(scores), EYE_MIN_HOLD, "blendshape")
    else:
        labels, starts = procedural_blinks(frames, fps, blink_seed)
        for eye in ("eye_l", "eye_r"):
            track[eye] = _step_channel(labels, 1, "procedural", seed=blink_seed)
        track["blink_starts"] = starts
    track["blink_seed"] = blink_seed
    if rhubarb is not None:
        track["mouth"] = _step_channel(mouth_from_rhubarb(read_rhubarb(rhubarb), frames, fps, lipsync_offset), MOUTH_MIN_HOLD,
                                       "rhubarb", offset_frames=lipsync_offset, step=MOUTH_STEP)
        if jaw is not None:
            notes.append("mouth: audio and jaw tracking both given, audio wins")
    elif jaw is not None:
        for k in ("jawOpen", "mouthFunnel", "mouthPucker"):
            if len(jaw[k]) != frames:
                raise UserError(f"{k} has {len(jaw[k])} frames but the clip has {frames}")
        track["mouth"] = _step_channel(mouth_from_blendshapes(jaw["jawOpen"], jaw["mouthFunnel"], jaw["mouthPucker"], lipsync_offset),
                                       MOUTH_MIN_HOLD, "jawOpen", offset_frames=lipsync_offset, step=MOUTH_STEP)
    else:
        notes.append("mouth: no audio and no face tracking, the mouth stays closed")
    doc = {"version": 1, "fps": fps, "duration_frames": int(frames), "source": source or {}, "notes": notes,
           "characters": {char_id: track}}
    if lipsync_raw:
        doc["lipsync_raw"] = lipsync_raw
    contracts.check(contracts.validate_face_hand_tracks(doc))
    return doc


def expand(channel: dict, frames: int) -> list:
    """The value of a step channel at every frame."""
    keys = channel["keys"]
    out, i = [], 0
    for f in range(frames):
        while i + 1 < len(keys) and keys[i + 1]["f"] <= f:
            i += 1
        out.append(keys[i]["v"])
    return out


def report_for(doc: dict, char_id: str) -> dict:
    """What Gate 3 shows: switches and flicker per sprite channel, mouth rhythm, blink count."""
    frames = doc["duration_frames"]
    track = doc["characters"][char_id]
    rep = {}
    for name, ch in track.items():
        if isinstance(ch, dict) and ch.get("interpolation") == "step":
            labels = expand(ch, frames)
            rep[name] = {"keys": len(ch["keys"]), **flicker(labels, ch["min_hold"]), "min_hold": ch["min_hold"]}
            if name == "mouth":
                rep[name]["all_on_twos"] = all(k["f"] % MOUTH_STEP == 0 for k in ch["keys"])
                rep[name]["shortest_hold"] = min((n for _, n, _ in runs(labels)[:-1]), default=frames)
    eyes = track.get("eye_l")
    if eyes:
        labels = expand(eyes, frames)
        rep["blinks"] = sum(1 for a, b in zip(["open"] + labels, labels) if a == "open" and b != "open")
    return rep


# -- project level ------------------------------------------------------------------------------------------------------

FACE_KEYS = ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthFunnel", "mouthPucker")


def load_capture(path: Path) -> dict:
    """The .npz the MediaPipe worker writes: hand_r, hand_l (T, 21, 3) and the blendshape scores (T,)."""
    try:
        data = np.load(Path(path))
    except (OSError, ValueError) as exc:
        raise UserError(f"cannot read the capture {path}: {exc}") from exc
    return {k: data[k] for k in data.files}


def run_capture_worker(video: Path, start: int, stop: int, fps: float) -> dict:
    """MediaPipe Hand + Face Landmarker over the shot's frames, in the separate Python named by LVE_POSE_PYTHON."""
    from layered_engine.layers.cutout import models_dir
    from layered_engine.motion.pose import ENV_POSE_PYTHON

    python = os.environ.get(ENV_POSE_PYTHON)
    if not python:
        raise UserError(f"MediaPipe is not available: set {ENV_POSE_PYTHON} to a Python that has it (see `lve pose`), "
                        f"or pass a capture with --capture FILE.npz")
    models = models_dir()
    hand, face = models / "hand_landmarker.task", models / "face_landmarker.task"
    for m, url in ((hand, "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
                   (face, "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task")):
        if not m.is_file():
            raise UserError(f"the model {m} is missing: download {url} to that path (Apache-2.0)")
    worker = Path(__file__).with_name("mediapipe_face_hand_worker.py")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "capture.npz"
        args = [python, str(worker), "--hand-model", str(hand), "--face-model", str(face), "--video", str(video),
                "--start", str(start), "--stop", str(stop), "--fps", str(fps), "--out", str(out)]
        done = subprocess.run(args, capture_output=True, text=True, timeout=3600)
        if done.returncode != 0 or not out.is_file():
            raise UserError(f"the hand/face worker failed (exit {done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}")
        return load_capture(out)


def build_shot(project_dir: Path, shot_id: str, char_id: str = "char_01", *, capture: dict | None = None,
               library: dict | None = None, rhubarb: dict | None = None, audio: Path | None = None, dialog: Path | None = None,
               rhubarb_command_=None, blink_seed: int = 1729, lipsync_offset: int = 0, procedural_blink: bool = False) -> dict:
    """Write shots/<id>/motion/facehand_vNNN/face_hand_tracks.json (+ lipsync raw file and report.json)."""
    from layered_engine.intake.shots import read_shots
    from layered_engine.layers.clean_plate import latest_version

    project_dir = Path(project_dir)
    shot = next((s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"unknown shot {shot_id}")
    if not contracts.selected(shot):
        raise UserError(f"{shot_id} is a rejected shot: it has no faces or hands to track")
    proj = load_project(project_dir)
    fps = float(proj["proxy"]["fps"])
    size = (int(proj["proxy"]["width"]), int(proj["proxy"]["height"]))
    frames = shot["end_f"] - shot["start_f"] + 1
    t0 = time.perf_counter()
    if rhubarb is None and audio is not None:
        rhubarb = run_rhubarb(audio, dialog, rhubarb_command_)
    if capture is None and (library or not procedural_blink and rhubarb is None):
        capture = run_capture_worker(project_dir / proj["proxy"]["file"], shot["start_f"], shot["end_f"] + 1, fps)
    capture = capture or {}
    hands = {s: capture[s] for s in ("hand_r", "hand_l") if s in capture}
    blink = None if procedural_blink or "eyeBlinkLeft" not in capture or not np.isfinite(capture["eyeBlinkLeft"]).any() else {
        "left": np.nan_to_num(capture["eyeBlinkLeft"]), "right": np.nan_to_num(capture["eyeBlinkRight"])}
    jaw = {k: np.nan_to_num(capture[k]) for k in FACE_KEYS[2:]} if all(k in capture for k in FACE_KEYS[2:]) else None
    root = project_dir / "shots" / shot_id / "motion"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"facehand_v{len(list(root.glob('facehand_v[0-9][0-9][0-9]'))) + 1:03d}"
    out.mkdir()
    raw_name = None
    if rhubarb is not None:
        raw_name = f"{char_id}_lipsync.rhubarb.json"
        (out / raw_name).write_text(json.dumps(rhubarb, indent=2) + "\n", encoding="utf-8")
    doc = build_document(frames, fps, size, char_id, hands=hands, library=library, blink=blink, blink_seed=blink_seed,
                         rhubarb=rhubarb, jaw=jaw, lipsync_offset=lipsync_offset, lipsync_raw=raw_name,
                         source={"shot": shot_id, "first_frame": shot["start_f"], "proxy": proj["proxy"]["file"]})
    (out / "face_hand_tracks.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    report = {"shot": shot_id, "character": char_id, "frames": frames, "channels": report_for(doc, char_id),
              "seconds": round(time.perf_counter() - t0, 2)}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rel = out.relative_to(project_dir).as_posix()
    append_event(project_dir, "motion_face_hand", shot=shot_id, folder=rel, channels=sorted(doc["characters"][char_id]))
    return {**report, "folder": rel, "notes": doc["notes"], "doc": doc}


def check_file(path: Path) -> list[str]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {path}: {exc}"]
    return contracts.validate_face_hand_tracks(doc)


def add_cli(sub) -> None:
    p = sub.add_parser("facehand", help="3d: hands, blinks and lip sync as sprite-swap tracks (face_hand_tracks.json)")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--char", default="char_01")
    p.add_argument("--audio", default=None, help="the line of dialogue (WAV/OGG) for Rhubarb")
    p.add_argument("--dialog", default=None, help="its text, makes Rhubarb more accurate")
    p.add_argument("--rhubarb-json", default=None, help="Rhubarb's JSON output, instead of running it")
    p.add_argument("--capture", default=None, help=".npz of hand and face tracking (default: run MediaPipe)")
    p.add_argument("--library", default=None, help="JSON {hand_r: {sprite: [8 numbers]}, hand_l: {...}}: reference vectors of the hand sprites")
    p.add_argument("--blink-seed", type=int, default=1729)
    p.add_argument("--procedural-blink", action="store_true", help="seeded blinks even when the face is tracked")
    p.add_argument("--lipsync-offset", type=int, default=0, help="frames to delay (+) or advance (-) the mouth")

    def run(args):
        rhubarb = json.loads(Path(args.rhubarb_json).read_text(encoding="utf-8")) if args.rhubarb_json else None
        library = json.loads(Path(args.library).read_text(encoding="utf-8")) if args.library else None
        capture = load_capture(Path(args.capture)) if args.capture else None
        res = build_shot(resolve_project(args.project), args.shot, args.char, capture=capture, library=library, rhubarb=rhubarb,
                         audio=Path(args.audio) if args.audio else None, dialog=Path(args.dialog) if args.dialog else None,
                         blink_seed=args.blink_seed, lipsync_offset=args.lipsync_offset, procedural_blink=args.procedural_blink)
        print(f"{res['shot']} {res['character']}: {res['frames']} frames -> {res['folder']}/face_hand_tracks.json")
        for name, c in res["channels"].items():
            if isinstance(c, dict):
                print(f"  {name:10s} {c['keys']:3d} keys, {c['switches']} switches, short runs {c['short_runs']}, flips {c['flips']}")
            else:
                print(f"  {name:10s} {c}")
        for n in res["notes"]:
            print(f"  note: {n}")

    p.set_defaults(func=run)

    c = sub.add_parser("facehand-check", help="validate a face_hand_tracks.json")
    c.add_argument("file")

    def run_check(args):
        problems = check_file(Path(args.file))
        if problems:
            raise UserError("face/hand check failed:\n  " + "\n  ".join(problems))
        print("face_hand_tracks.json is valid")

    c.set_defaults(func=run_check)
