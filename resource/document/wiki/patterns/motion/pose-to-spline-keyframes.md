# Pose to Spline Keyframes

**Summary**: How pose landmarks become `motion_keyframes.json`: local joint angles, gap filling, trend-preserving smoothing and a greedy fit that keeps a few Catmull-Rom keys per second with one tangent per key, so velocity is continuous everywhere.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(b) 3, §(e) 4, §(h.3); implementation notes 2026-12-15 (TASK-024)
**Last updated**: 2026-12-15

---

## Pipeline (`layered_engine/motion/pose.py`, `lve pose <project> <shot>`)

1. **Detect:** the backend returns (frames, 33, 3) x, y (0..1) and visibility from the analysis proxy, frames `start_f..end_f` of the shot, timestamps `i·1000/fps` ms (MediaPipe Pose Landmarker, VIDEO mode, one person).
2. **Joints → angles:** landmarks are scaled to pixels (so the aspect ratio does not skew angles), then [[patterns/assets/part-split-and-overlap-caps]]'s rig gives each part's local angle; confidence is the lowest visibility of the joints involved. A part tracked in under half the frames is left out with a warning rather than invented.
3. **Clean:** missing frames are linearly interpolated (and counted in the warnings), angles unwrapped, then Gaussian-smoothed (σ = 1 frame) with **odd reflection at the ends** so a clip that starts mid-swing is not pulled towards a flat start (plain nearest-padding shifted frame 0 by about 2° and the rest pose no longer matched).
4. **Fit:** `motion/spline.fit` starts with the two end frames and keeps adding a key at the worst frame until the curve is within tolerance (1° for angles, 0.002 of the frame for the root). Deterministic.
5. **Write** `shots/<id>/motion/vNNN/motion_keyframes.json` (+ `landmarks.npy` for reuse; history event `motion_pose`).

## File shape

```json
{ "version": 1, "fps": 24.0, "duration_frames": 96, "source": {"shot": "shot_001", "backend": "…", "detected_frames": 96},
  "warnings": [], "characters": { "char_01": { "channels": {
    "forearm_l": { "interpolation": "catmull-rom", "unit": "deg", "hold_frames": [],
                   "keys": [ {"f": 0, "v": 0.0, "c": 1.0}, {"f": 9, "v": -21.4, "c": 0.98} ] },
    "root_x": { "interpolation": "catmull-rom", "unit": "frame_fraction", "keys": [] } } } } }
```

Channels: one per tracked part (local angle in degrees, see [[patterns/assets/part-split-and-overlap-caps]]) plus `root_x`/`root_y` (pelvis as a fraction of the frame). `c` is the smoothed confidence at the key. The face/hand tracks of [[patterns/contracts/motion-json]] are not produced yet.

## The spline (`motion/spline.py`)

Cubic Hermite with one tangent per key: for Catmull-Rom the slope between the neighbouring keys (non-uniform form), one-sided at the ends; for `cubic-bezier` an explicit `t` per key. A key's tangent is shared by both segments, so velocity cannot jump at a key — there is no per-segment easing anywhere ([[decisions/splines-not-smoothstep]]). `hold_frames` `[first, last]` keep the value at `first` through `last`: the one deliberate exception, never produced by the extractor.

## Validation (acceptance: validates; velocity continuous)

`contracts.validate_motion_keyframes` rejects `step`/`smoothstep`/unknown interpolation, per-key `ease`/`easing`, unordered or out-of-range key frames, non-numeric values, confidence outside 0..1, bad holds and bezier keys without a tangent. `lve motion-check <file>` adds the numeric check: the velocity just before and after every interior key differs by under 0.01 per frame. A control proves the check can fail (a smoothstep run stops dead at its middle key; the spline runs through it).

## MediaPipe in its own environment

MediaPipe depends on `opencv-contrib-python`, which clashes with the engine's `opencv-python-headless` (same `cv2` module), the same kind of conflict as IOPaint in [[decisions/lama-onnx-instead-of-iopaint]]. So `default_backend()` uses MediaPipe in-process only if importable, otherwise a **worker** (`motion/mediapipe_worker.py`) run with the Python named by `LVE_POSE_PYTHON`, which writes the landmarks to an .npy. Setup: `uv venv .venv-pose`, `uv pip install --python .venv-pose mediapipe`, and put `pose_landmarker_lite.task` (about 6 MB, Apache-2.0, `storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/`) into the workspace `models` folder.

## Verified and not verified

Synthetic swinging-arm landmarks, a fake backend over the synthetic project's proxy, and the worker protocol with a stand-in (`tests/test_pose.py`).

**Real MediaPipe run (2026-12-15):** `.venv-pose` with mediapipe 1.4.0 on Python 3.13, `pose_landmarker_lite.task` (5.78 MB, sha256 `59929e1d…690d574a`) in the workspace `models` folder. `lve pose` on the real tram clip's shot_001 (200 frames of the 480p proxy) took **14 s**, found a person in 180 frames, wrote a file that passes `lve motion-check`. Only `torso`, `head` and the root were tracked: shoulders (visibility 1.0) and hips (0.84) were seen, but elbows, wrists and knees averaged 0.2–0.5 (the person is small and partly hidden), so the limbs were left out as designed. Noise findings: 36 frames had no detection (interpolated), and with the default tolerances real jitter costs many keys (head 70, root_y 116 for 200 frames), so the fit tolerances (1°, 0.002 of the frame) are too tight for real landmarks and need tuning on a clip with a clearly visible walker. Not yet run: `lve parts` with real landmarks on a real cutout, and a walk/gesture preview from real motion.

## Related pages

- [[concepts/layer-3a-motion-extraction]]
- [[decisions/splines-not-smoothstep]]
- [[decisions/mediapipe-in-its-own-environment]]
- [[patterns/contracts/motion-json]]
- [[patterns/rendering/articulated-render-and-preview]]
