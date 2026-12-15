# Decision: Run MediaPipe in its own Python environment

**Summary**: MediaPipe Pose runs through a worker process in a separate environment (`LVE_POSE_PYTHON`) because installing it replaces the engine's OpenCV build, instead of being a dependency of the engine.
**Sources**: install dry-run 2026-12-15 (TASK-024); same reasoning as [[decisions/lama-onnx-instead-of-iopaint]]
**Last updated**: 2026-12-15

---

## Context
`uv pip install --dry-run mediapipe` on Python 3.13 resolves (mediapipe 1.4.0) but adds `opencv-contrib-python` next to the engine's `opencv-python-headless`, plus matplotlib and sounddevice, and changes flatbuffers. Both OpenCV wheels own the `cv2` module, so whichever installs last breaks the other, and the GUI and every intake step import `cv2`.

## Decision
The engine does not depend on MediaPipe. `motion/pose.py` uses it in-process only when importable; otherwise it runs `motion/mediapipe_worker.py` with the Python named by `LVE_POSE_PYTHON` (`uv venv .venv-pose`, `uv pip install --python .venv-pose mediapipe`) and reads the landmarks back from an .npy file. The model file `pose_landmarker_lite.task` (Apache-2.0, about 6 MB) lives in the workspace `models` folder.

## Consequences
- One extra environment to set up before `lve pose` and `lve parts` (without `--landmarks`) work; a clear error says how.
- Landmarks can always be supplied by hand (`lve parts --landmarks`), so the rest of the rig works without MediaPipe.
- The worker protocol is tested with a stand-in and has run for real: `.venv-pose` processed 200 proxy frames in 14 s ([[patterns/motion/pose-to-spline-keyframes]]).

## Related pages

- [[patterns/motion/pose-to-spline-keyframes]]
- [[decisions/lama-onnx-instead-of-iopaint]]
- [[concepts/tool-stack]]
