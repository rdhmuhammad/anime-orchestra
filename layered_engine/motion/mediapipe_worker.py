"""Runs MediaPipe Pose Landmarker in its own Python (task TASK-024). Standalone: imports only mediapipe, numpy and cv2.

MediaPipe pulls in opencv-contrib-python, which cannot live in the same environment as the engine's
opencv-python-headless (both own the `cv2` module), so the engine runs this file with the interpreter named by
LVE_POSE_PYTHON and reads the landmarks back from an .npy file: (frames, 33, 3) float32 of x, y (0..1) and visibility,
NaN rows where no person was found.

    python mediapipe_worker.py --model M.task --out OUT.npy --image frame.png
    python mediapipe_worker.py --model M.task --out OUT.npy --video proxy.mp4 --start 120 --stop 260 --fps 24
"""

import argparse

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None, help="exclusive")
    ap.add_argument("--fps", type=float, default=24.0)
    args = ap.parse_args()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    rows = []
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        if args.image:
            frames = [(0, cv2.imread(args.image, cv2.IMREAD_COLOR))]
        else:
            cap = cv2.VideoCapture(args.video)
            if args.start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
            frames, i = [], 0
            while args.stop is None or args.start + i < args.stop:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append((i, frame))
                i += 1
            cap.release()
        for i, frame in frames:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, round(i * 1000.0 / args.fps))
            rows.append(np.array([[p.x, p.y, p.visibility] for p in result.pose_landmarks[0]], dtype=np.float32)
                        if result.pose_landmarks else np.full((33, 3), np.nan, np.float32))
    np.save(args.out, np.stack(rows) if rows else np.zeros((0, 33, 3), np.float32))


if __name__ == "__main__":
    main()
