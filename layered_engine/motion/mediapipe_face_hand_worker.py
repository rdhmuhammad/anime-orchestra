"""Runs MediaPipe Hand Landmarker and Face Landmarker in their own Python (task TASK-027). Standalone, like mediapipe_worker.py.

Writes one .npz with, per frame of the clip (NaN where nothing was found):
    hand_r, hand_l          (frames, 21, 3)  x, y (0..1 of the frame), z (MediaPipe's, relative to the wrist)
    eyeBlinkLeft, eyeBlinkRight, jawOpen, mouthFunnel, mouthPucker, eyeLookInLeft ...   (frames,) blendshape scores 0..1

Hand sides are the *character's* sides (hand_r is the character's right hand). MediaPipe labels hands as if the picture were
a mirrored selfie, so for ordinary footage its "Left" is the person's right hand: the labels are swapped here (SWAP_SIDES).

    python mediapipe_face_hand_worker.py --hand-model hand_landmarker.task --face-model face_landmarker.task \
        --video proxy.mp4 --start 120 --stop 260 --fps 24 --out OUT.npz
"""

import argparse

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

SWAP_SIDES = True
BLENDSHAPES = ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthFunnel", "mouthPucker")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand-model", required=True)
    ap.add_argument("--face-model", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None, help="exclusive")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.hand_model), running_mode=vision.RunningMode.VIDEO, num_hands=2))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.face_model), running_mode=vision.RunningMode.VIDEO,
        num_faces=1, output_face_blendshapes=True))
    cap = cv2.VideoCapture(args.video)
    if args.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    out = {"hand_r": [], "hand_l": [], **{name: [] for name in BLENDSHAPES}}
    i = 0
    while args.stop is None or args.start + i < args.stop:
        ok, frame = cap.read()
        if not ok:
            break
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts = round(i * 1000.0 / args.fps)
        found = {"hand_r": None, "hand_l": None}
        result = hands.detect_for_video(image, ts)
        for lm, side in zip(result.hand_landmarks, result.handedness):
            label = side[0].category_name                      # "Left" / "Right"
            mine = ("hand_r" if label == "Left" else "hand_l") if SWAP_SIDES else ("hand_l" if label == "Left" else "hand_r")
            if found[mine] is None:
                found[mine] = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        for name in ("hand_r", "hand_l"):
            out[name].append(found[name] if found[name] is not None else np.full((21, 3), np.nan, np.float32))
        scores = {}
        result = face.detect_for_video(image, ts)
        if result.face_blendshapes:
            scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
        for name in BLENDSHAPES:
            out[name].append(np.float32(scores.get(name, np.nan)))
        i += 1
    cap.release()
    np.savez(args.out, **{k: np.stack(v) if v else np.zeros((0, 21, 3) if k.startswith("hand") else (0,), np.float32)
                          for k, v in out.items()})


if __name__ == "__main__":
    main()
