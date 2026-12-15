"""A synthetic articulated figure with known joints, for the rig tests (TASK-022..025).

`rest_joints()` are pixel positions; `landmarks(joints)` turns them into the 33-row MediaPipe array (normalized x, y and
visibility). `draw(joints)` paints the figure (soft alpha edges, a different colour per body part) on a transparent
BGRA canvas; `walk(n)` animates the arms and legs along a sinusoid so the pose pipeline has something to follow.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from layered_engine import rig

W, H = 400, 520

REST = {"ear_l": (185, 98), "ear_r": (215, 98), "nose": (200, 108),
        "shoulder_l": (160, 160), "shoulder_r": (240, 160), "elbow_l": (128, 225), "elbow_r": (272, 225),
        "wrist_l": (108, 290), "wrist_r": (292, 290), "hip_l": (180, 310), "hip_r": (220, 310),
        "knee_l": (176, 400), "knee_r": (224, 400), "ankle_l": (172, 490), "ankle_r": (228, 490)}

COLORS = {"torso": (200, 120, 60), "head": (120, 180, 230), "upper_arm_l": (60, 160, 60), "forearm_l": (80, 220, 120),
          "upper_arm_r": (60, 60, 190), "forearm_r": (110, 110, 240), "thigh_l": (160, 60, 160), "shin_l": (220, 110, 220),
          "thigh_r": (30, 140, 200), "shin_r": (80, 190, 240)}


def rest_joints() -> dict:
    return {k: np.array(v, dtype=np.float64) for k, v in REST.items()}


def landmarks(joints: dict, canvas=(W, H)) -> np.ndarray:
    arr = np.zeros((33, 3))
    for name, idx in rig.LANDMARKS.items():
        arr[idx] = [joints[name][0] / canvas[0], joints[name][1] / canvas[1], 1.0]
    return arr


def _limb(mask, color_img, a, b, width, color):
    a, b = tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b)
    cv2.line(mask, a, b, 255, width, cv2.LINE_AA)
    cv2.line(color_img, a, b, color, width + 2)
    cv2.circle(mask, b, width // 2, 255, -1, cv2.LINE_AA)
    cv2.circle(color_img, b, width // 2 + 1, color, -1)


def draw(joints: dict) -> np.ndarray:
    """BGRA, straight alpha, full canvas."""
    mask = np.zeros((H, W), np.uint8)
    color = np.zeros((H, W, 3), np.uint8)
    j = joints
    pelvis = (j["hip_l"] + j["hip_r"]) / 2
    neck = (j["shoulder_l"] + j["shoulder_r"]) / 2
    head_c = (j["ear_l"] + j["ear_r"]) / 2
    for side in ("r", "l"):                                   # far side first
        _limb(mask, color, j[f"hip_{side}"], j[f"knee_{side}"], 34, COLORS[f"thigh_{side}"])
        _limb(mask, color, j[f"knee_{side}"], j[f"ankle_{side}"], 28, COLORS[f"shin_{side}"])
    quad = np.rint(np.array([j["shoulder_l"], j["shoulder_r"], j["hip_r"], j["hip_l"]])).astype(np.int32)
    cv2.fillPoly(mask, [quad], 255, cv2.LINE_AA)
    cv2.fillPoly(color, [quad], COLORS["torso"])
    for side in ("r", "l"):
        _limb(mask, color, j[f"shoulder_{side}"], j[f"elbow_{side}"], 26, COLORS[f"upper_arm_{side}"])
        _limb(mask, color, j[f"elbow_{side}"], j[f"wrist_{side}"], 22, COLORS[f"forearm_{side}"])
    _limb(mask, color, neck, head_c - (0, 25), 20, COLORS["torso"])      # neck
    cv2.circle(mask, tuple(int(v) for v in head_c - (0, 12)), 36, 255, -1, cv2.LINE_AA)
    cv2.circle(color, tuple(int(v) for v in head_c - (0, 12)), 37, COLORS["head"], -1)
    out = np.dstack([color, mask])
    out[out[..., 3] == 0, :3] = 0
    return out


def _rotate(point, pivot, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    d = point - pivot
    return pivot + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])


def pose(swing: float = 0.0, bend: float = 0.0) -> dict:
    """The rest figure with the left arm swung by `swing` degrees about the shoulder and the elbow bent by `bend`."""
    j = rest_joints()
    for side, sign in (("l", 1), ("r", -1)):
        sh = j[f"shoulder_{side}"]
        for name in (f"elbow_{side}", f"wrist_{side}"):
            j[name] = _rotate(j[name], sh, sign * swing)
        el = j[f"elbow_{side}"]
        j[f"wrist_{side}"] = _rotate(j[f"wrist_{side}"], el, sign * bend)
    return j


def walk(n: int, cycles: float = 2.0) -> np.ndarray:
    """(n, 33, 3) landmarks of arms swinging +-30 degrees with the elbow bending up to 44 degrees, `cycles` times over the
    clip. Frame 0 is the rest pose."""
    frames = []
    for t in range(n):
        phase = 2 * math.pi * cycles * t / max(n - 1, 1)
        frames.append(landmarks(pose(30 * math.sin(phase), 22 * (1 - math.cos(phase)))))
    return np.stack(frames)


def write_project(root: Path, shot="shot_001", char="char_01") -> Path:
    """A minimal project folder holding one cutout of the figure and a clean plate, without running the intake."""
    pdir = Path(root) / "proj"
    layers = pdir / "shots" / shot / "layers"
    (layers / "v001").mkdir(parents=True)
    (layers / "plate_v001").mkdir()
    layer = draw(rest_joints())
    cv2.imwrite(str(layers / "v001" / f"{char}.png"), layer)
    ys, xs = np.nonzero(layer[..., 3] > 5)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    (layers / "v001" / "cutout.json").write_text(json.dumps({
        "shot": shot, "frame": 0, "source": "shots/frame.png", "canvas": [W, H],
        "characters": [{"id": char, "file": f"shots/{shot}/layers/v001/{char}.png", "bbox": bbox, "area_pct": 20.0}]}))
    plate = np.full((H, W, 3), (200, 190, 170), np.uint8)
    cv2.imwrite(str(layers / "plate_v001" / "bg_plate.png"), plate)
    cv2.imwrite(str(layers / "plate_v001" / "hole_mask.png"), cv2.dilate((layer[..., 3] > 5).astype(np.uint8) * 255, np.ones((5, 5), np.uint8)))
    (layers / "plate_v001" / "plate.json").write_text(json.dumps({"cutouts": "v001", "removed": [char]}))
    (pdir / "history.jsonl").write_text("")
    return pdir
