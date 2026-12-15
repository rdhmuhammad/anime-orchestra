"""The articulated rig shared by part splitting (TASK-023), pose extraction (TASK-024) and the renderer (TASK-025).

Spec: wiki concepts/layer-2-cutouts-and-clean-plate (2c) and concepts/layer-3a-motion-extraction.

A character is a tree of parts. Every part is a bone: it starts at its pivot (the joint it rotates about) and points to
its far end. A part's *local angle* is its bone's image-plane direction minus its parent's, in degrees, so a bent elbow
is one number whatever the arm is doing. The renderer rotates a part by (local angle now - local angle at rest).
"""

from __future__ import annotations

import math

import numpy as np

# MediaPipe Pose landmark indices (33-landmark model) for the joints the rig uses.
LANDMARKS = {"nose": 0, "ear_l": 7, "ear_r": 8, "shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14,
             "wrist_l": 15, "wrist_r": 16, "hip_l": 23, "hip_r": 24, "knee_l": 25, "knee_r": 26,
             "ankle_l": 27, "ankle_r": 28}

# part id -> (parent, pivot joint, far-end joint). Derived joints: pelvis, neck, head (see `joints_from`).
PARTS: dict[str, tuple[str | None, str, str]] = {
    "torso": (None, "pelvis", "neck"),
    "head": ("torso", "neck", "head"),
    "upper_arm_l": ("torso", "shoulder_l", "elbow_l"),
    "forearm_l": ("upper_arm_l", "elbow_l", "wrist_l"),
    "upper_arm_r": ("torso", "shoulder_r", "elbow_r"),
    "forearm_r": ("upper_arm_r", "elbow_r", "wrist_r"),
    "thigh_l": ("torso", "hip_l", "knee_l"),
    "shin_l": ("thigh_l", "knee_l", "ankle_l"),
    "thigh_r": ("torso", "hip_r", "knee_r"),
    "shin_r": ("thigh_r", "knee_r", "ankle_r"),
}
# Z order back to front: far-side limbs first, torso, near-side limbs, head on top.
Z_ORDER = ["thigh_r", "shin_r", "upper_arm_r", "forearm_r", "torso", "thigh_l", "shin_l", "head",
           "upper_arm_l", "forearm_l"]
MIN_VISIBILITY = 0.5


def part_joints(part: str) -> tuple[str, ...]:
    return tuple(j for j in PARTS[part][1:])


def depth_first(parts) -> list[str]:
    """Parents before children, in a stable order."""
    parts = set(parts)
    out: list[str] = []
    while len(out) < len(parts):
        for p in sorted(parts - set(out)):
            if PARTS[p][0] is None or PARTS[p][0] in out or PARTS[p][0] not in parts:
                out.append(p)
    return out


def joints_from(points: np.ndarray, visibility: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Named joint positions (+ derived pelvis, neck, head) and visibility from a (33, 2) landmark array in pixels.

    A joint is returned only when its landmark(s) are visible enough, so a bust shot simply has no legs.
    """
    pts = np.asarray(points, dtype=np.float64)
    vis = np.ones(len(pts)) if visibility is None else np.asarray(visibility, dtype=np.float64)
    joints: dict[str, np.ndarray] = {}
    conf: dict[str, float] = {}
    for name, idx in LANDMARKS.items():
        if idx < len(pts) and vis[idx] >= MIN_VISIBILITY and np.all(np.isfinite(pts[idx])):
            joints[name], conf[name] = pts[idx], float(vis[idx])

    def mid(new: str, a: str, b: str) -> None:
        if a in joints and b in joints:
            joints[new], conf[new] = (joints[a] + joints[b]) / 2, min(conf[a], conf[b])

    mid("pelvis", "hip_l", "hip_r")
    mid("neck", "shoulder_l", "shoulder_r")
    mid("ear_mid", "ear_l", "ear_r")
    if "ear_mid" in joints:
        joints["head"], conf["head"] = joints.pop("ear_mid"), conf.pop("ear_mid")
    elif "nose" in joints:
        joints["head"], conf["head"] = joints["nose"], conf["nose"]
    return joints, conf


def available_parts(joints: dict) -> list[str]:
    """Parts whose pivot and far end are both known. Without a torso there is nothing to hang the rest on."""
    present = [p for p in PARTS if all(j in joints for j in part_joints(p))]
    return present if "torso" in present else []


def effective_parent(part: str, present) -> str | None:
    parent = PARTS[part][0]
    while parent is not None and parent not in present:
        parent = PARTS[parent][0]
    return parent


def bone_angle(joints: dict, part: str) -> float:
    a, b = (joints[j] for j in part_joints(part))
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def wrap180(deg):
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def local_angles(joints: dict, present: list[str]) -> dict[str, float]:
    """Local angle of each present part, wrapped to (-180, 180]."""
    out = {}
    for p in present:
        parent = effective_parent(p, present)
        out[p] = float(wrap180(bone_angle(joints, p) - (bone_angle(joints, parent) if parent else 0.0)))
    return out
