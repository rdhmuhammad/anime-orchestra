"""Burned-in overlays (logos, captions) declared as mask rectangles in project.json (task TASK-034).

Spec: wiki decisions/mask-burned-in-overlays. A mask is {"id", "x", "y", "w", "h", "frames", "label"}: x/y/w/h are
fractions of the frame (top-left origin), `frames` is [first, last] on the project timeline or null for the whole clip.
"""

from __future__ import annotations

import cv2
import numpy as np

from layered_engine.errors import UserError

MARGIN_PX = 16   # grow each rectangle: ORB descriptors look ~15 px around a point, so edge features still see the logo


def validate(mask: dict) -> dict:
    """Return a clean copy of `mask` or raise UserError."""
    try:
        x, y, w, h = (float(mask[k]) for k in ("x", "y", "w", "h"))
    except (KeyError, TypeError, ValueError):
        raise UserError("an overlay mask needs numeric x, y, w and h (fractions of the frame)") from None
    if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.0 + 1e-9 and y + h <= 1.0 + 1e-9):
        raise UserError("overlay mask must lie inside the frame: 0 <= x, y < 1, w, h > 0, x + w <= 1, y + h <= 1")
    frames = mask.get("frames")
    if frames is not None:
        try:
            a, b = int(frames[0]), int(frames[1])
        except (TypeError, ValueError, IndexError):
            raise UserError("overlay mask frames must be [first, last] or empty") from None
        if a < 0 or b < a:
            raise UserError(f"overlay mask frame range {a}-{b} is not valid")
        frames = [a, b]
    out = {"id": str(mask.get("id") or ""), "x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4),
           "frames": frames, "label": str(mask.get("label") or "")}
    return out


def next_id(masks: list[dict]) -> str:
    used = {m.get("id") for m in masks}
    n = 1
    while f"mask_{n}" in used:
        n += 1
    return f"mask_{n}"


def active(masks: list[dict], frame: int) -> list[dict]:
    return [m for m in masks if m.get("frames") is None or m["frames"][0] <= frame <= m["frames"][1]]


def rect_px(m: dict, width: int, height: int, margin: int = 0) -> tuple[int, int, int, int]:
    x0 = max(int(m["x"] * width) - margin, 0)
    y0 = max(int(m["y"] * height) - margin, 0)
    x1 = min(int(np.ceil((m["x"] + m["w"]) * width)) + margin, width)
    y1 = min(int(np.ceil((m["y"] + m["h"]) * height)) + margin, height)
    return x0, y0, x1, y1


def keep_mask(masks: list[dict], frame: int, width: int, height: int) -> np.ndarray | None:
    """uint8 mask for OpenCV: 255 = analyse, 0 = ignore. None when nothing is masked on this frame."""
    act = active(masks, frame)
    if not act:
        return None
    keep = np.full((height, width), 255, np.uint8)
    for m in act:
        x0, y0, x1, y1 = rect_px(m, width, height, MARGIN_PX)
        keep[y0:y1, x0:x1] = 0
    return keep


def draw(img_bgr: np.ndarray, masks: list[dict], frame: int) -> np.ndarray:
    """Copy of the frame with the masks active on `frame` shaded red and outlined (for the Gate 0 preview)."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    for m in active(masks, frame):
        x0, y0, x1, y1 = rect_px(m, w, h)
        shade = out.copy()
        cv2.rectangle(shade, (x0, y0), (x1, y1), (0, 0, 255), -1)
        out = cv2.addWeighted(shade, 0.35, out, 0.65, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255), 2)
    return out
