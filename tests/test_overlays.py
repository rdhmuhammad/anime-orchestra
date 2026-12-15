import cv2
import numpy as np
import pytest

from layered_engine import overlays
from layered_engine.errors import UserError
from layered_engine.intake import camera_check

CFG = {"max_pan_pct": 10.0, "max_scale_pct": 2.0, "max_rot_deg": 1.0, "max_bg_residual_pct": 5.0}


def test_validate_and_ids():
    m = overlays.validate({"x": 0.05, "y": 0.9, "w": 0.2, "h": 0.08, "frames": [10, 20.0], "label": "logo"})
    assert m["frames"] == [10, 20] and m["label"] == "logo"
    assert overlays.next_id([{"id": "mask_1"}, {"id": "mask_3"}]) == "mask_2"
    for bad in ({"x": 0.9, "y": 0, "w": 0.2, "h": 0.1}, {"x": 0, "y": 0, "w": 0, "h": 0.1}, {"x": "a"},
                {"x": 0, "y": 0, "w": 0.1, "h": 0.1, "frames": [5, 2]}, {"x": 0, "y": 0, "w": 0.1, "h": 0.1, "frames": "x"}):
        with pytest.raises(UserError):
            overlays.validate(bad)


def test_keep_mask_geometry_and_frame_range():
    masks = [{"id": "m", "x": 0.5, "y": 0.5, "w": 0.25, "h": 0.25, "frames": [10, 20]}]
    assert overlays.keep_mask(masks, 9, 200, 100) is None and overlays.keep_mask(masks, 21, 200, 100) is None
    keep = overlays.keep_mask(masks, 10, 200, 100)
    assert keep.shape == (100, 200) and keep[60, 120] == 0 and keep[10, 10] == 255
    assert keep[50, 100 - overlays.MARGIN_PX + 1] == 0 and keep[50, 100 - overlays.MARGIN_PX - 2] == 255  # margin grows it
    img = np.full((100, 200, 3), 100, np.uint8)
    assert overlays.draw(img, masks, 5) is not None and (overlays.draw(img, masks, 5) == img).all()
    assert (overlays.draw(img, masks, 15) != img).any()


def _caption_over_pan(h_bar=48):
    """6% pan of a textured world with a static high-contrast caption bar burned into the bottom."""
    W, H = 427, 240
    world = cv2.GaussianBlur((np.random.default_rng(3).random((H, W * 2)) * 255).astype(np.uint8), (5, 5), 0)
    bar = np.zeros((h_bar, W), np.uint8)
    for i in range(0, W, 8):
        for j in range(0, h_bar, 8):
            bar[j:j + 8, i:i + 8] = 255 if (i // 8 + j // 8) % 2 == 0 else 20
    n, frames = 48, []
    for k in range(n):
        x = int(round(k / (n - 1) * 0.06 * W))
        f = world[:H, x:x + W].copy()
        f[H - h_bar - 10:H - 10, :] = bar
        frames.append(f)
    mask = [{"id": "m", "x": 0.0, "y": (H - h_bar - 10) / H, "w": 1.0, "h": h_bar / H, "frames": None}]
    return frames, mask, (W, H)


def test_static_caption_over_a_pan_is_not_a_moving_background():
    frames, masks, (W, H) = _caption_over_pan()
    plain = camera_check.analyse_pairs(frames)
    status, reason, _ = camera_check.classify(plain, CFG)
    assert status == "rejected" and "background moving" in reason       # the caption looks like a non-panning background
    keeps = [overlays.keep_mask(masks, k, W, H) for k in range(len(frames))]
    masked = camera_check.analyse_pairs(frames, keeps)
    assert camera_check.classify(masked, CFG)[0] == "accepted"
    assert masked["bg_residual_pct"] < 1.0 and 5.5 < masked["pan_pct"][0] < 6.5   # the real pan is still measured


def test_masked_features_are_not_matched():
    frames, masks, (W, H) = _caption_over_pan()
    keep = overlays.keep_mask(masks, 0, W, H)
    kp, _ = camera_check._orb.detectAndCompute(frames[0], keep)
    ys = [p.pt[1] for p in kp]
    assert kp and min(ys) < H - 70 and all(y < H - 70 or y > H - 10 for y in ys)
