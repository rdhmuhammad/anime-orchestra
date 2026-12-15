"""Depth planes (TASK-020): 2-3 straight-alpha planes, feathered edges, disocclusions filled and grown by parallax."""

import json

import cv2
import numpy as np
import pytest

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.layers import depth_planes as dp
from layered_engine.testing import synth

W, H = 320, 180
GREEN = np.array([60, 200, 60], np.uint8)


def _depth(levels=(0.1, 0.5, 0.9)):
    """Left third far, middle mid, right third near (plus a little noise): a depth map with clear histogram valleys."""
    d = np.zeros((H, W), np.float32)
    n = len(levels)
    for i, v in enumerate(levels):
        d[:, i * W // n:(i + 1) * W // n] = v
    return np.clip(d + np.random.default_rng(1).normal(0, 0.01, d.shape).astype(np.float32), 0, 1)


def _plate():
    return cv2.cvtColor(synth._background(np.random.default_rng(5), W, H, 40), cv2.COLOR_RGB2BGR)


def _fill_green(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = GREEN[::-1]
    return out


def test_only_the_small_apache_checkpoint_is_configured():
    assert "small" in dp.MODEL_URL.lower() and "small" in dp.MODEL_DIR
    assert not any(w in dp.MODEL_URL.lower() for w in ("base", "large", "giant"))
    assert len(dp.MODEL_SHA256) == 64


def test_three_valleys_give_three_planes_far_to_near():
    d = _depth()
    thresholds, method = dp.choose_thresholds(d)
    assert method == "valleys" and len(thresholds) == 2
    assert 0.1 < thresholds[0] < 0.5 < thresholds[1] < 0.9
    res = dp.split(_plate(), d, travel_px=30, runner=_fill_green)
    assert [p["id"] for p in res["planes"]] == ["bg_far", "bg_mid", "bg_near"]
    zs = [p["depth_z"] for p in res["planes"]]
    assert zs[0] > zs[1] > zs[2] > 0


def test_two_valleys_at_most_three_planes_and_two_when_bimodal():
    d = _depth((0.15, 0.85))
    assert len(dp.choose_thresholds(d)[0]) == 1
    many = _depth((0.1, 0.3, 0.5, 0.7, 0.9))
    assert len(dp.choose_thresholds(many)[0]) <= dp.MAX_PLANES - 1


def test_flat_depth_falls_back_to_kmeans_with_requested_count():
    d = np.random.default_rng(2).uniform(0, 1, (H, W)).astype(np.float32)
    thresholds, method = dp.choose_thresholds(d, 3)
    assert method == "kmeans" and len(thresholds) == 2
    with pytest.raises(UserError):
        dp.choose_thresholds(d, 9)


def test_planes_are_straight_alpha_with_a_2_to_4_px_feather():
    res = dp.split(_plate(), _depth(), travel_px=30, runner=_fill_green)
    near = next(p for p in res["planes"] if p["id"] == "bg_near")
    rgba = near["rgba"]
    assert rgba.shape == (H, W, 4) and rgba.dtype == np.uint8
    row = rgba[H // 2, :, 3].astype(int)
    edge = np.flatnonzero((row > 0) & (row < 255))
    assert 1 <= len(edge) <= 8, "a soft edge, not a hard one and not a smear"
    assert (row[: W // 2] == 0).all() and (row[-W // 6:] == 255).all()
    plate = _plate()
    solid = rgba[..., 3] == 255                                   # straight alpha: colours are not multiplied by alpha
    assert (rgba[..., :3][solid] == plate[solid]).all()
    with pytest.raises(UserError):
        dp.feather_alpha(near["mask"], 8)


def test_disocclusion_hole_is_grown_by_the_parallax_and_only_it_is_filled():
    plate = _plate()
    res = dp.split(plate, _depth(), travel_px=30, runner=_fill_green)
    far = res["planes"][0]
    mid, near = res["planes"][1], res["planes"][2]
    assert far["max_parallax_px"] > 0 and near["max_parallax_px"] == 0 and near["hole_pct"] == 0
    z = {p["id"]: p["depth_z"] for p in res["planes"]}
    s = dp.parallax_px(z["bg_far"], z["bg_near"], res["z_ref"], 30)
    assert far["max_parallax_px"] >= s - 0.01
    footprint = cv2.bitwise_or(mid["mask"], near["mask"])
    assert (far["hole"][footprint > 0] > 0).all()                 # everything nearer is behind-filled ...
    assert far["hole_pct"] > 100 * (footprint > 0).mean()        # ... and the hole is larger than the footprint (parallax margin)
    rgba = far["rgba"]
    inside = cv2.erode(far["hole"], np.ones((9, 9), np.uint8)) > 0
    assert (rgba[..., :3][inside] == GREEN).all()
    outside = far["hole"] == 0
    assert (rgba[..., :3][outside] == plate[outside]).all()      # real pixels untouched
    assert (far["valid"] > 0).all() or far["valid"][far["hole"] > 0].all()


def test_more_travel_means_a_bigger_hole():
    small = dp.split(_plate(), _depth(), travel_px=5, runner=_fill_green)["planes"][0]["hole_pct"]
    large = dp.split(_plate(), _depth(), travel_px=40, runner=_fill_green)["planes"][0]["hole_pct"]
    assert large > small


def test_end_to_end_writes_a_valid_manifest_fragment(intake_done, proj_copy):
    from layered_engine.layers import pan_plate
    from layered_engine.intake.shots import read_shots

    pdir = proj_copy
    shot = next(s for s in read_shots(pdir)["shots"] if s["camera"]["move"] == "truck" and s["status"] == "accepted")
    pan_plate.make_pan_plate(pdir, shot["id"], segment=None, runner=_fill_green)

    def fake_depth(bgr):
        h, w = bgr.shape[:2]
        return np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))      # a ramp: no valley -> k-means

    res = dp.make_depth_planes(pdir, shot["id"], planes=3, depth_runner=fake_depth, runner=_fill_green)
    folder = pdir / res["folder"]
    assert res["folder"].endswith("planes_v001") and len(res["planes"]) == 3
    assert (folder / "depth_planes.json").is_file() and (folder / "depth.png").is_file()
    assert res["warnings"], "the ramp has no valley: the user is told"
    assert contracts.validate_layers_manifest(json.loads((folder / "depth_planes.json").read_text())["planes"], folder) == []
    again = dp.make_depth_planes(pdir, shot["id"], planes=3, depth_runner=fake_depth, runner=_fill_green)
    assert again["folder"].endswith("planes_v002")


def test_no_plate_no_planes(proj_copy):
    with pytest.raises(UserError):
        dp.make_depth_planes(proj_copy, "shot_001", depth_runner=lambda b: np.zeros(b.shape[:2], np.float32))
