"""Pan plate (TASK-019): the wide plate covers the whole pan, has no ghosts, and LaMa fills only never-seen pixels."""

import cv2
import numpy as np
import pytest

from layered_engine.errors import UserError
from layered_engine.intake import camera_check
from layered_engine.intake.shots import read_shots
from layered_engine.layers import pan_plate as pp
from layered_engine.testing import synth

W, H, PAN = 480, 270, 40          # frame size and pan in px (8.3 %)
GREEN = np.array([60, 200, 60], np.uint8)


def _fill_green(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = GREEN[::-1]
    return out


def _world():
    return synth._background(np.random.default_rng(3), W + PAN, H, 40)


def _clip(n=24, stationary=None):
    """Frames of a pan over a known world; a character walks across it (hiding different pixels each frame) and an
    optional stationary one stays in the same world place (hiding it in every frame). Returns frames, keeps, transforms."""
    world, frames, keeps, transforms = _world(), [], [], []
    for k in range(n):
        off = int(round(PAN * k / (n - 1)))
        frame = world[:, off:off + W].copy()
        keep = np.full((H, W), 255, np.uint8)
        for cx in [60 + 18 * k - off] + ([stationary - off] if stationary is not None else []):
            cv2.rectangle(frame, (cx - 15, 120), (cx + 15, 250), (20, 20, 220), -1)
            cv2.rectangle(keep, (cx - 17, 118), (cx + 17, 252), 0, -1)
        frames.append(frame), keeps.append(keep)
        transforms.append(np.array([[1, 0, off], [0, 1, 0], [0, 0, 1]], float))      # frame -> frame 0
    return world, frames, keeps, transforms


def test_canvas_spans_the_whole_pan():
    _, frames, keeps, transforms = _clip()
    res = pp.stitch(frames, transforms, keeps)
    assert res["size"] == (W + PAN - 2 * pp.EDGE_PX, H - 2 * pp.EDGE_PX)
    assert res["seen"][:, :].all()                          # a walking character hides no pixel in every frame


def test_median_removes_the_walking_character_without_ghosts():
    world, frames, keeps, transforms = _clip()
    res = pp.stitch(frames, transforms, keeps)
    e = pp.EDGE_PX
    ref = world[e:-e, e:-e]
    err = np.abs(res["plate"].astype(int) - ref.astype(int)).max(axis=2)
    assert (err[:, 6:-6] > 30).mean() < 0.005                        # the character's red (20,20,220) is nowhere in the plate
    m = pp.source_match(res["plate"], frames, res["mats"], res["stack_valid"])
    assert m["bad_pct"] < 1.0


def test_unmasked_character_ghosts_are_caught_by_the_source_match():
    _, frames, _, transforms = _clip(n=8)
    res = pp.stitch(frames, transforms, [None] * len(frames))         # no character masks: red smears into the plate
    clean = pp.stitch(frames, transforms, _clip(n=8)[2])
    bad = pp.source_match(res["plate"], frames, res["mats"], res["stack_valid"])["bad_pct"]
    ok = pp.source_match(clean["plate"], frames, clean["mats"], clean["stack_valid"])["bad_pct"]
    assert bad > ok


def test_temporal_median_even_and_odd_counts():
    stack = np.array([10, 20, 200, 30], np.uint8).reshape(4, 1, 1, 1).repeat(3, axis=3)
    valid = np.array([True, True, False, True]).reshape(4, 1, 1)
    med, count = pp.temporal_median(stack, valid)
    assert count[0, 0] == 3 and med[0, 0, 0] == 20          # 10,20,30 -> 20, the invalid 200 is ignored
    valid[3] = False
    med, count = pp.temporal_median(stack, valid)
    assert count[0, 0] == 2 and med[0, 0, 0] == 15
    med, count = pp.temporal_median(stack, np.zeros_like(valid))
    assert count[0, 0] == 0 and med[0, 0, 0] == 0


def test_unreasonable_camera_path_is_refused():
    _, frames, keeps, transforms = _clip(n=2)
    transforms[1] = np.array([[1, 0, 5 * W], [0, 1, 0], [0, 0, 1]], float)
    with pytest.raises(UserError):
        pp.stitch(frames, transforms, keeps)


def test_samples_are_even_and_include_both_ends():
    idx = pp.sample_indices(700, 48)
    assert len(idx) == 48 and idx[0] == 0 and idx[-1] == 699
    assert pp.sample_indices(5, 48) == [0, 1, 2, 3, 4]


def test_to_proxy_scale_doubles_the_translation_only():
    T = pp.to_proxy_scale([[1, 0, 10], [0, 1, -4]], 0.5)
    assert np.allclose(T, [[1, 0, 20], [0, 1, -8], [0, 0, 1]])


def test_lama_fills_only_the_never_seen_pixels(monkeypatch, intake_done, proj_copy):
    """End to end on the synthetic slow pan: a stationary 'character' is masked in every frame, so its pixels are the
    only ones LaMa (a stand-in here) may touch."""
    pdir = proj_copy
    shot = next(s for s in read_shots(pdir)["shots"] if s["camera"]["move"] == "truck" and s["status"] == "accepted")
    from layered_engine.media import iter_frames
    from layered_engine.project import load_project

    proxy_h = load_project(pdir)["proxy"]["height"]

    def segment(bgr):                                       # the synthetic character: its body colour (60,60,200)
        a = np.all(np.abs(bgr.astype(int) - (60, 60, 200)) < 12, axis=2)
        return cv2.dilate(a.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)

    calls = []

    def runner(rgb, hole):
        calls.append(int(hole.sum()))
        return _fill_green(rgb, hole)

    res = pp.make_pan_plate(pdir, shot["id"], segment=segment, runner=runner)
    plate = cv2.imread(str(pdir / res["folder"] / "pan_plate.png"))
    hole = cv2.imread(str(pdir / res["folder"] / "hole_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert plate.shape[1] > 1.04 * 854 * (proxy_h / 480) and abs(plate.shape[0] - (proxy_h - 2 * pp.EDGE_PX)) <= 4      # wider than one frame
    assert res["hole_pct"] > 0 and calls, "the stationary character leaves a never-seen hole"
    interior = cv2.erode(hole, np.ones((9, 9), np.uint8)) > 0       # the 3 px edge band is feathered into the surroundings
    assert interior.any() and (plate[interior] == GREEN).all()      # filled with the stand-in's colour ...
    assert not (plate[hole == 0] == GREEN).all(axis=1).any()  # ... and only there
    assert res["source_match"]["bad_pct"] < pp.MATCH_WARN_PCT
    assert (pdir / res["folder"] / "pan_plate.json").is_file()
    again = pp.make_pan_plate(pdir, shot["id"], segment=segment, runner=runner)
    assert again["folder"].endswith("pan_plate_v002")        # a redo is a new version


def test_rejected_shot_gets_no_plate(proj_copy):
    rejected = next(s for s in read_shots(proj_copy)["shots"] if s["status"] == "rejected")
    with pytest.raises(UserError):
        pp.make_pan_plate(proj_copy, rejected["id"], segment=None)
