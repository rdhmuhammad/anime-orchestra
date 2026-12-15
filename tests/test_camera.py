"""Camera track, pinhole projection and the coverage test (TASK-021, Phase 1b done test)."""

import json

import numpy as np
import pytest

from layered_engine.errors import UserError
from layered_engine.layers import depth_planes as dp
from layered_engine.render import camera

W, H = 160, 90
REST = {"cam_x": 0.0, "cam_y": 0.0, "cam_z": 0.0, "zoom": 1.0, "roll_deg": 0.0}


def _green(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = (60, 200, 60)
    return out


def test_catmull_rom_passes_through_keys_and_is_exact_on_a_line():
    f = [0, 10, 30, 40]
    assert np.allclose(camera.catmull_rom(f, [0, 5, 15, 20], np.array(f)), [0, 5, 15, 20])
    assert np.allclose(camera.catmull_rom(f, [0, 5, 15, 20], np.arange(41)), np.arange(41) / 2)   # a straight path stays straight
    assert camera.catmull_rom([3], [7.0], np.arange(5)).tolist() == [7.0] * 5


def test_fit_keys_follows_a_pan_with_a_few_keys():
    t = np.arange(97)
    x = 180 * (0.5 - 0.5 * np.cos(np.pi * t / 96))                  # ease in / out
    pos = np.stack([100 + x, np.full(97, 40.0)], axis=1)
    keys = camera.fit_keys(pos)
    assert keys[0]["f"] == 0 and keys[-1]["f"] == 96 and keys[0]["cam_x"] == 0 and 2 < len(keys) < 30
    cur = camera.evaluate(keys, t)
    assert np.abs(cur["cam_x"] - (pos[:, 0] - pos[0, 0])).max() <= camera.CAMERA_TOL_PX + 1e-3
    assert len(camera.fit_keys(np.zeros((50, 2)))) == 2             # a hold needs two keys


def test_reference_plane_follows_the_camera_and_others_slide_by_z_ref_over_z():
    centre = ((W - 1) / 2, (H - 1) / 2)
    cam = {**REST, "cam_x": 30.0, "cam_y": 4.0}
    M = camera.plane_matrix(40.0, 40.0, cam, [0, 0], centre)
    assert np.allclose(M, [[1, 0, -30], [0, 1, -4]])                # plane at z_ref: moves exactly with the camera
    far = camera.plane_matrix(60.0, 40.0, cam, [0, 0], centre)
    near = camera.plane_matrix(20.0, 40.0, cam, [0, 0], centre)
    assert far[0, 2] == pytest.approx(-30 * 40 / 60) and near[0, 2] == pytest.approx(-30 * 40 / 20)
    assert camera.plane_matrix(60, 40, REST, [0, 0], centre)[:, :2] == pytest.approx(np.eye(2))
    # the slide between two planes is the parallax the disocclusion fill was grown for
    assert abs(far[0, 2] - near[0, 2]) == pytest.approx(dp.parallax_px(60, 20, 40, 30))
    # canvas offset: a plane pixel p is frame-0 pixel p + offset
    assert camera.plane_matrix(40, 40, REST, [-25, -7], centre)[:, 2] == pytest.approx([-25, -7])
    # dolly in grows the near plane faster than the far one; passing a plane is refused
    dolly = {**REST, "cam_z": 10.0}
    assert camera.plane_matrix(20, 40, dolly, [0, 0], centre)[0, 0] > camera.plane_matrix(60, 40, dolly, [0, 0], centre)[0, 0] > 1
    with pytest.raises(UserError):
        camera.plane_matrix(20, 40, {**REST, "cam_z": 25.0}, [0, 0], centre)


def _planes(canvas_w, near_valid_w=40, far_x0=0):
    far = np.zeros((H, canvas_w, 4), np.uint8)
    far[..., :3] = (120, 90, 60)
    far[:, :, 3] = 255
    far_valid = np.zeros((H, canvas_w), np.uint8)
    far_valid[:, far_x0:] = 255
    near = np.zeros((H, canvas_w, 4), np.uint8)
    near[:, :near_valid_w] = (10, 10, 200, 255)
    near_valid = np.zeros((H, canvas_w), np.uint8)
    near_valid[:, :near_valid_w] = 255
    return [{"id": "bg_far", "z": 60.0, "offset": [0, 0], "rgba": far, "valid": far_valid},
            {"id": "bg_near", "z": 20.0, "offset": [0, 0], "rgba": near, "valid": near_valid}]


def _track(xs):
    xs = np.asarray(xs, float)
    z = np.zeros_like(xs)
    return {"cam_x": xs, "cam_y": z, "cam_z": z, "zoom": z + 1, "roll_deg": z}


def test_coverage_passes_when_the_far_plane_is_long_enough_and_names_the_failing_frames_when_not():
    # the far plane is the only one covering the whole frame; it slides by x * z_ref/z_far = x * 40/60
    ok = camera.coverage_test(_planes(W + 100), _track([0, 20, 60, 100]), (W, H), 40.0)
    assert ok["passed"] and ok["failing_frames"] == []
    short = camera.coverage_test(_planes(W + 40), _track([0, 20, 60, 100]), (W, H), 40.0)
    assert not short["passed"]
    bad = {b["frame"]: b for b in short["failing_frames"]}
    assert set(bad) == {3}, "only the frame whose slide runs off the canvas fails"
    assert bad[3]["uncovered_px"] > 0 and bad[3]["box"][2] == W - camera.COVERAGE_MARGIN_PX


def test_coverage_catches_a_hole_the_far_plane_has_not_filled():
    planes = _planes(W + 100)
    planes[0]["valid"][:, 70:90] = 0                                # a disocclusion nobody filled
    res = camera.coverage_test(planes, _track([0, 30]), (W, H), 40.0)
    assert not res["passed"] and res["failing_frames"][0]["frame"] == 0


def test_render_frame_composites_near_over_far_and_shows_parallax():
    planes = _planes(W + 100)
    rest, _ = camera.render_frame(planes, REST, (W, H), 40.0)
    assert tuple(rest[10, 5]) == (10, 10, 200) and tuple(rest[10, 100]) == (120, 90, 60)
    moved, alpha = camera.render_frame(planes, {**REST, "cam_x": 10.0}, (W, H), 40.0)
    assert (alpha == 255).all()
    red = np.flatnonzero((moved[10, :, 2] > 150) & (moved[10, :, 0] < 50))
    assert red.max() == pytest.approx(40 - 10 * 40 / 20 - 1, abs=1.5)     # the near plane (40 px wide) slid 20 px left


def test_end_to_end_pan_zero_failing_frames_and_framing_within_a_few_px(intake_done, proj_copy):
    from layered_engine.intake.shots import read_shots
    from layered_engine.layers import pan_plate

    pdir = proj_copy
    shot = next(s for s in read_shots(pdir)["shots"] if s["camera"]["move"] == "truck" and s["status"] == "accepted")
    pan_plate.make_pan_plate(pdir, shot["id"], segment=None, runner=_green)
    ramp = lambda bgr: np.tile(np.linspace(0, 1, bgr.shape[1], dtype=np.float32), (bgr.shape[0], 1))
    dp.make_depth_planes(pdir, shot["id"], planes=3, depth_runner=ramp, runner=_green)

    res = camera.run_camera_test(pdir, shot["id"])
    assert res["coverage"]["failing_frames"] == [] and res["coverage"]["frames"] == shot["end_f"] - shot["start_f"] + 1
    assert res["framing"]["max_error_px"] <= camera.FRAMING_TOL_PX and res["track_error_px"] <= camera.CAMERA_TOL_PX
    assert res["passed"] and res["folder"].endswith("camera_test_v001")
    assert (pdir / res["folder"] / "report.json").is_file()

    tl = json.loads((pdir / res["timeline"]).read_text())
    cam = tl["camera"]
    assert cam["projection"] == "pinhole" and cam["interpolation"] == "catmull-rom" and cam["move"] == "truck"
    assert cam["keys"][0]["f"] == 0 and cam["keys"][-1]["f"] == tl["total_frames"] - 1
    assert set(cam["keys"][0]) == {"f", "cam_x", "cam_y", "cam_z", "zoom", "roll_deg"}
    assert [t["id"] for t in tl["tracks"]] == ["bg_far", "bg_mid", "bg_near"] and tl["fps"] == 24


def test_end_to_end_with_only_the_pan_plate_and_without_any_plate(intake_done, proj_copy):
    from layered_engine.intake.shots import read_shots
    from layered_engine.layers import pan_plate

    pdir = proj_copy
    shot = next(s for s in read_shots(pdir)["shots"] if s["camera"]["move"] == "truck" and s["status"] == "accepted")
    with pytest.raises(UserError):
        camera.run_camera_test(pdir, shot["id"])
    pan_plate.make_pan_plate(pdir, shot["id"], segment=None, runner=_green)
    res = camera.run_camera_test(pdir, shot["id"])
    assert res["planes"] == ["bg"], res
    assert res["passed"], (res["coverage"]["failing_frames"][:3], res["framing"], res["track_error_px"])
