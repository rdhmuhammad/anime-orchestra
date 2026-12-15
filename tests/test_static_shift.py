"""Phase 1 done test (TASK-017): shift a character +-100 px over the clean plate, no halo, no leftover.

Ground truth: a known background, a figure with a soft edge, and assets built from them. Good assets must pass; a
plate that still holds part of the figure and a layer cut straight from the photo (old background in its edge) must
fail - otherwise a pass would mean nothing.
"""

import json

import cv2
import numpy as np
import pytest

from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate as cp
from layered_engine.layers import cutout, manifest as mf
from layered_engine.render import static_shift as ss

H, W = 300, 640


def _background():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = np.dstack([120 + 50 * np.sin(xx / 70), 170 + 30 * np.cos(yy / 50), 90 + 40 * xx / W])
    rng = np.random.default_rng(5)
    bg += cv2.GaussianBlur(rng.normal(0, 8, bg.shape).astype(np.float32), (0, 0), 2)
    return np.clip(bg, 0, 255)


def _figure_alpha(cx=320):
    """A head on a body, soft 3 px edge."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    body = np.clip((70 - np.hypot((xx - cx) / 0.8, (yy - 210))) / 3 + 0.5, 0, 1)
    head = np.clip((32 - np.hypot(xx - cx, yy - 100)) / 3 + 0.5, 0, 1)
    return np.maximum(body, head)


def _figure_colour():
    """Two-tone figure (red torso, blue head) so 'looks like the character' is a real colour set."""
    img = np.zeros((H, W, 3), np.float32)
    img[...] = (40, 40, 210)
    img[:150] = (200, 90, 30)
    return img


def _assets(decontaminate=True, cx=320):
    bg = _background()
    alpha = _figure_alpha(cx)
    colour = _figure_colour()
    photo = (alpha[..., None] * colour + (1 - alpha[..., None]) * bg).astype(np.uint8)
    layer = cutout.build_layer(photo, alpha, background=bg) if decontaminate else np.dstack(
        [photo, np.rint(cv2.GaussianBlur(alpha, (0, 0), 1) * 255).astype(np.uint8)])
    return bg.astype(np.uint8), layer, photo


# -- compositor ---------------------------------------------------------------------------------------------------

def test_shift_is_an_exact_translation_and_drops_what_leaves_the_frame():
    _, layer, _ = _assets()
    moved = ss.shift_layer(layer, 100, 0)
    assert (moved[:, 100:] == layer[:, :-100]).all() and moved[:, :100].max() == 0
    back = ss.shift_layer(moved, -100, 0)
    assert (back[:, :-100] == layer[:, :-100]).all() and back[:, -100:].max() == 0
    assert ss.shift_layer(layer, W + 5, 0).max() == 0


def test_composite_changes_nothing_outside_the_two_footprints_and_lands_solid_pixels_exactly():
    plate, layer, _ = _assets()
    moved = ss.shift_layer(layer, 100, 0)
    out = ss.composite(plate, [moved])
    touched = moved[..., 3] > 0
    assert (out[~touched] == plate[~touched]).all()
    solid = moved[..., 3] == 255
    assert (out[solid] == moved[..., :3][solid]).all()


# -- the measurements ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dx", [-100, 100])
def test_good_assets_pass_at_plus_and_minus_100(dx):
    plate, layer, _ = _assets()
    r = ss.measure_shift(plate, layer, [], dx, 0)
    assert r["leftover_px"] == 0 and r["median_lean"] <= 0.15 and r["passed"], r


@pytest.mark.parametrize("dx", [-100, 100])
def test_a_remnant_left_in_the_plate_is_found(dx):
    plate, layer, photo = _assets()
    bad = plate.copy()
    keep = layer[..., 3] > 200
    keep[:, 330:] = False                                    # the left half of the figure was not removed
    bad[keep] = photo[keep]
    r = ss.measure_shift(bad, layer, [], dx, 0)
    assert r["leftover_px"] > 300 and not r["passed"], r


def test_a_remnant_hidden_under_the_shifted_character_is_not_counted():
    """Only what shows counts: a remnant that the shifted figure covers is invisible in that composite."""
    plate, layer, photo = _assets()
    bad = plate.copy()
    keep = np.zeros(layer.shape[:2], bool)
    keep[190:230, 305:335] = layer[190:230, 305:335, 3] > 200               # a patch deep inside the body
    bad[keep] = photo[keep]
    assert ss.measure_shift(bad, layer, [], 3, 0)["leftover_px"] == 0         # still under the shifted figure
    assert ss.measure_shift(bad, layer, [], 100, 0)["leftover_px"] > 0        # now uncovered


def test_a_pale_hallucination_that_looks_like_the_background_is_not_a_remnant():
    """Plate texture that merely resembles clothing elsewhere in the frame must not fail a clean plate."""
    plate, layer, _ = _assets()
    ok = plate.copy()
    ok[190:230, 300:340] = plate[190:230, 20:60]             # another piece of the real background
    assert ss.measure_shift(ok, layer, [], 100, 0)["leftover_px"] == 0


def test_a_layer_cut_straight_from_the_photo_has_old_background_in_its_edge():
    """Green-ish background, red figure: the edge of an un-decontaminated layer leans to the old background."""
    plate, clean, _ = _assets()
    _, naive, _ = _assets(decontaminate=False)
    r_clean = ss.measure_shift(plate, clean, [], 100, 0)
    r_naive = ss.measure_shift(plate, naive, [], 100, 0)
    assert r_clean["median_lean"] < 0.2 < ss.LEAN_MEDIAN_MAX < r_naive["median_lean"]
    assert r_clean["passed"] and not r_naive["passed"]
    assert r_naive["halo_px"] > 0


def test_nothing_to_judge_is_not_a_halo():
    """Figure the same colour as its background: edges cannot show a fringe."""
    bg = np.full((H, W, 3), 128, np.uint8)
    alpha = _figure_alpha()
    layer = np.dstack([np.full((H, W, 3), 128, np.uint8), np.rint(alpha * 255).astype(np.uint8)])
    r = ss.measure_shift(bg, layer, [], 100, 0)
    assert r["judged_px"] < ss.MIN_JUDGED and r["passed"]


def test_vertical_and_off_frame_shifts_do_not_crash():
    plate, layer, _ = _assets()
    assert ss.measure_shift(plate, layer, [], 0, 100)["passed"]
    assert ss.measure_shift(plate, layer, [], 5000, 0)["edge_px"] > 0


# -- per shot -----------------------------------------------------------------------------------------------------

def _inpaint_runner(rgb, hole):
    """A stand-in for LaMa that really fills the hole (OpenCV Telea) so the plate is a plausible background."""
    return cv2.inpaint(rgb, (hole > 127).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)


def _shot(project):
    return next(s for s in read_shots(project)["shots"] if s.get("storyboard"))["id"]


def _prepare(project, runner):
    sid = _shot(project)
    cutout.cut_shot(project, sid)
    cp.make_plate(project, sid, runner=runner)
    mf.write_manifest(project, sid)
    return sid


def test_shot_report_is_written_versioned_and_logged(proj_copy, fake_model):
    sid = _prepare(proj_copy, _inpaint_runner)
    res = ss.run_shift_test(proj_copy, sid)
    folder = proj_copy / res["folder"]
    assert res["folder"].endswith("layers/shift_test_v001")
    report = json.loads((folder / "report.json").read_text())
    assert report["shifts"] == [[-100, 0], [100, 0]] and len(report["results"]) == 2
    for r in report["results"]:
        assert (folder / r["image"]).is_file() and (folder / r["zoom"]).is_file()
        zoom = cv2.imread(str(folder / r["zoom"]))
        full = cv2.imread(str(folder / r["image"]))
        assert zoom is not None and zoom.shape[0] >= 2 * 40                     # a 200 % crop, not the whole frame
        assert full.shape[:2] == cv2.imread(str(proj_copy / json.loads(
            (proj_copy / res["manifest"]).read_text())[0]["file"].replace("../", "shots/%s/layers/" % sid))).shape[:2]
    assert ss.run_shift_test(proj_copy, sid)["folder"].endswith("shift_test_v002")
    events = [json.loads(line)["event"] for line in (proj_copy / "history.jsonl").read_text().splitlines()]
    assert events.count("layers_shift_test") == 2


def test_a_plate_that_did_not_remove_anything_fails_the_shot_test(proj_copy, fake_model):
    sid = _prepare(proj_copy, lambda rgb, hole: rgb)                              # "inpainting" that returns the input
    res = ss.run_shift_test(proj_copy, sid, [(100, 0), (-100, 0)])
    assert not res["passed"] and any(r["leftover_px"] > 0 for r in res["results"])


def test_custom_shifts_are_used(proj_copy, fake_model):
    sid = _prepare(proj_copy, _inpaint_runner)
    res = ss.run_shift_test(proj_copy, sid, [(0, 50), (30, -20)])
    assert [(r["dx"], r["dy"]) for r in res["results"]] == [(0, 50), (30, -20)]


def test_missing_or_invalid_manifest_is_a_readable_error(proj_copy, fake_model, tmp_path):
    sid = _shot(proj_copy)
    with pytest.raises(UserError, match="lve manifest"):
        ss.run_shift_test(proj_copy, sid)
    _prepare(proj_copy, _inpaint_runner)
    bad = tmp_path / "layers_manifest.json"
    bad.write_text(json.dumps([{"id": "bg", "type": "background", "file": "nope.png"}]))
    with pytest.raises(UserError, match="not valid"):
        ss.run_shift_test(proj_copy, sid, manifest_file=bad)


def test_a_manifest_with_no_movable_layer_is_refused(proj_copy, fake_model):
    sid = _prepare(proj_copy, _inpaint_runner)
    path = ss.latest_manifest(proj_copy, sid)
    only_bg = [m for m in json.loads(path.read_text()) if m["type"] == "background"]
    alone = path.parent / "only_bg.json"
    alone.write_text(json.dumps(only_bg))
    with pytest.raises(UserError, match="no character or prop"):
        ss.run_shift_test(proj_copy, sid, manifest_file=alone)
