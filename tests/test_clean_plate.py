"""Clean plate (TASK-015): the hole behind the cutouts is filled, nothing else changes, no remnants are left.

Most tests use a stand-in for LaMa so they need no weights. The ground-truth test at the end runs the real model and is
skipped when the weights are absent (point LVE_LAMA_MODEL at lama_fp32.onnx, or keep them in workspace-dev/).
"""

import hashlib
import io
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate as cp
from layered_engine.layers import cutout

GREEN = np.array([60, 200, 60], np.uint8)


def _fill_green(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = GREEN[::-1]                      # rgb order in, rgb order out
    return out


def _layer(h, w, box, alpha=255):
    x, y, bw, bh = box
    layer = np.zeros((h, w, 4), np.uint8)
    layer[y:y + bh, x:x + bw] = (30, 30, 200, alpha)
    return layer


def test_hole_covers_every_visible_pixel_and_grows_by_the_dilation():
    layer = _layer(200, 300, (100, 60, 40, 80))
    layer[60:140, 90:100, 3] = 6                       # a faint soft edge, alpha 6/255 = 0.024
    hole = cp.hole_from_layers([layer], dilate=6)
    assert (hole[layer[..., 3] > 0] == 255).all()      # soft edge pixels included
    assert hole[100, 100 + 40 + 5] == 255 and hole[100, 100 + 40 + 9] == 0
    assert cp.hole_from_layers([layer], dilate=0).sum() < hole.sum()


def test_nothing_to_remove_is_an_error():
    with pytest.raises(UserError):
        cp.hole_from_layers([])


def test_clusters_group_close_holes_and_separate_far_ones():
    hole = np.zeros((300, 1000), np.uint8)
    hole[100:150, 100:130] = 255
    hole[100:150, 150:180] = 255                       # 20 px away: same group
    hole[100:150, 800:830] = 255                       # far away: its own
    boxes = cp.clusters(hole)
    assert len(boxes) == 2 and boxes[0][0] == 100 and boxes[0][2] == 80


def test_only_the_hole_changes_and_it_is_filled():
    bgr = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    hole = np.zeros((240, 320), np.uint8)
    hole[80:160, 120:200] = 255
    plate, info = cp.inpaint(bgr, hole, _fill_green)
    assert (plate[hole == 0] == bgr[hole == 0]).all()                       # byte-identical outside
    inner = cv2.erode(hole, np.ones((9, 9), np.uint8)) > 0
    assert (plate[inner] == GREEN).all()                                    # filled inside
    assert len(info) == 1 and info[0]["hole_in_crop_pct"] > 0


def test_feather_is_inside_the_hole_not_outside():
    bgr = np.full((240, 320, 3), 100, np.uint8)
    hole = np.zeros((240, 320), np.uint8)
    hole[80:160, 120:200] = 255
    plate, _ = cp.inpaint(bgr, hole, _fill_green)
    edge_in = plate[120, 120:124].astype(int)                               # hole's left edge, inside
    assert (edge_in[0] != GREEN).any()                                      # still mostly source at the very edge
    assert (plate[120, 119] == 100).all()                                   # outside pixel untouched


def test_window_slides_inside_the_frame_instead_of_mirroring_it():
    cx, cy, side = cp._square_window((1000, 300, 150, 80), 1200, 675)
    assert side <= 675 and cx - side // 2 >= 0 and cx + (side - side // 2) <= 1200
    assert cy - side // 2 >= 0 and cy + (side - side // 2) <= 675


def test_a_mirrored_copy_of_the_subject_is_masked_too():
    """Regression: padding mirrored the image but not the mask, so the model saw a copy of the removed subject as real
    background and continued it (dark legs left in the plate)."""
    bgr = np.full((200, 300, 3), 120, np.uint8)
    bgr[10:200, 90:210] = (0, 0, 255)                  # subject touching the bottom edge, nearly the frame height
    hole = np.zeros((200, 300), np.uint8)
    hole[10:200, 90:210] = 255
    hole = cp.grow(hole, cp.DILATE_PX)                                       # as the pipeline builds it
    seen = {}

    def spy(rgb, mask):
        seen["rgb"], seen["mask"] = rgb, mask
        return rgb

    cp.inpaint(bgr, hole, spy)
    red = (seen["rgb"][..., 0] > 200) & (seen["rgb"][..., 2] < 60)           # rgb order: red channel first
    assert red.any() and not (red & (seen["mask"] < 128)).any()              # every red pixel, mirrored or not, is masked


def test_overlay_rectangles_are_part_of_the_hole_only_while_active():
    masks = [{"id": "m1", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "frames": [10, 20], "label": "logo"}]
    assert cp.overlay_hole(masks, 5, 400, 200) is None
    on = cp.overlay_hole(masks, 15, 400, 200)
    assert on[40, 60] == 255 and on[150, 300] == 0


# -- per shot ----------------------------------------------------------------------------------------------------

def _first_shot(project):
    return next(s for s in read_shots(project)["shots"] if s.get("storyboard"))


def test_plate_without_cutouts_says_what_to_do_first(proj_copy):
    with pytest.raises(UserError, match="lve cutout"):
        cp.make_plate(proj_copy, _first_shot(proj_copy)["id"], runner=_fill_green)


def test_make_plate_writes_versioned_files_and_history(proj_copy, fake_model):
    sid = _first_shot(proj_copy)["id"]
    cutout.cut_shot(proj_copy, sid)
    first = cp.make_plate(proj_copy, sid, runner=_fill_green)
    folder = proj_copy / first["folder"]
    assert first["folder"].endswith("layers/plate_v001")
    assert {p.name for p in folder.iterdir()} == {"bg_plate.png", "hole_mask.png", "plate.json"}
    plate = cv2.imread(str(folder / "bg_plate.png"))
    source = cv2.imread(str(proj_copy / first["source"]))
    hole = cv2.imread(str(folder / "hole_mask.png"), 0)
    assert plate.shape == source.shape and (plate[hole == 0] == source[hole == 0]).all()
    char = cv2.imread(str(proj_copy / json.loads((folder.parent / "v001" / "cutout.json").read_text())["characters"][0]["file"]),
                      cv2.IMREAD_UNCHANGED)
    assert (hole[char[..., 3] > 5] == 255).all()                            # nothing of the character is outside the hole
    second = cp.make_plate(proj_copy, sid, runner=_fill_green)
    assert second["folder"].endswith("plate_v002") and (folder / "bg_plate.png").is_file()
    events = [json.loads(line)["event"] for line in (proj_copy / "history.jsonl").read_text().splitlines()]
    assert events.count("layers_plate") == 2
    assert cp.latest_plate(proj_copy, sid) == proj_copy / second["folder"] / "bg_plate.png"


def test_overlay_masks_of_the_project_are_filled_too(proj_copy, fake_model):
    from layered_engine.project import load_project, save_project

    sid = _first_shot(proj_copy)["id"]
    cutout.cut_shot(proj_copy, sid)
    proj = load_project(proj_copy)
    proj["overlay_masks"] = [{"id": "m1", "x": 0.0, "y": 0.0, "w": 0.1, "h": 0.1, "frames": None, "label": "logo"}]
    save_project(proj_copy, proj)
    res = cp.make_plate(proj_copy, sid, runner=_fill_green)
    hole = cv2.imread(str(proj_copy / res["folder"] / "hole_mask.png"), 0)
    assert res["overlay_masks_filled"] == 1 and hole[5, 5] == 255
    assert cp.make_plate(proj_copy, sid, use_overlays=False, runner=_fill_green)["overlay_masks_filled"] == 0


def test_the_next_cutout_uses_the_plate_for_decontamination(proj_copy, fake_model):
    sid = _first_shot(proj_copy)["id"]
    cutout.cut_shot(proj_copy, sid)
    cp.make_plate(proj_copy, sid, runner=_fill_green)
    assert cutout.cut_shot(proj_copy, sid)["decontaminated_with"] == "clean_plate"


def test_a_cutout_that_found_nothing_cannot_make_a_plate(proj_copy, monkeypatch):
    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", lambda bgr, _s: np.zeros(bgr.shape[:2], np.float32))
    sid = _first_shot(proj_copy)["id"]
    cutout.cut_shot(proj_copy, sid)
    with pytest.raises(UserError, match="nothing to remove"):
        cp.make_plate(proj_copy, sid, runner=_fill_green)


def test_oversized_hole_warns(proj_copy, monkeypatch):
    sid = _first_shot(proj_copy)["id"]
    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", lambda bgr, _s: np.ones(bgr.shape[:2], np.float32))
    frame = cv2.imread(str(proj_copy / _first_shot(proj_copy)["storyboard"][0]["file"]))
    fh, fw = frame.shape[:2]
    cutout.cut_shot(proj_copy, sid, boxes=[(fw // 8, fh // 8, fw * 3 // 4, fh * 3 // 4)])
    res = cp.make_plate(proj_copy, sid, runner=_fill_green)
    assert res["clusters"][0]["hole_in_crop_pct"] > cp.BIG_HOLE_PCT
    assert any("weak fill" in w for w in res["warnings"])


def test_only_the_chosen_characters_are_removed(proj_copy, monkeypatch):
    sid = _first_shot(proj_copy)["id"]
    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", lambda crop, _s: np.ones(crop.shape[:2], np.float32))
    frame = cv2.imread(str(proj_copy / _first_shot(proj_copy)["storyboard"][0]["file"]))
    fh, fw = frame.shape[:2]
    cutout.cut_shot(proj_copy, sid, boxes=[(10, 10, 40, 40), (fw - 90, fh - 90, 40, 40)])
    res = cp.make_plate(proj_copy, sid, only=["char_02"], runner=_fill_green, use_overlays=False)
    hole = cv2.imread(str(proj_copy / res["folder"] / "hole_mask.png"), 0)
    assert res["removed"] == ["char_02"] and hole[30, 30] == 0 and hole[fh - 70, fw - 70] == 255
    with pytest.raises(UserError, match="char_09"):
        cp.make_plate(proj_copy, sid, only=["char_09"], runner=_fill_green)


# -- model download ----------------------------------------------------------------------------------------------

def _no_workspace_models(monkeypatch, tmp_path):
    monkeypatch.setattr(cp, "model_path", lambda: tmp_path / "lama" / "lama_fp32.onnx")


def test_existing_weights_are_not_downloaded_again(monkeypatch, tmp_path):
    _no_workspace_models(monkeypatch, tmp_path)
    (tmp_path / "lama").mkdir()
    (tmp_path / "lama" / "lama_fp32.onnx").write_bytes(b"x")
    monkeypatch.setattr(cp.urllib.request, "urlopen", lambda *a, **k: pytest.fail("must not download"))
    assert cp.ensure_model(lambda *_: None).is_file()


def test_download_retries_checks_the_hash_and_leaves_no_partial_file(monkeypatch, tmp_path):
    _no_workspace_models(monkeypatch, tmp_path)
    payload = b"fake weights"
    calls = []

    def flaky(url, timeout=0):
        calls.append(url)
        if len(calls) < 3:
            raise OSError("connection reset")
        return io.BytesIO(payload)

    monkeypatch.setattr(cp.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(cp, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
    path = cp.ensure_model(lambda *_: None)
    assert len(calls) == 3 and path.read_bytes() == payload and not list(path.parent.glob("*.part"))


def test_a_corrupt_download_is_rejected(monkeypatch, tmp_path):
    _no_workspace_models(monkeypatch, tmp_path)
    monkeypatch.setattr(cp.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the model"))
    with pytest.raises(UserError, match="could not download"):
        cp.ensure_model(lambda *_: None)
    assert not (tmp_path / "lama" / "lama_fp32.onnx").exists() and not list((tmp_path / "lama").glob("*.part"))


# -- the real model ----------------------------------------------------------------------------------------------

def _weights() -> Path | None:
    candidates = [os.environ.get("LVE_LAMA_MODEL"),
                  Path(__file__).resolve().parents[1] / "workspace-dev/AnimeEngine/models/lama/lama_fp32.onnx"]
    return next((Path(c) for c in candidates if c and Path(c).is_file()), None)


@pytest.mark.skipif(_weights() is None, reason="LaMa weights not available (set LVE_LAMA_MODEL)")
def test_real_lama_leaves_no_remnant_of_the_character(monkeypatch):
    """Ground truth: smooth, lightly textured background with a red 'character' on it. After filling there is no red
    left in or around the hole, nothing outside the hole changed, and the fill resembles the real background."""
    monkeypatch.setattr(cp, "model_path", lambda: _weights())
    h, w = 400, 600
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    truth = np.dstack([160 + 40 * xx / w, 140 + 50 * yy / h, 90 + 30 * np.sin(xx / 60)]).astype(np.float32)
    truth += cv2.GaussianBlur(np.random.default_rng(3).normal(0, 6, truth.shape).astype(np.float32), (0, 0), 3)
    truth = np.clip(truth, 0, 255)
    alpha = np.clip((90 - np.hypot(xx - 300, yy - 200)) / 4 + 0.5, 0, 1)[..., None]
    photo = (alpha * np.array([30, 30, 220], np.float32) + (1 - alpha) * truth).astype(np.uint8)
    layer = np.dstack([photo, (alpha[..., 0] * 255).astype(np.uint8)])
    hole = cp.hole_from_layers([layer])
    plate, _ = cp.inpaint(photo, hole)
    assert (plate[hole == 0] == photo[hole == 0]).all()
    region = cv2.dilate(hole, np.ones((41, 41), np.uint8)) > 0
    p = plate.astype(int)
    redlike = (p[..., 2] > 150) & (p[..., 2] - p[..., 1] > 60)
    assert not (redlike & region).any()                                      # no remnant, no red fringe
    assert np.abs(plate.astype(np.float32) - truth)[hole > 0].mean() < 18   # plausible continuation of the background
