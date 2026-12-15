"""Cutout layer (TASK-014): soft straight alpha, colour decontamination, one layer per character.

The model is replaced by a known alpha so these tests need no weights; what they check is everything after it.
Ground truth: a flat red subject F with a soft 4 px edge a_true, composited over a textured green background B.
"""

import json

import cv2
import numpy as np
import pytest

from layered_engine.intake.shots import read_shots
from layered_engine.layers import cutout

H, W = 240, 400
RED = np.array([40, 40, 220], np.float32)          # BGR


def _background(seed=1):
    rng = np.random.default_rng(seed)
    base = np.zeros((H, W, 3), np.float32)
    base[...] = (70, 190, 60)                       # green
    base += cv2.GaussianBlur(rng.normal(0, 14, (H, W, 3)).astype(np.float32), (0, 0), 2)
    return np.clip(base, 0, 255)


def _soft_disc(cx, cy, r, soft=4.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    return np.clip((r - d) / soft + 0.5, 0, 1).astype(np.float32)


def _scene(*discs):
    bg = _background()
    alpha = np.zeros((H, W), np.float32)
    for d in discs:
        alpha = np.maximum(alpha, _soft_disc(*d))
    photo = alpha[..., None] * RED + (1 - alpha[..., None]) * bg
    return photo.astype(np.uint8), alpha, bg


def _over(layer_bgra, other):
    a = layer_bgra[..., 3:4].astype(np.float32) / 255
    return a * layer_bgra[..., :3].astype(np.float32) + (1 - a) * other


def _edge_band(alpha):
    return (alpha > 0.05) & (alpha < 0.95)


def test_alpha_is_soft_and_only_the_alpha_channel_is_blurred():
    photo, alpha, _ = _scene((200, 120, 60))
    layer = cutout.build_layer(photo, alpha)
    assert layer.shape == (H, W, 4) and layer.dtype == np.uint8
    levels = np.unique(layer[..., 3])
    assert len(levels) > 20                                       # anti-aliased, not a binary threshold
    core = alpha > 0.999
    inner = cv2.erode(core.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert (layer[..., 3][inner] == 255).all()
    assert np.abs(layer[..., :3].astype(int)[inner] - photo.astype(int)[inner]).max() <= 1   # colours untouched


def test_decontamination_removes_the_background_from_edge_colours():
    photo, alpha, bg = _scene((200, 120, 60))
    band = _edge_band(alpha) & (alpha > cutout.FLOOR)
    with_plate = cutout.build_layer(photo, alpha, background=bg)
    estimated = cutout.build_layer(photo, alpha)
    raw_err = np.abs(photo.astype(np.float32)[band] - RED).mean()
    plate_err = np.abs(with_plate[..., :3].astype(np.float32)[band] - RED).mean()
    est_err = np.abs(estimated[..., :3].astype(np.float32)[band] - RED).mean()
    assert raw_err > 40                                            # the edge really is contaminated
    assert plate_err < 6 and plate_err < raw_err / 6               # the spec formula with the clean plate
    assert est_err < raw_err / 3                                   # a rough background estimate still helps a lot


def test_no_halo_when_placed_over_another_background():
    """The point of the whole exercise: no green fringe and no ring outside the subject on a new background."""
    photo, alpha, bg = _scene((200, 120, 60))
    layer = cutout.build_layer(photo, alpha, background=bg)
    for other_color in ((0, 0, 0), (255, 255, 255), (200, 80, 200)):
        other = np.full((H, W, 3), other_color, np.float32)
        truth = alpha[..., None] * RED + (1 - alpha[..., None]) * other
        err = np.abs(_over(layer, other) - truth).max(axis=2)
        halo = _edge_band(alpha) | (cv2.dilate((alpha > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
        assert err[halo].mean() < 7, other_color
        # nothing leaks far outside the subject
        outside = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
        assert err[outside].max() < 1


def test_the_ghost_ring_of_a_blurred_alpha_is_not_painted_with_the_old_background():
    """A model with a hard edge: blurring alpha grows it over pure-background pixels; they must take subject colour."""
    bg = _background()
    alpha = _soft_disc(200, 120, 60, soft=0.6)
    photo = (alpha[..., None] * RED + (1 - alpha[..., None]) * bg).astype(np.uint8)
    layer = cutout.build_layer(photo, alpha, background=bg)
    ring = (layer[..., 3] > 25) & (alpha < 0.01)
    assert ring.sum() > 50
    other = np.zeros((H, W, 3), np.float32)
    shown = _over(layer, other)[ring]
    expected_red = layer[..., 3].astype(np.float32)[ring][:, None] / 255 * RED
    assert np.abs(shown - expected_red).max() < 25               # red at partial alpha, not a green ring


def test_transparent_pixels_keep_the_subject_colour_not_black():
    photo, alpha, _ = _scene((200, 120, 60))
    layer = cutout.build_layer(photo, alpha)
    far = alpha == 0
    near = far & (cv2.dilate((alpha > 0).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    colour = layer[..., :3].astype(np.float32)[near]
    assert np.abs(colour - RED).mean() < 25                        # so scaling/shifting never pulls in black


def test_split_into_characters_left_to_right_keeps_close_pieces_together():
    _, alpha, _ = _scene((300, 120, 40), (80, 120, 40), (118, 120, 14))    # far disc, left disc + close small one
    found = cutout.split_characters(alpha)
    assert len(found) == 2
    assert found[0][1][0] < found[1][1][0]                          # left to right
    assert found[0][1][2] >= 80                                     # left character includes its close neighbour


def test_specks_are_not_characters():
    _, alpha, _ = _scene((200, 120, 3))
    assert cutout.split_characters(alpha) == []


def test_cut_frame_returns_one_straight_alpha_layer_per_character():
    photo, alpha, _ = _scene((300, 120, 40), (80, 120, 40))
    found = cutout.cut_frame(photo, None, alpha=alpha)
    assert [c["bbox"][0] < 200 for c in found] == [True, False]
    for c in found:
        assert c["layer"].shape == (H, W, 4)                         # full resolution canvas
        assert 5 < c["area_pct"] < 20
    left, right = found[0]["layer"][..., 3], found[1]["layer"][..., 3]
    assert left[:, 200:].max() == 0 and right[:, :200].max() == 0   # each layer holds only its own character


def test_cut_shot_writes_versioned_png_manifest_and_history(proj_copy, fake_model):
    shot = next(s for s in read_shots(proj_copy)["shots"] if s.get("storyboard"))
    first = cutout.cut_shot(proj_copy, shot["id"])
    assert first["folder"].endswith("layers/v001") and len(first["characters"]) == 1
    png = proj_copy / first["characters"][0]["file"]
    img = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    assert img.ndim == 3 and img.shape[2] == 4 and img.dtype == np.uint8
    sb = cv2.imread(str(proj_copy / shot["storyboard"][0]["file"]))
    assert img.shape[:2] == sb.shape[:2]
    record = json.loads((proj_copy / first["folder"] / "cutout.json").read_text())
    assert record["decontaminated_with"] == "estimated_background" and record["warnings"] == []
    second = cutout.cut_shot(proj_copy, shot["id"])                  # a redo never overwrites an earlier version
    assert second["folder"].endswith("layers/v002") and png.is_file()
    events = [json.loads(line) for line in (proj_copy / "history.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events].count("layers_cutout") == 2


def test_cut_shot_uses_the_clean_plate_when_there_is_one(proj_copy, fake_model):
    shot = next(s for s in read_shots(proj_copy)["shots"] if s.get("storyboard"))
    sb = cv2.imread(str(proj_copy / shot["storyboard"][0]["file"]))
    plate = proj_copy / "shots" / shot["id"] / "layers" / "plate_v001" / "bg_plate.png"
    plate.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(plate), sb)
    assert cutout.cut_shot(proj_copy, shot["id"])["decontaminated_with"] == "clean_plate"


def test_nothing_found_is_reported_not_silent(proj_copy, monkeypatch):
    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", lambda bgr, _s: np.zeros(bgr.shape[:2], np.float32))
    shot = next(s for s in read_shots(proj_copy)["shots"] if s.get("storyboard"))
    res = cutout.cut_shot(proj_copy, shot["id"])
    assert res["characters"] == [] and "--box" in res["warnings"][0]


def test_rejected_shot_needs_an_override_first(proj_copy, fake_model):
    from layered_engine.errors import UserError

    doc = read_shots(proj_copy)
    rejected = next((s for s in doc["shots"] if s["status"] == "rejected"), None)
    if rejected is None:
        pytest.skip("the synthetic clip has no rejected shot")
    with pytest.raises(UserError, match="override"):
        cutout.cut_shot(proj_copy, rejected["id"])


def test_unknown_model_name_is_a_readable_error():
    from layered_engine.errors import UserError

    with pytest.raises(UserError, match="unknown cutout model"):
        cutout.get_session("nope")


def test_a_box_cuts_a_figure_the_whole_frame_pass_misses():
    """Small/distant figures: the model sees them only when the crop is mostly the figure."""
    photo, alpha, _ = _scene((300, 120, 40), (80, 120, 14))
    calls = []

    def fake(bgr, _session):                 # a model that only notices a figure filling most of its input
        calls.append(bgr.shape[:2])
        full = bgr.shape[:2] == (H, W)
        return np.zeros(bgr.shape[:2], np.float32) if full else alpha[100:140, 60:100][: bgr.shape[0], : bgr.shape[1]]

    import layered_engine.layers.cutout as c
    orig = c.predict_alpha
    c.predict_alpha = fake
    try:
        assert c.cut_frame(photo, None) == []                                       # whole frame: nothing found
        found = c.cut_frame(photo, None, boxes=[(60, 100, 40, 40)])
    finally:
        c.predict_alpha = orig
    assert len(found) == 1 and found[0]["box"] == [60, 100, 40, 40]
    assert found[0]["layer"].shape == (H, W, 4)                                      # still on the full canvas
    assert found[0]["layer"][..., 3][:, 120:].max() == 0                             # nothing outside the box
    assert (40 < found[0]["bbox"][0] + found[0]["bbox"][2] / 2 < 100)


def test_boxes_become_one_character_each_left_to_right(proj_copy, monkeypatch):
    shot = next(s for s in read_shots(proj_copy)["shots"] if s.get("storyboard"))
    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", lambda crop, _s: np.ones(crop.shape[:2], np.float32))
    res = cutout.cut_shot(proj_copy, shot["id"], boxes=[(200, 40, 60, 80), (20, 40, 60, 80)])
    assert [c["box"] for c in res["characters"]] == [[20, 40, 60, 80], [200, 40, 60, 80]]
    assert res["boxes"] == [[200, 40, 60, 80], [20, 40, 60, 80]]                   # as given


def test_a_box_outside_the_frame_is_a_readable_error():
    from layered_engine.errors import UserError

    photo, _, _ = _scene((200, 120, 40))
    with pytest.raises(UserError, match="outside"):
        cutout.predict_alpha_in_box(photo, None, (W + 50, 10, 30, 30))
