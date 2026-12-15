"""layers_manifest.json (TASK-016): every documented type validates, v1 manifests stay valid, bad ones say why."""

import copy
import json

import cv2
import numpy as np
import pytest

from layered_engine.contracts import ContractError, check, validate_layers_manifest
from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate as cp
from layered_engine.layers import cutout, manifest as mf

V1 = [
    {"id": "bg", "type": "background", "file": "bg.png"},
    {"id": "char_a_torso", "type": "character_part", "file": "char_a/torso.png", "z_index": 10, "pivot_xy": [200, 300],
     "parent_id": None, "bounds": [150, 100, 120, 260]},
    {"id": "lamp", "type": "prop_2d", "file": "lamp.png", "z_index": 5},
    {"id": "fog", "type": "fg_overlay", "file": "fog.png", "z_index": 90},
]

V2 = V1 + [
    {"id": "bg_far", "type": "background_plane", "file": "planes/bg_far.png", "depth_z": 60.0,
     "canvas_offset": [-320, -40], "valid_alpha": "planes/bg_far_valid.png"},
    {"id": "road", "type": "ground_card", "file": "planes/road.png", "depth_z": 8.0, "tilt_deg": 72},
    {"id": "char_a_hair_side_l", "type": "secondary", "parent_id": "char_a_torso", "file": "char_a/hair_side_l.png",
     "pivot_xy": [412, 188], "z_index": 31, "mesh": {"kind": "rope", "segments": 24},
     "chain": {"nodes": [[412, 188], [408, 230], [401, 272], [396, 315], [394, 352]], "stiffness": 0.35, "damping": 0.12,
               "inertia": 0.8, "max_bend_deg": 35, "wind_scale": 0.2, "colliders": []}},
    {"id": "char_a_mouth", "type": "sprite_swap", "parent_id": "char_a_torso", "pivot_xy": [402, 262], "z_index": 40,
     "default": "closed", "variants": {"closed": {"file": "char_a/mouth/closed.png"},
                                       "mid": {"file": "char_a/mouth/mid.png"}}},
]


def problems(m):
    return validate_layers_manifest(m)


def test_a_v1_manifest_is_valid():
    assert problems(V1) == []


def test_every_documented_type_validates():
    assert problems(V2) == []
    assert {layer["type"] for layer in V2} == {"background", "character_part", "prop_2d", "fg_overlay",
                                               "background_plane", "ground_card", "secondary", "sprite_swap"}


def test_unknown_extra_fields_are_allowed_so_newer_writers_do_not_break_older_readers():
    m = copy.deepcopy(V1)
    m[1]["note_from_the_future"] = {"anything": 1}
    assert problems(m) == []


@pytest.mark.parametrize("mutate, expect", [
    (lambda m: m[1].update(id="bg"), "duplicate id"),
    (lambda m: m[1].update(id="Char A"), "id must be"),
    (lambda m: m[1].update(type="sticker"), "type must be one of"),
    (lambda m: m[1].pop("file"), "missing file"),
    (lambda m: m[1].update(file="C:/x/torso.png"), "relative path"),
    (lambda m: m[1].update(file="/etc/torso.png"), "relative path"),
    (lambda m: m[1].pop("z_index"), "integer z_index"),
    (lambda m: m[1].update(z_index=1.5), "integer"),
    (lambda m: m[1].pop("pivot_xy"), "pivot_xy"),
    (lambda m: m[1].update(pivot_xy=[1, 2, 3]), "pivot_xy"),
    (lambda m: m[1].update(bounds=[0, 0, 0, 10]), "bounds"),
    (lambda m: m[1].update(bounds=[0, 0, 10]), "bounds"),
    (lambda m: m[1].update(canvas_offset=[1]), "canvas_offset"),
    (lambda m: m[1].update(parent_id="ghost"), "not a layer"),
    (lambda m: m.pop(0), "no background"),
])
def test_v1_problems_are_named(mutate, expect):
    m = copy.deepcopy(V1)
    mutate(m)
    found = problems(m)
    assert found and any(expect in p for p in found), found


@pytest.mark.parametrize("index, mutate, expect", [
    (4, lambda m: m.pop("depth_z"), "depth_z"),
    (4, lambda m: m.update(depth_z=0), "depth_z"),
    (4, lambda m: m.pop("canvas_offset"), "canvas_offset"),
    (5, lambda m: m.pop("tilt_deg"), "tilt_deg"),
    (5, lambda m: m.pop("depth_z"), "depth_z"),
    (6, lambda m: m.pop("chain"), "chain"),
    (6, lambda m: m.pop("mesh"), "mesh"),
    (6, lambda m: m.update(mesh={"kind": "net", "segments": 4}), "mesh"),
    (6, lambda m: m.update(mesh={"kind": "rope", "segments": 0}), "mesh"),
    (6, lambda m: m["chain"].update(nodes=[[1, 2]]), "nodes"),
    (6, lambda m: m["chain"].update(stiffness=1.5), "stiffness"),
    (6, lambda m: m["chain"].update(max_bend_deg=0), "max_bend_deg"),
    (6, lambda m: m["chain"].update(wind_scale=-1), "wind_scale"),
    (6, lambda m: m["chain"].pop("colliders"), "colliders"),
    (6, lambda m: m.pop("parent_id"), "parent_id"),
    (7, lambda m: m.update(default="open"), "default"),
    (7, lambda m: m.update(variants={}), "variants"),
    (7, lambda m: m["variants"]["mid"].pop("file"), "variants"),
    (7, lambda m: m.pop("parent_id"), "parent_id"),
])
def test_v2_problems_are_named(index, mutate, expect):
    m = copy.deepcopy(V2)
    mutate(m[index])
    found = problems(m)
    assert found and any(expect in p for p in found), found


def test_parent_loops_are_caught():
    m = copy.deepcopy(V1)
    m[1]["parent_id"] = "lamp"
    m[2].update(type="character_part", pivot_xy=[1, 1], parent_id="char_a_torso")
    assert any("loops" in p for p in problems(m))


def test_empty_or_wrong_shape_is_rejected():
    assert problems([]) and problems({"id": "bg"}) and problems(["bg"])
    with pytest.raises(ContractError):
        check(problems([]))


# -- the files themselves ----------------------------------------------------------------------------------------

def _png(path, w, h, color, alpha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 4 if alpha is not None else 3), np.uint8)
    img[..., :3] = color
    if alpha is not None:
        img[..., 3] = alpha
    cv2.imwrite(str(path), img)


def _files(tmp_path, hole_covers=True):
    _png(tmp_path / "plate" / "bg_plate.png", 200, 100, (90, 90, 90))
    hole = np.zeros((100, 200), np.uint8)
    hole[20:80, 50:120 if hole_covers else 90] = 255
    cv2.imwrite(str(tmp_path / "plate" / "hole_mask.png"), hole)
    alpha = np.zeros((100, 200), np.uint8)
    alpha[30:70, 60:110] = 255
    _png(tmp_path / "chars" / "char_01.png", 200, 100, (10, 10, 200), alpha)
    return [{"id": "bg", "type": "background", "file": "plate/bg_plate.png"},
            {"id": "char_01", "type": "character_part", "file": "chars/char_01.png", "z_index": 10, "pivot_xy": [85, 70],
             "parent_id": None, "bounds": [60, 30, 50, 40]}]


def test_real_files_validate(tmp_path):
    assert validate_layers_manifest(_files(tmp_path), tmp_path) == []


def test_missing_and_non_png_files_are_named(tmp_path):
    m = _files(tmp_path)
    m[1]["file"] = "chars/missing.png"
    assert any("does not exist" in p for p in validate_layers_manifest(m, tmp_path))
    (tmp_path / "chars" / "x.jpg").write_bytes(b"x")
    m[1]["file"] = "chars/x.jpg"
    assert any("must be a PNG" in p for p in validate_layers_manifest(m, tmp_path))


def test_a_cutout_without_alpha_is_rejected(tmp_path):
    m = _files(tmp_path)
    _png(tmp_path / "chars" / "char_01.png", 200, 100, (10, 10, 200))                # no alpha channel
    assert any("RGBA" in p for p in validate_layers_manifest(m, tmp_path))


def test_bounds_must_fit_the_image(tmp_path):
    m = _files(tmp_path)
    m[1]["bounds"] = [180, 30, 50, 40]
    assert any("outside" in p for p in validate_layers_manifest(m, tmp_path))


def test_a_character_the_plate_did_not_remove_is_a_hard_failure(tmp_path):
    m = _files(tmp_path, hole_covers=False)                                            # hole stops at x=90, body to x=110
    found = validate_layers_manifest(m, tmp_path)
    assert any("baked into" in p and "char_01" in p for p in found), found


# -- built from a real shot ---------------------------------------------------------------------------------------

def _fill(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = (60, 200, 60)
    return out


def _shot(project):
    return next(s for s in read_shots(project)["shots"] if s.get("storyboard"))["id"]


def _two_characters(project, monkeypatch):
    monkeypatch.setattr(cutout, "get_session", lambda *a, **k: None)
    monkeypatch.setattr(cutout, "predict_alpha", lambda crop, _s: np.ones(crop.shape[:2], np.float32))
    sid = _shot(project)
    frame = cv2.imread(str(project / read_shots(project)["shots"][0]["storyboard"][0]["file"]))
    fh, fw = frame.shape[:2]
    cutout.cut_shot(project, sid, boxes=[(10, 10, 40, 40), (fw - 90, fh - 90, 40, 40)])
    return sid


def test_manifest_is_built_validated_and_versioned(proj_copy, fake_model):
    sid = _shot(proj_copy)
    cutout.cut_shot(proj_copy, sid)
    cp.make_plate(proj_copy, sid, runner=_fill)
    res = mf.write_manifest(proj_copy, sid)
    path = proj_copy / res["file"]
    assert res["file"].endswith("layers/manifest_v001/layers_manifest.json")
    written = json.loads(path.read_text())
    assert [layer["type"] for layer in written] == ["background", "character_part"]
    assert written[0]["file"] == "../plate_v001/bg_plate.png" and written[1]["file"] == "../v001/char_01.png"
    assert written[1]["pivot_xy"][1] == written[1]["bounds"][1] + written[1]["bounds"][3]       # feet
    assert mf.check_file(path) == []
    assert mf.write_manifest(proj_copy, sid)["file"].endswith("manifest_v002/layers_manifest.json") and path.is_file()
    events = [json.loads(line)["event"] for line in (proj_copy / "history.jsonl").read_text().splitlines()]
    assert events.count("layers_manifest") == 2


def test_tampering_with_the_plate_hole_is_caught_by_the_check(proj_copy, fake_model):
    sid = _shot(proj_copy)
    cutout.cut_shot(proj_copy, sid)
    cp.make_plate(proj_copy, sid, runner=_fill)
    path = proj_copy / mf.write_manifest(proj_copy, sid)["file"]
    hole = path.parent.parent / "plate_v001" / "hole_mask.png"
    cv2.imwrite(str(hole), np.zeros_like(cv2.imread(str(hole), 0)))
    assert any("baked into" in p for p in mf.check_file(path))


def test_missing_steps_say_what_to_run(proj_copy, fake_model):
    sid = _shot(proj_copy)
    with pytest.raises(UserError, match="lve cutout"):
        mf.write_manifest(proj_copy, sid)
    cutout.cut_shot(proj_copy, sid)
    with pytest.raises(UserError, match="lve plate"):
        mf.write_manifest(proj_copy, sid)


def test_a_character_still_in_the_plate_cannot_go_in_the_manifest(proj_copy, monkeypatch):
    sid = _two_characters(proj_copy, monkeypatch)
    cp.make_plate(proj_copy, sid, only=["char_02"], runner=_fill, use_overlays=False)
    with pytest.raises(UserError, match="char_01 is still part of the clean plate"):
        mf.write_manifest(proj_copy, sid)
    res = mf.write_manifest(proj_copy, sid, only=["char_02"])
    assert [layer["id"] for layer in res["layers"]] == ["bg", "char_02"]
    assert not list((proj_copy / "shots" / sid / "layers").glob("manifest_v002"))        # nothing half-written


def test_a_plate_made_from_older_cutouts_is_refused(proj_copy, fake_model):
    sid = _shot(proj_copy)
    cutout.cut_shot(proj_copy, sid)
    cp.make_plate(proj_copy, sid, runner=_fill)
    cutout.cut_shot(proj_copy, sid)                                                      # v002: the plate is now stale
    with pytest.raises(UserError, match="re-run `lve plate`"):
        mf.write_manifest(proj_copy, sid)
    assert mf.write_manifest(proj_copy, sid, cutout_version="v001")["layers"]


def test_unknown_character_and_invalid_file_are_readable_errors(proj_copy, fake_model, tmp_path):
    sid = _shot(proj_copy)
    cutout.cut_shot(proj_copy, sid)
    cp.make_plate(proj_copy, sid, runner=_fill)
    with pytest.raises(UserError, match="char_09"):
        mf.write_manifest(proj_copy, sid, only=["char_09"])
    bad = tmp_path / "layers_manifest.json"
    bad.write_text("{not json")
    assert "cannot read" in mf.check_file(bad)[0]
