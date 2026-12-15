"""TASK-023: split a character into articulated parts with pivots; no gap at a joint at +-45 degrees."""

import json

import cv2
import numpy as np
import pytest

import figure
from layered_engine import contracts, rig
from layered_engine.errors import UserError
from layered_engine.layers import parts
from layered_engine.render import articulated


@pytest.fixture(scope="module")
def split():
    joints, _ = rig.joints_from(figure.landmarks(figure.rest_joints())[:, :2] * [figure.W, figure.H])
    layer = figure.draw(figure.rest_joints())
    return layer, joints, parts.split_character(layer, joints)


def _for_render(layer, result):
    return {p: {**info, "parent": info["parent_id"]} for p, info in result["parts"].items()}


def test_every_part_gets_a_pivot_and_a_parent(split):
    _, joints, result = split
    assert set(result["parts"]) == set(rig.PARTS)
    assert result["parts"]["torso"]["parent_id"] is None
    assert result["parts"]["forearm_l"]["parent_id"] == "upper_arm_l"
    assert result["parts"]["head"]["parent_id"] == "torso"
    for name, info in result["parts"].items():
        assert np.allclose(info["pivot_xy"], joints[rig.part_joints(name)[0]])
        assert info["layer"].shape[2] == 4


def test_the_cut_lines_follow_the_bones(split):
    _, _, result = split
    # a few pixels well inside each limb belong to that limb and nothing else owns them
    for name, point in {"forearm_l": (118, 262), "thigh_r": (222, 360), "head": (200, 85), "upper_arm_r": (258, 190)}.items():
        x, y = point
        assert result["parts"][name]["layer"][y, x, 3] > 200, name


def test_stacking_the_parts_at_rest_reproduces_the_cutout(split):
    layer, _, result = split
    parts_ = _for_render(layer, result)
    out = articulated.render_parts(parts_, articulated.transforms(parts_, {}), (figure.W, figure.H))
    assert np.abs(out[..., 3].astype(int) - layer[..., 3].astype(int)).max() <= 1       # no doubled soft edges
    solid = layer[..., 3] == 255
    assert np.abs(out[..., :3][solid].astype(int) - layer[..., :3][solid].astype(int)).max() <= 1


def test_no_gap_at_any_joint_when_rotated_45_degrees(split):
    layer, _, result = split
    report = articulated.joint_gap_test(layer, _for_render(layer, result))
    assert report["passed"], report["results"]
    assert {r["angle"] for r in report["results"]} == {-45, 45}
    assert all(r["checked_px"] > 50 for r in report["results"])


def test_without_the_overlap_caps_the_same_test_fails(split):
    layer, joints, _ = split
    bare = parts.split_character(layer, joints, caps=False)
    report = articulated.joint_gap_test(layer, _for_render(layer, bare))
    assert not report["passed"] and report["worst_gap_px"] > 20


def test_a_bust_shot_keeps_only_the_parts_it_can_see():
    pts = figure.landmarks(figure.rest_joints())
    pts[[25, 26, 27, 28], 2] = 0.0                                    # knees and ankles not visible
    joints, _ = rig.joints_from(pts[:, :2] * [figure.W, figure.H], pts[:, 2])
    result = parts.split_character(figure.draw(figure.rest_joints()), joints)
    assert not {"thigh_l", "shin_l", "thigh_r", "shin_r"} & set(result["parts"])
    assert "upper_arm_l" in result["parts"]
    assert result["parts"]["torso"]["layer"][450, 176, 3] > 200            # unkeyed legs stay with the torso


def test_no_torso_is_an_error():
    pts = figure.landmarks(figure.rest_joints())
    pts[[23, 24], 2] = 0.0
    joints, _ = rig.joints_from(pts[:, :2] * [figure.W, figure.H], pts[:, 2])
    with pytest.raises(UserError, match="torso"):
        parts.split_character(figure.draw(figure.rest_joints()), joints)


def test_landmarks_must_be_33_rows():
    with pytest.raises(UserError, match="33 rows"):
        parts.landmarks_to_joints([[0.5, 0.5]] * 10, (100, 100))


def test_split_shot_writes_parts_and_a_valid_manifest(tmp_path):
    project = figure.write_project(tmp_path)
    res = parts.split_shot(project, "shot_001", landmarks=figure.landmarks(figure.rest_joints()))
    folder = project / res["folder"]
    doc = json.loads((folder / "parts.json").read_text())
    assert res["gap_test"]["passed"] and len(doc["parts"]) == 10
    for info in doc["parts"].values():
        assert len(info["pivot_xy"]) == 2 and "parent_id" in info and (folder / info["file"]).is_file()
    m = parts.write_parts_manifest(project, "shot_001")
    layers = m["layers"]
    ids = {layer["id"] for layer in layers}
    assert "char_01" not in ids and "char_01_forearm_l" in ids
    char_parts = [layer for layer in layers if layer["type"] == "character_part"]
    assert all("pivot_xy" in layer and "parent_id" in layer for layer in char_parts)
    assert len({layer["z_index"] for layer in char_parts}) == len(char_parts)
    path = project / m["file"]
    assert contracts.validate_layers_manifest(json.loads(path.read_text()), path.parent) == []
    # the shift test of Phase 1 still works on the split character
    from layered_engine.render import static_shift

    assert static_shift.run_shift_test(project, "shot_001")["passed"]


def test_a_second_run_writes_a_new_version(tmp_path):
    project = figure.write_project(tmp_path)
    a = parts.split_shot(project, "shot_001", landmarks=figure.landmarks(figure.rest_joints()))
    b = parts.split_shot(project, "shot_001", landmarks=figure.landmarks(figure.rest_joints()))
    assert a["folder"].endswith("parts_v001") and b["folder"].endswith("parts_v002")


def test_pose_detection_runs_on_a_crop_and_maps_back(tmp_path):
    seen = {}

    class Fake:
        name = "fake"

        def detect(self, crop, t):
            seen["shape"] = crop.shape
            lm = figure.landmarks(figure.rest_joints())
            lm[:, 0] = (lm[:, 0] * figure.W - seen["x0"]) / crop.shape[1]
            lm[:, 1] = (lm[:, 1] * figure.H - seen["y0"]) / crop.shape[0]
            return lm

    frame = np.zeros((figure.H, figure.W, 3), np.uint8)
    bbox = [100, 60, 200, 440]
    seen["x0"], seen["y0"] = max(0, int(100 - 0.15 * 200)), max(0, int(60 - 0.15 * 440))
    px = parts.detect_joints(frame, bbox, Fake())
    assert seen["shape"][1] < figure.W
    assert np.allclose(px[11, :2], figure.REST["shoulder_l"], atol=1e-6)
