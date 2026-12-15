import json
import shutil

import cv2
import pytest

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.gates import gate0
from layered_engine.intake import storyboard
from layered_engine.intake.shots import read_shots
from layered_engine.project import read_history


@pytest.fixture
def proj(intake_done, tmp_path):
    """A private copy of the fully-intaken synthetic project."""
    src, _, _ = intake_done
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    return dst


def events(p, name):
    return [e for e in read_history(p) if e["event"] == name]


def test_override_sends_rejected_shot_on_with_warning(proj):
    warning = gate0.override_rejection(proj, "shot_003", "I want this pan anyway")
    assert "pan 25% > 10%" in warning and "static background" in warning
    shot = read_shots(proj)["shots"][2]
    assert shot["override"] and shot["storyboard"] and shot["status"] == "rejected"
    assert "shot_003" in gate0.read_queue(proj)["chunks"][0]["shots"]
    (ev,) = events(proj, "gate_0_override")
    assert ev["shot"] == "shot_003" and ev["note"] == "I want this pan anyway"
    assert contracts.validate_shots(read_shots(proj)) == []


def test_override_needs_a_rejected_shot(proj):
    with pytest.raises(UserError, match="not rejected"):
        gate0.override_rejection(proj, "shot_001")
    with pytest.raises(UserError, match="unknown shot"):
        gate0.override_rejection(proj, "shot_999")


def test_undo_override(proj):
    gate0.override_rejection(proj, "shot_004")
    gate0.undo_override(proj, "shot_004")
    shot = read_shots(proj)["shots"][3]
    assert "override" not in shot and "storyboard" not in shot
    assert all("shot_004" not in c["shots"] for c in gate0.read_queue(proj)["chunks"])
    assert events(proj, "gate_0_undo_override")


def test_pick_storyboard_frame(proj):
    entry = gate0.set_storyboard_frame(proj, "shot_002", 100, "less motion blur")
    assert entry["f"] == 100 and entry["chosen_by"] == "user"
    assert cv2.imread(str(proj / entry["file"])).shape == (540, 960, 3)
    (ev,) = events(proj, "gate_0_storyboard")
    assert ev["previous"] != 100 and ev["frame"] == 100
    # the automatic picker (re-run by an override) keeps the hand-picked frame
    gate0.override_rejection(proj, "shot_003")
    assert read_shots(proj)["shots"][1]["storyboard"][0]["f"] == 100
    storyboard.pick_storyboards(proj)
    assert read_shots(proj)["shots"][1]["storyboard"][0]["f"] == 100


def test_pick_storyboard_frame_rules(proj):
    with pytest.raises(UserError, match="outside"):
        gate0.set_storyboard_frame(proj, "shot_002", 5)
    with pytest.raises(UserError, match="override it first"):
        gate0.set_storyboard_frame(proj, "shot_003", 130)


def test_chunk_budget(proj):
    q = gate0.set_chunk_budget(proj, 720, 1, "one shot per chunk")
    assert len(q["chunks"]) == 4
    assert json.loads((proj / "project.json").read_text())["chunk_budget"]["max_shots"] == 1
    assert events(proj, "gate_0_budget")[0]["chunks"] == 4
    with pytest.raises(UserError):
        gate0.set_chunk_budget(proj, 10, 1)


def test_approve_writes_versioned_records(proj):
    assert not gate0.is_approved(proj)
    plan = gate0.approve(proj, "looks good")
    assert [r["id"] for r in plan["rejected"]] == ["shot_003", "shot_004"]
    assert plan["rejected"][0]["reason"] == "pan 25% > 10%"
    assert plan["rejected"][1]["reason"].startswith("background moving")
    assert gate0.read_queue(proj)["chunks"][0]["status"] == "in_progress"
    assert gate0.is_approved(proj)
    for sid in ("shot_001", "shot_002", "shot_005", "shot_006"):
        rec = json.loads((proj / "shots" / sid / "gates" / "gate_0_v001.json").read_text())
        assert rec["shot"] == sid and rec["plan_hash"] == plan["plan_hash"]
    assert not (proj / "shots" / "shot_003" / "gates").exists()
    v1 = (proj / "intake" / "gate_0_v001.json").read_text()
    (ev,) = events(proj, "gate_0_approved")
    assert ev["inputs_hash"] == plan["plan_hash"] and "intake/gate_0_v001.json" in ev["files"]

    # a change after approval invalidates it; approving again adds v002 and keeps v001 untouched
    gate0.set_storyboard_frame(proj, "shot_001", 20)
    assert not gate0.is_approved(proj)
    gate0.approve(proj)
    assert gate0.is_approved(proj)
    assert (proj / "intake" / "gate_0_v001.json").read_text() == v1
    assert (proj / "shots" / "shot_001" / "gates" / "gate_0_v002.json").is_file()


def test_approve_refuses_broken_contracts(proj):
    doc = read_shots(proj)
    doc["shots"][0].pop("storyboard")
    (proj / "intake" / "shots.json").write_text(json.dumps(doc))
    with pytest.raises(contracts.ContractError, match="without a storyboard"):
        gate0.approve(proj)
    assert not events(proj, "gate_0_approved")


def test_gui_builds_and_renders_state(proj):
    from layered_engine.gui import gate0_app

    app = gate0_app.build_app(proj)
    assert app.title.startswith("Gate 0")
    rows = gate0_app.table_rows(read_shots(proj))
    assert rows[2][2] == "rejected" and "pan 25%" in rows[2][-1]
    assert "Not approved yet" in gate0_app.plan_markdown(proj)
    info, sb_img, slider, preview = gate0_app.shot_details(proj, "shot_002")
    assert "truck" in info and sb_img.shape[1] == 640 and preview is not None


def test_gui_needs_intake(ws, tmp_path):
    from layered_engine.gui import gate0_app
    from layered_engine.project import create_project

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    with pytest.raises(UserError, match="lve intake run"):
        gate0_app.build_app(create_project(video, "empty"))


def test_overlay_mask_add_remove(proj):
    gate0.approve(proj)
    shots_before = {s["id"]: (s["status"], s["camera"]["pan_pct"]) for s in read_shots(proj)["shots"]}
    res = gate0.add_overlay_mask(proj, 0.02, 0.88, 0.2, 0.1, frames=[0, 359], label="logo", note="TikTok logo")
    assert res["mask"]["id"] == "mask_1" and res["changed"] == {}
    cfg = json.loads((proj / "project.json").read_text())
    assert cfg["overlay_masks"] == [res["mask"]]
    doc = read_shots(proj)
    assert doc["camera_check"]["overlay_masks"] == [res["mask"]]
    assert {s["id"]: (s["status"], s["camera"]["pan_pct"]) for s in doc["shots"]}.keys() == shots_before.keys()
    assert not gate0.is_approved(proj)                      # the analysis inputs changed, approve again
    (ev,) = events(proj, "gate_0_overlay_mask")
    assert ev["action"] == "add" and ev["note"] == "TikTok logo" and ev["mask"]["label"] == "logo"
    assert contracts.validate_shots(doc) == []

    second = gate0.add_overlay_mask(proj, 0.5, 0.0, 0.2, 0.1)
    assert second["mask"]["id"] == "mask_2"
    gate0.remove_overlay_mask(proj, "mask_1", "logo is gone")
    assert [m["id"] for m in json.loads((proj / "project.json").read_text())["overlay_masks"]] == ["mask_2"]
    assert [e["action"] for e in events(proj, "gate_0_overlay_mask")] == ["add", "add", "remove"]
    with pytest.raises(UserError, match="unknown overlay mask"):
        gate0.remove_overlay_mask(proj, "mask_9")
    with pytest.raises(UserError, match="inside the frame"):
        gate0.add_overlay_mask(proj, 0.9, 0.9, 0.5, 0.5)


def test_overlay_mask_keeps_overrides_and_storyboard_picks(proj):
    gate0.override_rejection(proj, "shot_003", "keep it")
    gate0.set_storyboard_frame(proj, "shot_001", 20)
    gate0.add_overlay_mask(proj, 0.0, 0.9, 0.3, 0.1)
    shots = {s["id"]: s for s in read_shots(proj)["shots"]}
    assert shots["shot_003"]["status"] == "rejected" and shots["shot_003"]["override"]   # still rejected → still overridden
    assert shots["shot_001"]["storyboard"][0]["f"] == 20
    assert "shot_003" in gate0.read_queue(proj)["chunks"][0]["shots"]


def test_gui_shows_masks(proj):
    from layered_engine.gui import gate0_app

    gate0.add_overlay_mask(proj, 0.0, 0.0, 0.5, 0.5, label="big")
    assert gate0_app.mask_rows(proj) == [["mask_1", "0.0", "0.0", "50.0", "50.0", "all frames", "big"]]
    plain = gate0_app.proxy_frame(proj, 5, masks=False)
    shaded = gate0_app.proxy_frame(proj, 5)
    assert (plain != shaded).any() and plain.shape == shaded.shape
