"""Gates 1-3 (TASK-030): first frame and camera intent, cutouts and plate, motion preview and tweaks.

Every gate must log its decisions to history.jsonl and never overwrite an approved file.
"""

import copy
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

import figure
from layered_engine import contracts, media
from layered_engine.errors import UserError
from layered_engine.gates import common, gate0, gate1, gate2, gate3
from layered_engine.intake.shots import read_shots, write_shots
from layered_engine.layers import clean_plate, cutout, parts
from layered_engine.look import stylize
from layered_engine.motion import face_hand, pose, secondary
from layered_engine.project import read_history

SHOT = "shot_001"
GREEN = np.array([60, 200, 60], np.uint8)


def fill_green(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = GREEN[::-1]
    return out


@pytest.fixture
def proj(intake_done, tmp_path):
    src, _, _ = intake_done
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    gate0.approve(dst)
    return dst


def events(p, name):
    return [e for e in read_history(p) if e["event"] == name]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(p, shot=SHOT):
    """sha256 of every file under the shot's gates/, look/ and layers/ folders (what an approval must keep)."""
    root = p / "shots" / shot
    return {f.relative_to(p).as_posix(): digest(f) for sub in ("gates", "look", "layers") if (root / sub).is_dir()
            for f in (root / sub).rglob("*") if f.is_file()}


def unchanged(before, after):
    """No file that existed before was changed or removed."""
    return {k: v for k, v in before.items() if after.get(k) != v} == {}


TRUCK = {"move": "truck", "max_offset_px": [96, 0], "max_scale": 1.0}


# =========================================================================================================================
# Gate 1
# =========================================================================================================================

def test_the_storyboard_frame_is_the_first_candidate(proj):
    (only,) = gate1.candidates(proj, SHOT)
    assert only["id"] == "storyboard" and only["kind"] == "storyboard" and (proj / only["file"]).is_file()
    with pytest.raises(UserError, match="rejected shots need an override"):
        gate1.candidates(proj, "shot_003")


def test_gate_1_needs_gate_0(intake_done, tmp_path):
    src, _, _ = intake_done
    fresh = tmp_path / "fresh"
    shutil.copytree(src, fresh)
    with pytest.raises(UserError, match="Gate 0 is not approved"):
        gate1.approve(fresh, SHOT)


def test_approving_locks_the_frame_and_writes_a_scene_spec(proj):
    rec = gate1.approve(proj, SHOT, "storyboard", TRUCK, "looks right")
    assert gate1.status(proj, SHOT) == "approved"
    folder = proj / rec["locked"]
    assert folder.name == "locked_v001" and (folder / "first_frame.png").is_file()
    spec = json.loads((folder / "scene_spec.json").read_text())
    assert contracts.validate_scene_spec(spec) == []
    assert (spec["width"], spec["height"]) == (960, 540) and spec["camera_intent"] == TRUCK
    assert spec["first_frame"]["sha256"] == digest(folder / "first_frame.png")
    assert gate1.latest_scene_spec(proj, SHOT) == spec
    assert (proj / "shots" / SHOT / "gates" / "gate_1_v001.json").is_file()
    (ev,) = events(proj, "gate_1_approved")
    assert ev["shot"] == SHOT and ev["camera_intent"] == TRUCK and ev["note"] == "looks right" and ev["inputs_hash"].startswith("sha256:")


def test_a_moving_shots_suggested_intent_has_room_for_measurement_jitter(proj):
    shot = next(s for s in read_shots(proj)["shots"] if s["id"] == "shot_002")
    intent = gate1.default_camera_intent(proj, "shot_002", (960, 540))
    pan = shot["camera"]["pan_pct"]
    assert intent["move"] == "truck"
    assert intent["max_offset_px"][0] == pytest.approx(abs(pan[0]) * 9.6 + gate1.JITTER_PCT * 9.6, abs=0.06)
    assert intent["max_offset_px"][1] >= gate1.JITTER_PCT * 5.4 - 0.06            # room for ~1.6 px of noise in y, not just the 0.1 % measured
    assert contracts.validate_camera_intent(intent, (960, 540), 10.0) == []


def test_the_default_intent_comes_from_the_intake_measurement(proj):
    shot = next(s for s in read_shots(proj)["shots"] if s["id"] == SHOT)
    intent = gate1.default_camera_intent(proj, SHOT)
    assert intent["move"] == shot["camera"]["move"] and intent["max_scale"] == 1.0
    if intent["move"] == "hold":
        assert intent["max_offset_px"] == [0.0, 0.0]
    assert gate1.approve(proj, SHOT)["camera_intent"] == intent          # no intent given: the suggestion is used


@pytest.mark.parametrize("intent, message", [
    ({"move": "dolly", "max_offset_px": [0, 0], "max_scale": 1.25}, "move must be one of hold, truck"),
    ({"move": "truck", "max_offset_px": [200, 0], "max_scale": 1.0}, "more than 10 % of the 960x540 frame"),
    ({"move": "truck", "max_offset_px": [10, 80], "max_scale": 1.0}, "more than 10 %"),
    ({"move": "hold", "max_offset_px": [20, 0], "max_scale": 1.0}, "a hold cannot move"),
    ({"move": "truck", "max_offset_px": [-5, 0], "max_scale": 1.0}, "two numbers"),
    ({"move": "truck", "max_offset_px": [50, 0], "max_scale": 1.3}, "max_scale must be between"),
    ({"move": "truck"}, "max_offset_px"),
])
def test_a_bad_camera_intent_is_refused_with_the_reason(proj, intent, message):
    with pytest.raises(UserError, match=message):
        gate1.approve(proj, SHOT, "storyboard", intent)
    assert not events(proj, "gate_1_approved") and gate1.status(proj, SHOT) == "not approved"


def test_approving_again_writes_a_new_version_and_touches_nothing_approved(proj):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    before = snapshot(proj)
    rec = gate1.approve(proj, SHOT, camera_intent={"move": "truck", "max_offset_px": [48, 0], "max_scale": 1.0}, note="slower")
    after = snapshot(proj)
    assert unchanged(before, after) and rec["locked"].endswith("locked_v002")
    assert (proj / "shots" / SHOT / "gates" / "gate_1_v002.json").is_file()
    assert gate1.latest_scene_spec(proj, SHOT)["camera_intent"]["max_offset_px"] == [48.0, 0.0]
    assert len(events(proj, "gate_1_approved")) == 2


def test_a_locked_file_that_changes_shows_up_as_changed(proj):
    rec = gate1.approve(proj, SHOT, camera_intent=TRUCK)
    (proj / rec["locked"] / "first_frame.png").write_bytes(b"tampered")
    assert gate1.status(proj, SHOT) == "changed" and "Changed since" in common.status_line(proj, SHOT, 1)


def test_picking_another_storyboard_frame_at_gate_0_invalidates_the_first_frame(proj):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    gate0.set_storyboard_frame(proj, SHOT, 30, "another frame")
    assert gate1.status(proj, SHOT) == "changed"


def test_paint_over_keeps_the_original_and_adds_a_candidate(proj):
    original = gate1.read_candidate(proj, SHOT, "storyboard")
    sb_file = gate1.candidate(proj, SHOT, "storyboard")["file"]
    before = digest(proj / sb_file)
    painted = original.copy()
    cv2.circle(painted, (100, 100), 40, (0, 0, 255), -1)
    res = gate1.paint_over(proj, SHOT, painted, note="fixed the sleeve")
    assert res["id"] == "painted_v001" and res["base"] == "storyboard" and res["base_sha256"] == before
    assert digest(proj / sb_file) == before                                  # the frame it came from is untouched
    assert [c["id"] for c in gate1.candidates(proj, SHOT)] == ["storyboard", "painted_v001"]
    assert np.array_equal(gate1.read_candidate(proj, SHOT, "painted_v001"), painted)
    assert events(proj, "gate_1_paint_over")[0]["note"] == "fixed the sleeve"
    with pytest.raises(UserError, match="same size"):
        gate1.paint_over(proj, SHOT, painted[:100])
    with pytest.raises(UserError, match="identical"):
        gate1.paint_over(proj, SHOT, original)


def test_inpainting_a_region_changes_only_that_region(proj):
    original = gate1.read_candidate(proj, SHOT, "storyboard")
    res = gate1.inpaint_region(proj, SHOT, (200, 150, 120, 80), runner=fill_green, note="remove the sign")
    out = gate1.read_candidate(proj, SHOT, res["id"])
    assert res["id"] == "inpainted_v001" and res["region"] == [200, 150, 120, 80]
    changed = np.any(out != original, axis=2)
    assert changed[150:230, 200:320].any() and not changed[:150].any() and not changed[:, :200].any()
    assert not changed[231:].any() and not changed[:, 321:].any()
    assert (out[170:210, 220:300] == GREEN).all(axis=2).mean() > 0.9
    assert events(proj, "gate_1_inpaint")[0]["region"] == [200, 150, 120, 80]
    for bad in ((900, 500, 100, 100), (-1, 0, 10, 10), (10, 10, 0, 5)):
        with pytest.raises(UserError, match="must lie inside"):
            gate1.inpaint_region(proj, SHOT, bad, runner=fill_green)


def test_a_reroll_makes_a_stylized_candidate_that_can_be_locked(proj):
    res = gate1.reroll(proj, SHOT, stylize.make_backend("cartoon"), prompt="softer light", note="try the stand-in")
    assert res["folder"].endswith("stylized_v001")
    assert [c["id"] for c in gate1.candidates(proj, SHOT)] == ["storyboard", "stylized_v001"]
    assert events(proj, "gate_1_reroll")[0]["prompt"] == "softer light"
    with pytest.raises(UserError, match="more than 10 % of the 768x432 frame"):
        gate1.approve(proj, SHOT, "stylized_v001", TRUCK)               # the intent is in pixels of the locked frame
    rec = gate1.approve(proj, SHOT, "stylized_v001", {"move": "truck", "max_offset_px": [60, 0], "max_scale": 1.0})
    spec = json.loads((proj / rec["locked"] / "scene_spec.json").read_text())
    assert [spec["width"], spec["height"]] == res["size"] and spec["first_frame"]["candidate"] == "stylized_v001"
    # the timeline's camera is in pixels of the 960-wide proxy: the envelope is scaled to them (60 px of 768 = 75 px of 960)
    env = gate3.envelope(proj, SHOT, timeline())
    assert env["x"] == pytest.approx([-75.0, 75.0]) and env["from"] == "Gate 1 camera intent"
    with pytest.raises(UserError, match="no first-frame candidate"):
        gate1.approve(proj, SHOT, "stylized_v009", TRUCK)


# =========================================================================================================================
# Gate 2
# =========================================================================================================================

def make_assets(p, shot=SHOT):
    cutout.cut_shot(p, shot)
    clean_plate.make_plate(p, shot, runner=fill_green)
    return gate2.make_manifest(p, shot)


def states(p, shot=SHOT):
    return {c["id"]: c["state"] for c in gate2.checks(p, shot)}


def test_gate_2_needs_gate_1_first(proj, fake_model):
    make_assets(proj)
    with pytest.raises(UserError, match="Gate 1 is not approved"):
        gate2.approve(proj, SHOT)


def test_checks_name_what_is_missing(proj):
    got = {c["id"]: c for c in gate2.checks(proj, SHOT)}
    assert [got[k]["state"] for k in ("cutouts", "plate", "manifest")] == ["missing"] * 3
    assert "lve cutout" in got["cutouts"]["detail"] and "lve plate" in got["plate"]["detail"]
    assert got["swing"]["state"] == "n/a" and got["sheets"]["state"] == "n/a"
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    with pytest.raises(UserError, match="cannot be approved yet") as err:
        gate2.approve(proj, SHOT)
    assert "Cutouts" in str(err.value) and "Clean plate" in str(err.value) and "Layers manifest" in str(err.value)
    assert not events(proj, "gate_2_approved")


def test_the_full_flow_passes_and_is_recorded(proj, fake_model):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    got = states(proj)
    assert got["cutouts"] == got["plate"] == got["manifest"] == "pass"
    # a shot that moves needs its coverage test (run it, or the contract blocks the approval); a locked-off one does not
    shot = next(s for s in read_shots(proj)["shots"] if s["id"] == SHOT)
    assert shot["camera"]["move"] == "hold" and got["coverage"] == "n/a" and gate2.blockers(gate2.checks(proj, SHOT)) == []
    rec = gate2.approve(proj, SHOT, "cutouts clean")
    assert gate2.status(proj, SHOT) == "approved"
    assert rec["versions"]["cutouts"] == "v001" and rec["versions"]["plate"] == "plate_v001" and rec["versions"]["manifest"] == "manifest_v001"
    assert all(len(h) == 64 for h in rec["files"].values())
    (ev,) = events(proj, "gate_2_approved")
    assert ev["shot"] == SHOT and ev["note"] == "cutouts clean" and ev["inputs_hash"].startswith("sha256:")
    assert (proj / "shots" / SHOT / "gates" / "gate_2_v001.json").is_file()


def test_a_failing_coverage_test_is_a_hard_fail(proj, fake_model):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    folder = proj / "shots" / SHOT / "layers" / "camera_test_v001"
    folder.mkdir()
    bad = {"coverage": {"frames": 60, "failing_frames": [{"frame": 41, "uncovered_px": 900, "uncovered_pct": 0.2, "box": [0, 0, 5, 5]}],
                        "passed": False}, "passed": False}
    (folder / "report.json").write_text(json.dumps(bad))
    assert states(proj)["coverage"] == "fail"
    with pytest.raises(UserError, match="Camera coverage test.*frame 41"):
        gate2.approve(proj, SHOT)
    good = copy.deepcopy(bad)
    good["coverage"].update(failing_frames=[], passed=True)
    folder2 = proj / "shots" / SHOT / "layers" / "camera_test_v002"
    folder2.mkdir()
    (folder2 / "report.json").write_text(json.dumps(good))
    assert states(proj)["coverage"] == "pass" and gate2.approve(proj, SHOT)


def test_a_plate_that_still_contains_a_character_blocks_the_contract(proj, fake_model):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    plate_json = proj / "shots" / SHOT / "layers" / "plate_v001" / "plate.json"
    doc = json.loads(plate_json.read_text())
    doc["removed"] = []
    plate_json.write_text(json.dumps(doc))
    got = {c["id"]: c for c in gate2.checks(proj, SHOT)}
    assert got["plate"]["state"] == "fail" and "still in plate_v001" in got["plate"]["detail"]
    with pytest.raises(UserError, match="Clean plate behind every character"):
        gate2.approve(proj, SHOT)


def test_recutting_makes_the_old_plate_and_manifest_stale_and_never_touches_approved_files(proj, fake_model):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    gate2.approve(proj, SHOT)
    before = snapshot(proj)
    res = gate2.recut(proj, SHOT, note="cleaner edge")
    assert res["folder"].endswith("layers/v002") and events(proj, "gate_2_recut")[0]["note"] == "cleaner edge"
    assert gate2.status(proj, SHOT) == "changed"
    got = {c["id"]: c for c in gate2.checks(proj, SHOT)}
    assert got["plate"]["state"] == "fail" and "was made from v001, the newest cutouts are v002" in got["plate"]["detail"]
    with pytest.raises(UserError, match="cannot be approved"):
        gate2.approve(proj, SHOT)
    gate2.replate(proj, SHOT, runner=fill_green, note="again")
    assert states(proj)["plate"] == "pass" and states(proj)["manifest"] == "fail"       # the manifest still names the old files
    gate2.make_manifest(proj, SHOT, note="again")
    rec = gate2.approve(proj, SHOT, "second pass")
    assert rec["versions"]["cutouts"] == "v002" and rec["versions"]["plate"] == "plate_v002" and gate2.status(proj, SHOT) == "approved"
    assert unchanged(before, snapshot(proj))                                               # v001 files and gate_2_v001.json are intact
    assert len(events(proj, "gate_2_approved")) == 2
    assert [e["event"] for e in read_history(proj) if e["event"].startswith("gate_2_")].count("gate_2_replate") == 1


def test_a_manifest_check_catches_a_background_from_an_older_plate(proj, fake_model):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    clean_plate.make_plate(proj, SHOT, runner=fill_green)                  # plate_v002 now exists, the manifest names plate_v001
    got = {c["id"]: c for c in gate2.checks(proj, SHOT)}
    assert got["manifest"]["state"] == "fail" and "not plate_v002" in got["manifest"]["detail"]


def test_secondary_and_sheet_layers_are_flagged_for_a_manual_look(proj, fake_model):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    res = make_assets(proj)
    path = proj / res["file"]
    layers = json.loads(path.read_text())
    char = next(m for m in layers if m["type"] == "character_part")
    layers.append({"id": "hair", "type": "secondary", "parent_id": char["id"], "file": char["file"], "pivot_xy": char["pivot_xy"],
                   "z_index": 30, "mesh": {"kind": "rope", "segments": 4},
                   "chain": {"nodes": [[10, 10], [10, 30]], "stiffness": 0.3, "damping": 0.1, "inertia": 0.8, "max_bend_deg": 30,
                             "wind_scale": 0.0, "colliders": []}})
    path.write_text(json.dumps(layers))
    got = states(proj)
    assert got["swing"] == "manual" and got["manifest"] == "pass"
    assert gate2.approve(proj, SHOT)                                      # manual items do not block: they need eyes, not a number


# =========================================================================================================================
# Gate 3
# =========================================================================================================================

def timeline(total=60, x1=90.0):
    tr = lambda i, name: {"id": name, "type": "background_plane", "z_index": i, "blend_mode": "normal", "opacity": 1.0,  # noqa: E731
                          "depth_z": 2.0 - i, "shader_uniforms": {}}
    return {"width": 960, "height": 540, "fps": 24, "total_frames": total, "tracks": [tr(0, "bg_far"), tr(1, "bg_near")],
            "audio": [], "render_range": [0, total - 1], "z_ref": 1.0,
            "camera": {"projection": "pinhole", "f": 1.0, "move": "truck", "interpolation": "catmull-rom",
                       "keys": [{"f": 0, "cam_x": 0.0, "cam_y": 0.0, "cam_z": 0.0, "zoom": 1.0, "roll_deg": 0.0},
                                {"f": total - 1, "cam_x": x1, "cam_y": 0.0, "cam_z": 0.0, "zoom": 1.0, "roll_deg": 0.0}],
                       "envelope": {"move": "truck", "max_offset_px": [0.0, x1], "max_offset_y_px": [0.0, 0.0], "max_scale": 1.0},
                       "envelope_ref": "scene_spec.json#camera_intent"}}


def write_video(path, frames=48, fps=24, size=(320, 180)):
    path.parent.mkdir(parents=True, exist_ok=True)
    with media.VideoWriter(path, size[0], size[1], fps) as w:
        for i in range(frames):
            w.write(np.full((size[1], size[0], 3), (i * 4) % 256, np.uint8))


@pytest.fixture
def g3(proj, fake_model):
    """A shot with Gates 1 and 2 approved, a timeline and a rig preview video (no parts, so the rig check is n/a)."""
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    gate2.approve(proj, SHOT)
    root = proj / "shots" / SHOT
    (root / "timeline.json").write_text(json.dumps(timeline()))
    write_video(root / "preview" / "rig_v001" / "preview.mp4")
    return proj


def g3states(p):
    return {c["id"]: c["state"] for c in gate3.checks(p, SHOT)}


def test_gate_3_needs_gate_2(proj):
    with pytest.raises(UserError, match="Gate 2 is not approved"):
        gate3.approve(proj, SHOT)
    with pytest.raises(UserError, match="Gate 2 is not approved"):
        gate3.set_tweaks(proj, SHOT, shadow_blur_radius=4)


def test_the_proxy_is_12_fps_and_low_res_and_is_needed_before_approval(g3):
    assert g3states(g3)["proxy"] == "missing"
    with pytest.raises(UserError, match="12 fps proxy preview"):
        gate3.approve(g3, SHOT)
    res = gate3.make_proxy(g3, SHOT, note="watch it")
    info = media.probe(g3 / res["file"])
    assert res["folder"].endswith("preview/proxy_v001") and info["fps"] == pytest.approx(12.0) and info["height"] == 180 // 2 * 2
    assert info["frames"] == 24 and res["source"]["kind"] == "rig"
    assert g3states(g3)["proxy"] == "pass"
    assert events(g3, "gate_3_proxy")[0]["frames"] == 24
    again = gate3.make_proxy(g3, SHOT)
    assert again["folder"].endswith("proxy_v002") and (g3 / res["file"]).is_file()


def test_a_big_preview_is_scaled_to_240_high(g3):
    write_video(g3 / "shots" / SHOT / "preview" / "rig_v002" / "preview.mp4", frames=10, size=(960, 540))
    res = gate3.make_proxy(g3, SHOT)
    assert res["size"] == [426, 240] and media.probe(g3 / res["file"])["height"] == 240


def test_no_preview_means_nothing_to_proxy(g3):
    shutil.rmtree(g3 / "shots" / SHOT / "preview")
    assert g3states(g3)["proxy"] == "n/a"
    with pytest.raises(UserError, match="no preview video yet"):
        gate3.make_proxy(g3, SHOT)


def test_the_full_gate_3_flow_and_never_overwriting(g3):
    gate3.make_proxy(g3, SHOT)
    got = g3states(g3)
    assert got["camera"] == "pass" and got["z_order"] == "pass" and got["rig"] == "n/a"
    assert gate3.status(g3, SHOT) == "not approved"
    before = snapshot(g3)
    rec = gate3.approve(g3, SHOT, "moves well")
    assert gate3.status(g3, SHOT) == "approved" and rec["versions"]["proxy"] == "proxy_v001"
    assert "shots/shot_001/timeline.json" in rec["files"]
    (ev,) = events(g3, "gate_3_approved")
    assert ev["shot"] == SHOT and ev["note"] == "moves well"
    # a new preview makes the approval stale; approving again adds v002 and leaves v001 alone
    gate3.make_proxy(g3, SHOT)
    assert gate3.status(g3, SHOT) == "changed"
    gate3.approve(g3, SHOT)
    assert unchanged(before, snapshot(g3)) and (g3 / "shots" / SHOT / "gates" / "gate_3_v002.json").is_file()


def test_a_changed_timeline_shows_up_as_changed(g3):
    gate3.make_proxy(g3, SHOT)
    gate3.approve(g3, SHOT)
    (g3 / "shots" / SHOT / "timeline.json").write_text(json.dumps(timeline(x1=80.0)))
    assert gate3.status(g3, SHOT) == "changed"


# -- tweaks ----------------------------------------------------------------------------------------------------------

def test_tweaks_are_versioned_merged_and_logged(g3):
    root = g3 / "shots" / SHOT / "gates"
    t1 = gate3.set_tweaks(g3, SHOT, shadow_blur_radius=6.0, fx_intensity={"lamp_glow": 0.5}, note="softer")
    first = (root / "gate_3_tweaks_v001.json").read_bytes()
    t2 = gate3.set_tweaks(g3, SHOT, fx_intensity={"petals": 1.5}, z_index={"bg_far": 3})
    assert t1 == {"shadow_blur_radius": 6.0, "fx_intensity": {"lamp_glow": 0.5}}
    assert t2 == {"shadow_blur_radius": 6.0, "fx_intensity": {"lamp_glow": 0.5, "petals": 1.5}, "z_index": {"bg_far": 3}}
    assert (root / "gate_3_tweaks_v001.json").read_bytes() == first and (root / "gate_3_tweaks_v002.json").is_file()
    assert gate3.latest_tweaks(g3, SHOT) == t2
    t3 = gate3.set_tweaks(g3, SHOT, shadow_blur_radius=None, fx_intensity={"lamp_glow": None})
    assert t3 == {"fx_intensity": {"petals": 1.5}, "z_index": {"bg_far": 3}}
    evs = events(g3, "gate_3_tweak")
    assert [e["changed"] for e in evs] == [["fx_intensity", "shadow_blur_radius"], ["fx_intensity", "z_index"], ["fx_intensity", "shadow_blur_radius"]]
    assert evs[0]["note"] == "softer" and evs[1]["previous"] == t1 and evs[1]["tweaks"] == t2


@pytest.mark.parametrize("changes, message", [
    ({"shadow_blur_radius": -1}, "shadow_blur_radius must be between"),
    ({"shadow_blur_radius": 500}, "shadow_blur_radius must be between"),
    ({"fx_intensity": {"glow": 3}}, "fx_intensity glow"),
    ({"z_index": {"nobody": 2}}, "no track 'nobody'"),
    ({"z_index": {"bg_far": -2}}, "whole number"),
    ({"lipsync_offset_frames": 99}, "lipsync_offset_frames"),
    ({"lipsync_offset_frames": 1.5}, "lipsync_offset_frames"),
    ({"secondary": {"hair": {"stiffness": 2}}}, "secondary hair.stiffness"),
    ({"secondary": {"hair": {"weight": 1}}}, "only stiffness"),
    ({"colour": 3}, "unknown tweak"),
])
def test_bad_tweaks_are_refused_and_nothing_is_written(g3, changes, message):
    with pytest.raises(UserError, match=message):
        gate3.set_tweaks(g3, SHOT, **changes)
    assert not list((g3 / "shots" / SHOT / "gates").glob("gate_3_tweaks_*")) and not events(g3, "gate_3_tweak")


def test_the_camera_can_be_retimed_only_inside_its_envelope(g3):
    keys = lambda *pts: [{"f": f, "cam_x": x, "cam_y": 0.0, "cam_z": 0.0, "zoom": 1.0, "roll_deg": 0.0} for f, x in pts]  # noqa: E731
    ok = gate3.set_tweaks(g3, SHOT, camera_keys=keys((0, 0.0), (20, 10.0), (59, 90.0)), note="late start")        # a slow start
    assert ok["camera_keys"][1]["f"] == 20 and g3states(g3)["camera"] == "pass"
    for bad, message in ((keys((0, 0.0), (59, 120.0)), "leaves its envelope on cam_x"),
                         (keys((0, 0.0), (58, 90.0)), "must stay on frames 0 and 59"),
                         (keys((0, 0.0), (30, 50.0), (30, 60.0), (59, 90.0)), "strictly increasing"),
                         ([keys((0, 0.0))[0]], "at least two keys")):
        with pytest.raises(UserError, match=message):
            gate3.set_tweaks(g3, SHOT, camera_keys=bad)
    zoomed = keys((0, 0.0), (59, 90.0))
    zoomed[1]["zoom"] = 1.2
    with pytest.raises(UserError, match="zooms beyond"):
        gate3.set_tweaks(g3, SHOT, camera_keys=zoomed)
    assert gate3.latest_tweaks(g3, SHOT)["camera_keys"][1]["f"] == 20                  # the refusals changed nothing


def test_a_timeline_whose_camera_leaves_the_declared_envelope_fails_the_check(g3):
    bad = timeline(x1=150.0)                      # Gate 1 declared +-96 px; the measured move is 150
    (g3 / "shots" / SHOT / "timeline.json").write_text(json.dumps(bad))
    got = {c["id"]: c for c in gate3.checks(g3, SHOT)}
    assert got["camera"]["state"] == "fail" and "Layer 2d" in got["camera"]["detail"] and "Gate 1 camera intent" in got["camera"]["detail"]
    with pytest.raises(UserError, match="Camera inside its envelope"):
        gate3.approve(g3, SHOT)


def test_without_a_scene_spec_the_timelines_own_envelope_is_used(tmp_path):
    tl = timeline()
    assert gate3.envelope(tmp_path, "shot_001", tl) == {"x": [0.0, 90.0], "y": [0.0, 0.0], "max_scale": 1.0, "from": "the timeline's measured envelope"}
    assert gate3.envelope(tmp_path, "shot_001", {"camera": {}}) is None


def test_two_tracks_on_one_z_index_fail_the_check(g3):
    gate3.make_proxy(g3, SHOT)
    gate3.set_tweaks(g3, SHOT, z_index={"bg_far": 1})
    got = {c["id"]: c for c in gate3.checks(g3, SHOT)}
    assert got["z_order"]["state"] == "fail" and "bg_far" in got["z_order"]["detail"]
    with pytest.raises(UserError, match="Track z-order"):
        gate3.approve(g3, SHOT)
    gate3.set_tweaks(g3, SHOT, z_index={"bg_far": 5})
    assert {c["id"]: c for c in gate3.checks(g3, SHOT)}["z_order"]["detail"] == "tracks bg_near < bg_far"
    assert gate3.approve(g3, SHOT)["tweaks"] == {"z_index": {"bg_far": 5}}


def test_tweaks_lie_over_the_base_files_without_changing_them():
    tl = timeline()
    out = gate3.apply_timeline(tl, {"z_index": {"bg_near": 9}, "camera_keys": [{"f": 0, "cam_x": 1.0}, {"f": 59, "cam_x": 2.0}]})
    assert [t["z_index"] for t in out["tracks"]] == [0, 9] and out["camera"]["keys"][1]["cam_x"] == 2.0
    assert tl["tracks"][1]["z_index"] == 1 and tl["camera"]["keys"][1]["cam_x"] == 90.0 and gate3.apply_timeline(tl, {}) == tl
    scene = {"ground": {"blur_radius": 7.0}, "props": []}
    assert gate3.apply_3d_scene(scene, {"shadow_blur_radius": 2.5})["ground"]["blur_radius"] == 2.5 and scene["ground"]["blur_radius"] == 7.0
    fx = {"layers": [{"id": "lamp_glow", "kind": "glow", "lights": [{"intensity": 0.9}, {"intensity": 0.3}]},
                     {"id": "petals", "kind": "petals", "opacity": 0.8}, {"id": "other", "kind": "petals", "opacity": 0.8}]}
    got = gate3.apply_fx_scene(fx, {"fx_intensity": {"lamp_glow": 2.0, "petals": 0.5}})
    assert [l["intensity"] for l in got["layers"][0]["lights"]] == [1.5, 0.6]            # capped at the contract's 1.5
    assert got["layers"][1]["opacity"] == 0.4 and got["layers"][2]["opacity"] == 0.8 and fx["layers"][1]["opacity"] == 0.8
    chains = {"hair": {"parent": "head", "nodes": [[0, 0], [0, 9]], "stiffness": 0.01, "damping": 0.05}}
    assert gate3.apply_secondary(chains, {"secondary": {"hair": {"stiffness": 0.2}}})["hair"]["stiffness"] == 0.2
    assert chains["hair"]["stiffness"] == 0.01
    with pytest.raises(UserError, match="no secondary chain 'tail'"):
        gate3.apply_secondary(chains, {"secondary": {"tail": {"stiffness": 0.2}}})


def test_the_runners_read_the_tweaks(g3, monkeypatch):
    from layered_engine.render import fx_runner, three_runner

    root = g3 / "shots" / SHOT
    (root / "3d_scene.json").write_text(json.dumps(three_runner.example_scene((960, 540), 1.0)))
    (root / "fx_scene.json").write_text(json.dumps(fx_runner.example_scene((960, 540), 1.0)))
    seen = {}
    monkeypatch.setattr(three_runner, "render_props", lambda scene, tl, *a, **k: seen.update(blur=scene["ground"]["blur_radius"], z=[t["z_index"] for t in tl["tracks"]])
                        or {"frames": 1, "passed": True, "anchor_error_px": 0.0, "seconds": 0.0})
    monkeypatch.setattr(fx_runner, "render_fx", lambda scene, tl, *a, **k: seen.update(fx=[l.get("opacity") for l in scene["layers"]])
                        or {"frames": 1, "passed": True, "seed": 1, "seconds": 0.0})
    gate3.set_tweaks(g3, SHOT, shadow_blur_radius=3.5, z_index={"bg_far": 7}, fx_intensity={"petals": 0.5})
    three_runner.run_shot(g3, SHOT)
    fx_runner.run_shot(g3, SHOT)
    assert seen["blur"] == 3.5 and seen["z"] == [7, 1]
    base = fx_runner.example_scene((960, 540), 1.0)["layers"][0]["opacity"]
    assert seen["fx"][0] == pytest.approx(round(base * 0.5, 4))


# -- face and hand tracks, secondary ------------------------------------------------------------------------------------

def facehand_folder(p, lipsync_offset=0):
    cues = {"mouthCues": [{"start": 0.0, "end": 0.5, "value": "X"}, {"start": 0.5, "end": 1.0, "value": "D"},
                          {"start": 1.0, "end": 1.5, "value": "B"}, {"start": 1.5, "end": 2.5, "value": "X"}]}
    doc = face_hand.build_document(60, 24.0, (960, 540), "char_01", rhubarb=cues, lipsync_offset=lipsync_offset,
                                   lipsync_raw="char_01_lipsync.rhubarb.json")
    folder = p / "shots" / SHOT / "motion" / "facehand_v001"
    folder.mkdir(parents=True)
    (folder / "face_hand_tracks.json").write_text(json.dumps(doc))
    (folder / "char_01_lipsync.rhubarb.json").write_text(json.dumps(cues))
    (folder / "report.json").write_text(json.dumps({"channels": face_hand.report_for(doc, "char_01")}))
    return doc


def test_the_lipsync_offset_retimes_the_mouth_from_the_raw_rhubarb_file(g3):
    base = facehand_folder(g3)
    assert gate3.effective_face_hand(g3, SHOT) == base                               # no tweak: the file as built
    gate3.set_tweaks(g3, SHOT, lipsync_offset_frames=4)
    moved = gate3.effective_face_hand(g3, SHOT)
    mb, mm = base["characters"]["char_01"]["mouth"], moved["characters"]["char_01"]["mouth"]
    assert mm["offset_frames"] == 4 and mb["offset_frames"] == 0
    assert face_hand.expand(mm, 60) == face_hand.mouth_from_rhubarb(face_hand.read_rhubarb(json.loads(
        (g3 / "shots" / SHOT / "motion" / "facehand_v001" / "char_01_lipsync.rhubarb.json").read_text())), 60, 24.0, 4)
    assert face_hand.expand(mm, 60) != face_hand.expand(mb, 60)
    assert contracts.validate_face_hand_tracks(moved) == []
    assert gate3.effective_face_hand(g3, SHOT)["characters"]["char_01"]["mouth"]["offset_frames"] == 4
    (g3 / "shots" / SHOT / "motion" / "facehand_v001" / "char_01_lipsync.rhubarb.json").unlink()
    with pytest.raises(UserError, match="does not apply"):
        gate3.effective_face_hand(g3, SHOT)
    assert {c["id"]: c["state"] for c in gate3.checks(g3, SHOT)}["lipsync"] == "manual"


def test_a_flickering_sprite_swap_fails_the_check(g3):
    facehand_folder(g3)
    assert g3states(g3)["swaps"] == "pass"
    report = g3 / "shots" / SHOT / "motion" / "facehand_v001" / "report.json"
    doc = json.loads(report.read_text())
    doc["channels"]["mouth"]["short_runs"] = 3
    report.write_text(json.dumps(doc))
    got = {c["id"]: c for c in gate3.checks(g3, SHOT)}
    assert got["swaps"]["state"] == "fail" and "mouth has 3 short run(s)" in got["swaps"]["detail"]


def test_a_failed_rig_preview_blocks_and_a_missing_one_blocks_when_there_are_parts(proj, fake_model, monkeypatch):
    gate1.approve(proj, SHOT, camera_intent=TRUCK)
    make_assets(proj)
    gate2.approve(proj, SHOT)
    (proj / "shots" / SHOT / "layers" / "parts_v001").mkdir()
    got = {c["id"]: c for c in gate3.checks(proj, SHOT)}
    assert got["rig"]["state"] == "missing" and got["rig"]["required"] and "lve rig-preview" in got["rig"]["detail"]
    folder = proj / "shots" / SHOT / "preview" / "rig_v001"
    folder.mkdir(parents=True)
    channels = {"torso": {"keys": 5, "max_velocity_jump": 0.2, "pass_through_keys": 3, "stalled_keys": 2}}
    (folder / "report.json").write_text(json.dumps({"frames": 72, "passed": False, "smoothness": {"channels": channels, "passed": False},
                                                    "joint_gaps": {"worst_missing_px": 14, "passed": False}}))
    got = {c["id"]: c for c in gate3.checks(proj, SHOT)}
    assert got["rig"]["state"] == "fail" and "2 stalled key(s), worst joint gap 14 px" in got["rig"]["detail"]
    assert got["limb_order"]["state"] == "manual"


def test_changing_secondary_stiffness_needs_a_new_bake_and_rebake_does_it(tmp_path, monkeypatch):
    project = figure.write_project(tmp_path / "fig")
    parts.split_shot(project, SHOT, landmarks=figure.landmarks(figure.rest_joints()))
    mdir = project / "shots" / SHOT / "motion" / "v001"
    mdir.mkdir(parents=True)
    (mdir / "motion_keyframes.json").write_text(json.dumps(pose.build_document(figure.walk(48), (figure.W, figure.H), 24.0)))
    chains = {"hair_l": {"parent": "head", "nodes": [[190.0, 100.0], [186.0, 130.0], [184.0, 160.0]], "inertia": 1.0}}
    monkeypatch.setattr(secondary, "chains_from_manifest", lambda *a, **k: copy.deepcopy(chains))
    monkeypatch.setattr(gate3, "latest_tweaks", lambda p, s: {"secondary": {"hair_l": {"stiffness": 0.2, "damping": 0.3}}})
    first = gate3.rebake_secondary(project, SHOT, note="stiffer")
    doc = json.loads((project / first["folder"] / "secondary_motion.json").read_text())
    assert doc["params"]["hair_l"]["stiffness"] == 0.2 and doc["params"]["hair_l"]["damping"] == 0.3 and first["new_version"]
    assert not gate3.rebake_secondary(project, SHOT)["new_version"]                  # the same tweaks: the same bake, reused
    ev = [e for e in read_history(project) if e["event"] == "gate_3_rebake"]
    assert len(ev) == 2 and ev[0]["note"] == "stiffer" and ev[0]["new_version"] is True and ev[1]["new_version"] is False


def test_a_stale_secondary_bake_blocks_until_it_is_baked_again(g3, monkeypatch):
    folder = g3 / "shots" / SHOT / "motion" / "secondary_v001"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps({"chains": {"hair": {"max_offset_px": 4.0}}}))
    (folder / "secondary_motion.json").write_text(json.dumps({"params": {"hair": {"stiffness": 0.01, "damping": 0.05}}}))
    assert g3states(g3)["secondary"] == "pass"
    gate3.set_tweaks(g3, SHOT, secondary={"hair": {"stiffness": 0.3}})
    got = {c["id"]: c for c in gate3.checks(g3, SHOT)}
    assert got["secondary"]["state"] == "missing" and got["secondary"]["required"] and "bake again" in got["secondary"]["detail"]
    (folder / "secondary_motion.json").write_text(json.dumps({"params": {"hair": {"stiffness": 0.3, "damping": 0.05}}}))
    assert g3states(g3)["secondary"] == "pass"


# -- the common plumbing -----------------------------------------------------------------------------------------------

def test_records_are_created_exclusively(tmp_path):
    folder = tmp_path / "gates"
    a = common.write_new_json(folder, "gate_9", {"n": 1})
    b = common.write_new_json(folder, "gate_9", {"n": 2})
    assert (a.name, b.name) == ("gate_9_v001.json", "gate_9_v002.json") and json.loads(a.read_text()) == {"n": 1}
    with pytest.raises(FileExistsError):
        open(a, "x").close()
    assert common.next_number(folder, "gate_9") == 3 and common.next_number(tmp_path / "none", "gate_9") == 1
    f1, f2 = common.new_folder(tmp_path, "look_v"), common.new_folder(tmp_path, "look_v")
    assert (f1.name, f2.name) == ("look_v001", "look_v002") and common.latest_folder(tmp_path, "look_v") == f2


def test_status_lines(proj):
    assert common.status_line(proj, SHOT, 1) == "⏳ Not approved yet."
    gate1.approve(proj, SHOT, camera_intent=TRUCK, note="ok")
    assert common.status_line(proj, SHOT, 1).startswith("✅ Approved") and common.status_line(proj, SHOT, 1).endswith("— ok")


# -- the screen --------------------------------------------------------------------------------------------------------

def test_the_screen_builds_with_all_four_gates(proj):
    from layered_engine.gui import gate0_app, gates_app

    app = gate0_app.build_app(proj)
    labels = [b.label for b in app.blocks.values() if type(b).__name__ == "Tab"]
    assert labels == ["Gate 0 · intake", "Gate 1 · first frame", "Gate 2 · cutouts & plate", "Gate 3 · motion preview"]
    assert gates_app.selected_ids(proj) == ["shot_001", "shot_002", "shot_005", "shot_006"]


def test_the_screen_says_so_when_no_shot_is_going_on(proj):
    from layered_engine.gui import gate0_app

    doc = read_shots(proj)
    for s in doc["shots"]:
        s["status"] = "rejected"
        s.pop("override", None)
        s.pop("storyboard", None)
    write_shots(proj, doc)
    app = gate0_app.build_app(proj)
    assert "Gates 1-3" in [b.label for b in app.blocks.values() if type(b).__name__ == "Tab"]


def test_check_rows_and_status_text_are_readable(proj):
    from layered_engine.gui import gates_app

    rows = gates_app.check_rows([{"id": "a", "label": "Cutouts", "state": "fail", "detail": "no character", "required": True},
                                 {"id": "b", "label": "Shift", "state": "manual", "detail": "look", "required": False}])
    assert rows == [["Cutouts", "❌ fail", "no character"], ["Shift (advisory)", "👁 look yourself", "look"]]
    assert gates_app.blockers_text([]) == "_Nothing blocks approval._" and "- x" in gates_app.blockers_text(["x"])
    assert gates_app.status_text(proj, SHOT, 1, "not approved") == "⏳ Not approved yet."
    assert "Changed since" in gates_app.status_text(proj, SHOT, 1, "changed")
