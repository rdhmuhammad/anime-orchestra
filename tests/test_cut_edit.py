"""Gate 0 cut editing (TASK-033): move, merge and split cuts; only the shots that changed are re-analysed."""
import json

import pytest

from layered_engine import contracts, media
from layered_engine.errors import UserError
from layered_engine.gates import gate0
from layered_engine.intake.shots import read_shots
from layered_engine.project import read_history


@pytest.fixture
def proj(proj_copy):
    return proj_copy


def by_id(p):
    return {s["id"]: s for s in read_shots(p)["shots"]}


def events(p, name):
    return [e for e in read_history(p) if e["event"] == name]


@pytest.fixture
def frame_reads(monkeypatch):
    """Record (start, stop) of every proxy read made through media.iter_frames."""
    calls = []
    real = media.iter_frames

    def spy(path, gray=False, start=0, stop=None):
        calls.append((start, stop))
        return real(path, gray=gray, start=start, stop=stop)

    monkeypatch.setattr(media, "iter_frames", spy)
    return calls


def test_split_creates_a_shot_and_reanalyses_only_the_two_parts(proj, frame_reads):
    gate0.approve(proj)
    before = by_id(proj)
    res = gate0.split_shot(proj, "shot_002", 90, "two different poses")
    assert res["new_shot"] == "shot_007" and res["affected"] == ["shot_002", "shot_007"]

    doc = read_shots(proj)
    assert [(s["id"], s["start_f"], s["end_f"]) for s in doc["shots"]] == [
        ("shot_001", 0, 59), ("shot_002", 60, 89), ("shot_007", 90, 119), ("shot_003", 120, 179),
        ("shot_004", 180, 239), ("shot_005", 240, 299), ("shot_006", 300, 359)]
    assert {"f": 90, "hash_confirmed": False, "edited": True} in doc["cuts"]
    assert contracts.validate_shots(doc) == []
    after = by_id(proj)
    for sid in ("shot_001", "shot_003", "shot_004", "shot_005", "shot_006"):
        assert after[sid] == before[sid], f"{sid} must not be touched"
    for sid in ("shot_002", "shot_007"):
        assert after[sid]["camera"] and after[sid]["holds"] and after[sid]["storyboard"][0]["f"] >= after[sid]["start_f"]
    # nothing outside shot_002 (frames 60-119) was decoded
    assert frame_reads and all(a >= 60 and b is not None and b <= 120 for a, b in frame_reads), frame_reads
    # queue and holds follow the new structure; the approval is gone; the edit is logged
    assert "shot_007" in gate0.read_queue(proj)["chunks"][0]["shots"]
    hold_of = json.loads((proj / "intake" / "holds.json").read_text())["hold_of"]
    assert len(hold_of) == 360 and hold_of[90] == 90       # a hold never spans the new cut
    assert not gate0.is_approved(proj)
    (ev,) = events(proj, "gate_0_cut_edit")
    assert ev["action"] == "split" and ev["note"] == "two different poses" and ev["new_shot"] == "shot_007"


def test_move_cut(proj, frame_reads):
    before = by_id(proj)
    res = gate0.move_cut(proj, "shot_003", 110)
    assert res["affected"] == ["shot_002", "shot_003"]
    doc = read_shots(proj)
    ids = {s["id"]: (s["start_f"], s["end_f"]) for s in doc["shots"]}
    assert ids["shot_002"] == (60, 109) and ids["shot_003"] == (110, 179)
    assert {"f": 110, "hash_confirmed": False, "edited": True} in doc["cuts"] and all(c["f"] != 120 for c in doc["cuts"])
    assert contracts.validate_shots(doc) == []
    for sid in ("shot_001", "shot_004", "shot_005", "shot_006"):
        assert by_id(proj)[sid] == before[sid]
    assert frame_reads and all(a >= 60 and b <= 180 for a, b in frame_reads)
    assert events(proj, "gate_0_cut_edit")[0]["action"] == "move"
    assert events(proj, "gate_0_cut_edit")[0]["previous"] == 120


def test_merge_removes_the_cut(proj, frame_reads):
    before = by_id(proj)
    res = gate0.merge_shots(proj, "shot_006", "was one shot")
    assert res["merged_into"] == "shot_005" and res["affected"] == ["shot_005"]
    doc = read_shots(proj)
    assert [s["id"] for s in doc["shots"]] == ["shot_001", "shot_002", "shot_003", "shot_004", "shot_005"]
    assert (doc["shots"][-1]["start_f"], doc["shots"][-1]["end_f"]) == (240, 359)
    assert all(c["f"] != 300 for c in doc["cuts"])
    assert contracts.validate_shots(doc) == []
    for sid in ("shot_001", "shot_002", "shot_003", "shot_004"):
        assert by_id(proj)[sid] == before[sid]
    assert all(a >= 240 for a, _ in frame_reads)
    assert not any("shot_006" in c["shots"] for c in gate0.read_queue(proj)["chunks"])
    assert events(proj, "gate_0_cut_edit")[0]["into"] == "shot_005"


def test_overrides_and_picks_survive_elsewhere_and_follow_the_shot(proj):
    gate0.override_rejection(proj, "shot_004", "keep")
    gate0.set_storyboard_frame(proj, "shot_005", 270)           # hand-picked, will be in the untouched shot
    gate0.set_storyboard_frame(proj, "shot_002", 100)           # hand-picked, inside the split-off second part
    gate0.override_rejection(proj, "shot_003", "also keep")
    res = gate0.split_shot(proj, "shot_003", 150, "split a rejected, overridden shot")
    after = by_id(proj)
    assert after["shot_004"]["override"] and after["shot_004"]["override_note"] == "keep"
    assert after["shot_005"]["storyboard"][0]["f"] == 270 and after["shot_005"]["storyboard"][0]["chosen_by"] == "user"
    assert after["shot_002"]["storyboard"][0]["f"] == 100
    # both halves of the overridden shot are still rejected (fast pan) and inherit the override
    for sid in ("shot_003", res["new_shot"]):
        assert after[sid]["status"] == "rejected" and after[sid]["override"] and after[sid]["override_note"] == "also keep"
        assert after[sid]["storyboard"]
    queue = gate0.read_queue(proj)["chunks"][0]["shots"]
    assert "shot_003" in queue and res["new_shot"] in queue


def test_hand_picked_frame_outside_the_new_range_is_dropped(proj):
    gate0.set_storyboard_frame(proj, "shot_002", 100)
    res = gate0.split_shot(proj, "shot_002", 90)
    assert "shot_002" in res["picks_dropped"]            # frame 100 now belongs to the new shot
    after = by_id(proj)
    assert after["shot_002"]["storyboard"][0]["f"] < 90 and "chosen_by" not in after["shot_002"]["storyboard"][0]
    gate0.set_storyboard_frame(proj, "shot_001", 20)
    gate0.move_cut(proj, "shot_002", 70)                 # shot_001 grows: its pick at 20 stays
    assert by_id(proj)["shot_001"]["storyboard"][0]["f"] == 20


def test_merging_two_rejected_shots_keeps_the_override(proj):
    gate0.override_rejection(proj, "shot_004", "mine")
    res = gate0.merge_shots(proj, "shot_004")
    assert res["merged_into"] == "shot_003"
    s = by_id(proj)["shot_003"]
    assert (s["start_f"], s["end_f"]) == (120, 239)
    assert s["override"] == (s["status"] == "rejected")


def test_rules(proj):
    with pytest.raises(UserError, match="first shot"):
        gate0.merge_shots(proj, "shot_001")
    with pytest.raises(UserError, match="first shot"):
        gate0.move_cut(proj, "shot_001", 5)
    with pytest.raises(UserError, match="already at frame 120"):
        gate0.move_cut(proj, "shot_003", 120)
    with pytest.raises(UserError, match="must stay between"):
        gate0.move_cut(proj, "shot_003", 60)
    with pytest.raises(UserError, match="must stay between"):
        gate0.move_cut(proj, "shot_003", 179)
    with pytest.raises(UserError, match="split shot_002 between"):
        gate0.split_shot(proj, "shot_002", 60)
    with pytest.raises(UserError, match="split shot_002 between"):
        gate0.split_shot(proj, "shot_002", 119)
    with pytest.raises(UserError, match="unknown shot"):
        gate0.merge_shots(proj, "shot_099")
    assert not events(proj, "gate_0_cut_edit")           # refused edits leave no trace and change nothing
    assert [s["id"] for s in read_shots(proj)["shots"]] == [f"shot_{n:03d}" for n in range(1, 7)]


def test_edit_then_approve(proj):
    gate0.split_shot(proj, "shot_001", 30)
    plan = gate0.approve(proj, "after editing")
    assert "shot_007" in plan["chunks"][0]["shots"] and gate0.is_approved(proj)
    assert (proj / "shots" / "shot_007" / "gates" / "gate_0_v001.json").is_file()


def test_gui_follows_the_edit(proj):
    from layered_engine.gui import gate0_app

    gate0_app.build_app(proj)
    gate0.split_shot(proj, "shot_002", 90)
    rows = gate0_app.table_rows(read_shots(proj))
    assert [r[0] for r in rows][1:3] == ["shot_002", "shot_007"] and rows[2][1] == "90–119"
    info, sb_img, slider, preview = gate0_app.shot_details(proj, "shot_007")
    assert info.startswith("### shot_007") and sb_img is not None and preview is not None
