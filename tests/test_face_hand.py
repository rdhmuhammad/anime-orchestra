"""TASK-027 (Phase 2c done test): a 5 s English line gives mouths on 2s, seeded blinks and no hand flicker."""

import copy
import json
import sys
import textwrap

import numpy as np
import pytest

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.motion import face_hand as fh

FPS = 24.0
FRAMES = 120                                  # 5 s
SIZE = (480, 270)


# -- synthetic hands ---------------------------------------------------------------------------------------------------

BASES = {"thumb": (0.44, 0.76), "index": (0.45, 0.64), "middle": (0.50, 0.62), "ring": (0.55, 0.64), "pinky": (0.60, 0.67)}
DIRS = {"thumb": -150.0, "index": -100.0, "middle": -90.0, "ring": -80.0, "pinky": -70.0}   # degrees, image y points down


def hand(bends: dict | float, wrist_deg: float = 0.0) -> np.ndarray:
    """(21, 3) landmarks of a hand with each finger's joints bent by `bends[finger]` degrees (a number bends all of them)."""
    pts = np.zeros((21, 3))
    pts[0] = (0.5, 0.8, 0.0)
    for k, name in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        bend = bends if isinstance(bends, (int, float)) else bends[name]
        x, y = BASES[name]
        ang = np.radians(DIRS[name])
        first = 1 + 4 * k if name == "thumb" else 1 + 4 * k      # landmark index of the knuckle (CMC for the thumb)
        for j in range(4):
            pts[first + j, :2] = (x, y)
            x, y = x + 0.05 * np.cos(ang), y + 0.05 * np.sin(ang)
            ang += np.radians(bend)
    if wrist_deg:
        c, s = np.cos(np.radians(wrist_deg)), np.sin(np.radians(wrist_deg))
        rel = pts[:, :2] - pts[0, :2]
        pts[:, :2] = pts[0, :2] + rel @ np.array([[c, s], [-s, c]])
    return pts


POSES = {"open": 0.0, "relaxed": 25.0, "fist": 85.0,
         "point": {"thumb": 85.0, "index": 0.0, "middle": 85.0, "ring": 85.0, "pinky": 85.0}}


def library():
    return {name: fh.hand_features(hand(b)).tolist() for name, b in POSES.items()}


def noisy_transition(n=90, sigma=0.006, seed=3):
    """relaxed for 20 frames, a slow close into a fist over 40 frames, fist for the rest: a classifier on raw frames dithers."""
    rng = np.random.default_rng(seed)
    out = []
    for f in range(n):
        t = np.clip((f - 20) / 40.0, 0, 1)
        out.append(hand(25.0 + 60.0 * t) + np.hstack([rng.normal(0, sigma, (21, 2)), np.zeros((21, 1))]))
    return np.array(out)


# -- the sprite-swap classifier ---------------------------------------------------------------------------------------------

def test_hand_features_tell_an_open_hand_from_a_fist():
    open_, fist = fh.hand_features(hand(0.0)), fh.hand_features(hand(85.0))
    assert open_.shape == (8,) and (open_[:5] < 0.05).all() and (fist[:5] > 0.35).all()
    assert np.linalg.norm(open_[5:]) == pytest.approx(1.0)
    assert np.isnan(fh.hand_features(np.full((21, 3), np.nan))).all()


def test_hysteresis_needs_a_clearly_closer_sprite_and_a_held_one():
    refs = {"a": [0.0], "b": [1.0]}
    # 0.55 is nearer to b, but only just: 0.45 is not <= 0.8 * 0.55 -> stays on a ; 0.9 is clearly closer -> switch
    x = [0.0, 0.0, 0.0, 0.55, 0.55, 0.9, 0.9]
    assert fh.classify(np.array(x).reshape(-1, 1), refs, 0.8, 3) == ["a"] * 5 + ["b"] * 2
    # the sprite on screen has to have been shown min_hold frames
    assert fh.classify(np.array([0.0, 1.0, 1.0, 1.0, 1.0]).reshape(-1, 1), refs, 0.8, 3) == ["a", "a", "a", "b", "b"]
    assert fh.classify(np.array([0.0, 1.0, 1.0, 1.0, 1.0]).reshape(-1, 1), refs, 0.8, 1) == ["a", "b", "b", "b", "b"]


def test_missing_readings_keep_the_sprite_on_screen():
    refs = {"a": [0.0], "b": [1.0]}
    x = np.array([np.nan, np.nan, 1.0, np.nan, np.nan, np.nan, np.nan, 0.0, 0.0]).reshape(-1, 1)
    assert fh.classify(x, refs, 0.8, 3) == ["b"] * 7 + ["a"] * 2


def test_a_noisy_slow_close_flickers_without_hysteresis_and_is_clean_with_it():
    feats = fh.hand_feature_track(noisy_transition())
    plain = fh.flicker(fh.nearest(feats, library()), fh.HAND_MIN_HOLD)
    held = fh.classify(feats, library())
    clean = fh.flicker(held, fh.HAND_MIN_HOLD)
    assert plain["short_runs"] >= 2 and plain["flips"] >= 1                  # the problem is real
    assert clean["short_runs"] == 0 and clean["flips"] == 0                  # and gone
    assert held[0] == "relaxed" and held[-1] == "fist"
    assert clean["switches"] <= 2


def test_the_wrist_turns_smoothly_as_a_continuous_channel():
    lms = np.array([hand(25.0, wrist_deg=40.0 * min(f, 30) / 30.0) for f in range(60)])
    ch = fh.wrist_channel(lms, (1, 1))
    assert ch["interpolation"] == "catmull-rom" and len(ch["keys"]) < 20
    assert abs(ch["keys"][0]["v"]) < 1.0 and abs(abs(ch["keys"][-1]["v"]) - 40.0) < 1.5      # sign follows the image's y-down axis


# -- eyes ------------------------------------------------------------------------------------------------------------------

def test_procedural_blinks_are_seeded_five_frames_long_and_two_to_six_seconds_apart():
    labels, starts = fh.procedural_blinks(600, FPS, 1729)
    assert (labels, starts) == fh.procedural_blinks(600, FPS, 1729)
    assert fh.procedural_blinks(600, FPS, 1730)[1] != starts
    assert starts and labels[0] == "open" and labels[starts[0] - 1] == "open"
    for s in starts:
        assert tuple(labels[s:s + 5]) == fh.BLINK_PATTERN
    gaps = [(b - (a + 5)) / FPS for a, b in zip(starts, starts[1:])]
    assert all(2.0 - 1 / FPS <= g <= 6.0 + 1 / FPS for g in gaps) and 2.0 <= starts[0] / FPS <= 6.0 + 1 / FPS


def test_blinks_from_blendshapes_do_not_flutter():
    rng = np.random.default_rng(0)
    scores = np.concatenate([np.full(20, 0.05), np.full(6, 0.95), np.full(20, 0.05), np.full(30, 0.5)]) + rng.normal(0, 0.08, 76)
    labels = fh.blink_labels_from_blendshapes(np.clip(scores, 0, 1))
    assert labels[:15] == ["open"] * 15 and "closed" in labels[20:28] and labels[40:46] == ["open"] * 6
    assert fh.flicker(labels, fh.EYE_MIN_HOLD)["short_runs"] == 0


# -- mouth -----------------------------------------------------------------------------------------------------------------

def line():
    """A made-up 5 s Rhubarb result: syllable-length cues, some shorter than two frames."""
    shapes = "XBCDCBEFCDBXGHCDAXBCDCBDAX"
    cues, t = [], 0.0
    rng = np.random.default_rng(5)
    for i, v in enumerate(shapes):
        d = 5.0 / len(shapes) * (0.3 if i in (3, 8, 14) else 1.0 + 0.2 * rng.random())       # three cues are only ~2 frames
        cues.append({"start": round(t, 3), "end": round(t + d, 3), "value": v})
        t += d
    cues[-1]["end"] = 5.0
    return {"metadata": {"duration": 5.0}, "mouthCues": cues}


def test_the_rhubarb_table_maps_every_letter_to_an_anime_mouth():
    assert fh.RHUBARB_TO_ANIME == {"A": "closed", "B": "small", "C": "mid", "D": "wide", "E": "mid_round", "F": "o_small",
                                   "G": "small", "H": "mid", "X": "closed"}
    cues = [{"start": i * 0.5, "end": i * 0.5 + 0.5, "value": v} for i, v in enumerate("ABCDEFGHX")]
    got = fh.mouth_from_rhubarb(cues, 108, FPS)
    assert [got[int(i * 12)] for i in range(9)] == [fh.RHUBARB_TO_ANIME[v] for v in "ABCDEFGHX"]


def test_mouths_change_only_on_even_frames_and_are_held_two_frames():
    mouth = fh.mouth_from_rhubarb(fh.read_rhubarb(line()), FRAMES, FPS)
    rs = fh.runs(mouth)
    assert len(rs) > 8 and set(mouth) <= set(fh.MOUTHS)
    assert all(f % 2 == 0 for f, _, _ in rs) and all(n >= 2 for _, n, _ in rs[:-1])
    assert mouth[0] == "closed" and mouth[-1] == "closed"


def test_on_ones_still_holds_two_frames_by_absorbing_the_blip():
    cues = [{"start": 0.0, "end": 0.5, "value": "C"}, {"start": 0.5, "end": 0.5 + 1 / 24, "value": "D"}, {"start": 0.5 + 1 / 24, "end": 1.5, "value": "B"}]
    got = fh.mouth_from_rhubarb(cues, 36, FPS, step=1)
    assert [n for _, n, _ in fh.runs(got)[:-1]] and min(n for _, n, _ in fh.runs(got)[:-1]) >= 2 and "wide" not in got


def test_lipsync_offset_delays_the_mouth():
    cues = [{"start": 1.0, "end": 2.0, "value": "D"}]
    a = fh.mouth_from_rhubarb(cues, 72, FPS, 0)
    b = fh.mouth_from_rhubarb(cues, 72, FPS, 4)
    assert a.index("wide") == 24 and b.index("wide") == 28


def test_a_broken_rhubarb_file_is_a_readable_error():
    with pytest.raises(UserError, match="mouthCues"):
        fh.read_rhubarb({"metadata": {}})
    with pytest.raises(UserError, match="mouth shape"):
        fh.read_rhubarb({"mouthCues": [{"start": 0, "end": 1, "value": "Z"}]})


def test_jaw_tracking_is_the_fallback_without_audio():
    t = np.arange(FRAMES)
    jaw = np.where((t // 12) % 2 == 1, 0.8, 0.02)
    mouth = fh.mouth_from_blendshapes(jaw, np.zeros(FRAMES), np.zeros(FRAMES))
    assert set(mouth) == {"closed", "wide"} and all(f % 2 == 0 for f, _, _ in fh.runs(mouth))
    round_ = fh.mouth_from_blendshapes(np.full(FRAMES, 0.3), np.zeros(FRAMES), np.full(FRAMES, 0.9))
    assert set(round_) == {"o_small"}


def test_running_rhubarb_reads_its_json(tmp_path):
    fake = tmp_path / "fake_rhubarb.py"
    fake.write_text(textwrap.dedent("""
        import json, sys
        a = sys.argv
        assert "-f" in a and a[a.index("-f") + 1] == "json" and a[-1].endswith(".wav")
        json.dump({"mouthCues": [{"start": 0, "end": 1, "value": "D" if "-d" in a else "B"}]}, open(a[a.index("-o") + 1], "w"))
    """))
    wav = tmp_path / "line.wav"
    wav.write_bytes(b"RIFF")
    txt = tmp_path / "line.txt"
    txt.write_text("hello")
    cmd = [sys.executable, str(fake)]
    assert fh.run_rhubarb(wav, None, cmd)["mouthCues"][0]["value"] == "B"
    assert fh.run_rhubarb(wav, txt, cmd)["mouthCues"][0]["value"] == "D"
    with pytest.raises(UserError, match="no audio"):
        fh.run_rhubarb(tmp_path / "missing.wav", None, cmd)
    broken = tmp_path / "broken.py"
    broken.write_text("import sys; sys.exit(3)")
    with pytest.raises(UserError, match="failed"):
        fh.run_rhubarb(wav, None, [sys.executable, str(broken)])


def test_a_missing_rhubarb_says_how_to_get_it(monkeypatch):
    monkeypatch.delenv(fh.ENV_RHUBARB, raising=False)
    monkeypatch.setattr(fh.shutil, "which", lambda name: None)
    with pytest.raises(UserError, match="not installed"):
        fh.rhubarb_command()


# -- the whole track: Phase 2c done test ---------------------------------------------------------------------------------------

def make_doc(**kw):
    lms = noisy_transition(FRAMES)
    return fh.build_document(FRAMES, FPS, SIZE, "char_01", hands={"hand_r": lms}, library={"hand_r": library()}, rhubarb=line(),
                             blink_seed=1729, **kw)


def test_five_second_line_has_mouths_on_twos_seeded_blinks_and_no_hand_flicker():
    doc = make_doc()
    assert contracts.validate_face_hand_tracks(doc) == []
    rep = fh.report_for(doc, "char_01")
    assert rep["mouth"]["all_on_twos"] and rep["mouth"]["shortest_hold"] >= 2 and rep["mouth"]["short_runs"] == 0
    assert rep["blinks"] >= 1 and doc["characters"]["char_01"]["blink_seed"] == 1729
    assert fh.procedural_blinks(FRAMES, FPS, 1729)[1] == doc["characters"]["char_01"]["blink_starts"]
    assert rep["eye_l"]["short_runs"] == 0 and rep["eye_l"]["switches"] >= 2
    assert doc["characters"]["char_01"]["eye_l"] == doc["characters"]["char_01"]["eye_r"]
    hand_ = doc["characters"]["char_01"]["hand_r"]
    assert rep["hand_r"] if "hand_r" in rep else True
    labels = fh.expand(hand_["pose_id"], FRAMES)
    flick = fh.flicker(labels, fh.HAND_MIN_HOLD)
    assert flick["short_runs"] == 0 and flick["flips"] == 0 and labels[0] == "relaxed" and labels[-1] == "fist"
    assert hand_["pose_id"]["min_hold"] == 3 and "wrist_rot" in hand_
    assert doc["characters"]["char_01"]["mouth"]["source"] == "rhubarb"


def test_the_same_inputs_make_the_same_tracks_and_a_new_seed_new_blinks():
    a, b = make_doc(), make_doc()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    other = fh.build_document(FRAMES, FPS, SIZE, rhubarb=line(), blink_seed=2)
    assert other["characters"]["char_01"]["eye_l"] != a["characters"]["char_01"]["eye_l"]


def test_audio_beats_jaw_tracking_when_both_exist():
    jaw = {"jawOpen": np.full(FRAMES, 0.8), "mouthFunnel": np.zeros(FRAMES), "mouthPucker": np.zeros(FRAMES)}
    doc = fh.build_document(FRAMES, FPS, SIZE, rhubarb=line(), jaw=jaw)
    assert doc["characters"]["char_01"]["mouth"]["source"] == "rhubarb" and any("audio wins" in n for n in doc["notes"])
    only_jaw = fh.build_document(FRAMES, FPS, SIZE, jaw=jaw)
    assert only_jaw["characters"]["char_01"]["mouth"]["source"] == "jawOpen"
    assert "closed" not in fh.expand(only_jaw["characters"]["char_01"]["mouth"], FRAMES)[4:]


def test_tracked_blinks_are_used_when_the_face_is_tracked():
    scores = np.zeros(FRAMES)
    scores[40:46] = 1.0
    doc = fh.build_document(FRAMES, FPS, SIZE, blink={"left": scores, "right": scores})
    eye = doc["characters"]["char_01"]["eye_l"]
    assert eye["source"] == "blendshape" and "blink_starts" not in doc["characters"]["char_01"]
    assert "closed" in fh.expand(eye, FRAMES)[40:46]


def test_no_audio_and_no_face_leaves_the_mouth_closed_with_a_note():
    doc = fh.build_document(FRAMES, FPS, SIZE)
    assert "mouth" not in doc["characters"]["char_01"] and any("mouth" in n for n in doc["notes"])


def test_mismatched_lengths_are_readable_errors():
    with pytest.raises(UserError, match="frames of landmarks"):
        fh.build_document(FRAMES, FPS, SIZE, hands={"hand_r": noisy_transition(10)}, library={"hand_r": library()})
    with pytest.raises(UserError, match="blink scores"):
        fh.build_document(FRAMES, FPS, SIZE, blink={"left": np.zeros(5), "right": np.zeros(5)})


def test_the_contract_catches_flicker_and_bad_sprites():
    doc = make_doc()
    track = lambda d: d["characters"]["char_01"]  # noqa: E731
    bad = copy.deepcopy(doc)
    track(bad)["hand_r"]["pose_id"]["keys"].insert(1, {"f": track(bad)["hand_r"]["pose_id"]["keys"][1]["f"] - 1, "v": "point"})
    assert any("under min_hold" in p for p in contracts.validate_face_hand_tracks(bad))
    bad = copy.deepcopy(doc)
    track(bad)["mouth"]["keys"][1]["f"] += 1
    assert any("multiples of 2" in p for p in contracts.validate_face_hand_tracks(bad))
    bad = copy.deepcopy(doc)
    track(bad)["mouth"]["keys"][1]["v"] = "banana"
    assert any("banana" in p for p in contracts.validate_face_hand_tracks(bad))
    bad = copy.deepcopy(doc)
    track(bad)["hand_r"]["pose_id"]["keys"][0]["v"] = "claw"
    assert any("claw" in p for p in contracts.validate_face_hand_tracks(bad))
    bad = copy.deepcopy(doc)
    track(bad)["eye_l"]["interpolation"] = "smoothstep"
    assert any("interpolation" in p for p in contracts.validate_face_hand_tracks(bad))
    bad = copy.deepcopy(doc)
    track(bad)["hand_r"]["wrist_rot"]["interpolation"] = "step"
    assert any("continuous" in p for p in contracts.validate_face_hand_tracks(bad))
    bad = copy.deepcopy(doc)
    track(bad)["mouth"]["keys"][0]["f"] = 2
    assert any("frame 0" in p for p in contracts.validate_face_hand_tracks(bad))


# -- project level ----------------------------------------------------------------------------------------------------------------

@pytest.fixture
def project(tmp_path):
    pdir = tmp_path / "proj"
    (pdir / "shots" / "shot_001").mkdir(parents=True)
    (pdir / "project.json").write_text(json.dumps({"version": 1, "name": "proj", "fps": 24,
                                                   "proxy": {"file": "proxy/p.mp4", "fps": 24, "width": SIZE[0], "height": SIZE[1]}}))
    shots = {"source": "x", "source_sha256": "0", "fps": 24, "analysis_res": [SIZE[0], SIZE[1]], "frames": FRAMES, "detector": {},
             "shots": [{"id": "shot_001", "start_f": 0, "end_f": FRAMES - 1, "status": "accepted"}]}
    (pdir / "intake").mkdir()
    (pdir / "intake" / "shots.json").write_text(json.dumps(shots))
    (pdir / "history.jsonl").write_text("")
    return pdir


def test_build_shot_writes_a_version_with_the_tracks_the_lipsync_and_a_report(project):
    capture = {"hand_r": noisy_transition(FRAMES), "eyeBlinkLeft": np.zeros(FRAMES), "eyeBlinkRight": np.zeros(FRAMES),
               "jawOpen": np.zeros(FRAMES), "mouthFunnel": np.zeros(FRAMES), "mouthPucker": np.zeros(FRAMES)}
    res = fh.build_shot(project, "shot_001", capture=capture, library={"hand_r": library()}, rhubarb=line())
    folder = project / res["folder"]
    assert res["folder"].endswith("facehand_v001")
    doc = json.loads((folder / "face_hand_tracks.json").read_text())
    assert contracts.validate_face_hand_tracks(doc) == [] and doc["lipsync_raw"] == "char_01_lipsync.rhubarb.json"
    assert json.loads((folder / doc["lipsync_raw"]).read_text())["mouthCues"]
    assert json.loads((folder / "report.json").read_text())["channels"]["mouth"]["all_on_twos"]
    assert fh.build_shot(project, "shot_001", capture=capture, library={"hand_r": library()}, rhubarb=line())["folder"].endswith("facehand_v002")


def test_build_shot_with_only_audio_needs_no_mediapipe(project):
    res = fh.build_shot(project, "shot_001", rhubarb=line())
    assert res["channels"]["mouth"]["all_on_twos"] and res["channels"]["blinks"] >= 1


def test_without_mediapipe_a_hand_request_says_how_to_get_it(project, monkeypatch):
    monkeypatch.delenv("LVE_POSE_PYTHON", raising=False)
    with pytest.raises(UserError, match="LVE_POSE_PYTHON"):
        fh.build_shot(project, "shot_001", library={"hand_r": library()})


def test_the_cli_and_the_check_command(project, tmp_path, capsys, monkeypatch):
    from pathlib import Path

    from layered_engine.cli import main

    monkeypatch.setattr(fh, "resolve_project", lambda arg: Path(arg))
    cues = tmp_path / "cues.json"
    cues.write_text(json.dumps(line()))
    assert main(["facehand", str(project), "shot_001", "--rhubarb-json", str(cues), "--blink-seed", "7"]) == 0
    out = capsys.readouterr().out
    assert "mouth" in out and "face_hand_tracks.json" in out
    written = next((project / "shots" / "shot_001" / "motion").glob("facehand_v*/face_hand_tracks.json"))
    assert main(["facehand-check", str(written)]) == 0
    broken = json.loads(written.read_text())
    broken["characters"]["char_01"]["mouth"]["keys"][1]["v"] = "banana"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(broken))
    assert main(["facehand-check", str(bad)]) == 2
