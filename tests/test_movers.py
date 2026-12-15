"""Big-mover flagging (TASK-035): a passing tram is flagged, ordinary shots and small objects are not."""
import json

import cv2
import numpy as np
import pytest

from layered_engine import contracts
from layered_engine.gates import gate0
from layered_engine.intake import camera_check, movers
from layered_engine.intake.shots import read_shots
from layered_engine.project import read_history

W, H = 427, 240


def _world(seed=3, width=W * 2):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur((rng.random((H, width)) * 255).astype(np.uint8), (5, 5), 0)


def _clip(n=70, pan=0.0, obj=None):
    """Frames of a textured world. `pan`: share of the frame width the camera pans over the clip.
    `obj`: (first, last, w, h, speed_px) of a rectangle with its own texture crossing the frame right to left."""
    world = _world()
    tex = np.tile((((np.arange(W) // 18) % 2) * 180 + 40).astype(np.uint8), (H, 1))   # a distinctly coloured body
    frames = []
    for k in range(n):
        x = int(round(k / (n - 1) * pan * W))
        f = world[:, x:x + W].copy()
        if obj and obj[0] <= k <= obj[1]:
            ow, oh = obj[2], obj[3]
            x0 = W - (k - obj[0]) * obj[4]
            y0 = (H - oh) // 2
            a, b = max(x0, 0), min(x0 + ow, W)
            if b > a:
                f[y0:y0 + oh, a:b] = tex[y0:y0 + oh, a - x0:b - x0]
        frames.append(f)
    return frames


def _flag(frames):
    m = camera_check.analyse_pairs(frames)
    return movers.detect_shot(frames, m["path"])


def test_a_tram_crossing_the_frame_is_flagged():
    found = _flag(_clip(obj=(8, 60, 260, 130, 10)))              # ~38% of the frame, crosses in ~52 frames
    assert len(found) == 1
    m = found[0]
    assert m["peak_area_pct"] > 25 and m["travel_pct"] > 30
    assert 8 <= m["start_f"] <= 20 and 45 <= m["end_f"] <= 62      # the run follows the visible object
    assert m["path"][0]["f"] == m["start_f"] and m["path"][-1]["f"] == m["end_f"]
    assert all(0 <= p["x"] <= 1 and 0 < p["w"] <= 1 for p in m["path"])
    assert m["path"][0]["x"] > m["path"][-1]["x"]                  # right to left


def test_ordinary_shots_are_not_flagged():
    assert _flag(_clip()) == []                                      # static
    assert _flag(_clip(pan=0.06)) == []                              # a 6% pan is stabilised away
    assert _flag(_clip(obj=(8, 60, 90, 50, 8))) == []                # a person-sized object (4% of the frame)


def test_pan_plus_tram_still_flags_only_the_tram():
    found = _flag(_clip(pan=0.06, obj=(8, 60, 260, 130, 10)))
    assert len(found) == 1 and found[0]["peak_area_pct"] > 20


def test_a_big_object_that_does_not_travel_is_not_flagged():
    frames = _clip()
    box = _clip(obj=(0, 0, 200, 120, 0))[0][60:180, 227:427]         # a static 'poster' patch
    for k in range(20, 45):                                          # big, present 25 frames, never moves
        frames[k][60:180, 227:427] = 255 - box
    assert _flag(frames) == []


def test_short_clips_and_missing_paths():
    frames = _clip(n=8)
    assert movers.detect_shot(frames, camera_check.analyse_pairs(frames)["path"]) == []
    assert movers.detect_shot(_clip(n=30), [None] * 30) == []


def test_synthetic_project_has_the_field_and_no_false_alarms(intake_done):
    pdir, _, result = intake_done
    doc = read_shots(pdir)
    for s in doc["shots"]:
        if contracts.selected(s):
            assert s["big_movers"] == [], s["id"]
        else:
            assert "big_movers" not in s
    assert doc["movers_check"]["min_area_pct"] == movers.MIN_AREA_PCT
    paths = camera_check.read_paths(pdir)
    assert set(paths["shots"]) == {s["id"] for s in doc["shots"]}
    assert contracts.validate_shots(doc) == []


def test_contract_checks_big_movers(intake_done):
    pdir, _, _ = intake_done
    doc = read_shots(pdir)
    good = {"id": "mover_1", "start_f": 70, "end_f": 90, "peak_area_pct": 20.0, "travel_pct": 30.0,
            "path": [{"f": 70, "x": 0.5, "y": 0.2, "w": 0.4, "h": 0.5}, {"f": 90, "x": 0.1, "y": 0.2, "w": 0.4, "h": 0.5}]}
    doc["shots"][1]["big_movers"] = [good]
    assert contracts.validate_shots(doc) == []
    doc["shots"][1]["big_movers"] = [{**good, "end_f": 500}]
    assert any("outside the shot" in e for e in contracts.validate_shots(doc))
    doc["shots"][1]["big_movers"] = [{**good, "path": [{"f": 10, "x": 0, "y": 0, "w": 1, "h": 1}]}]
    assert any("bad path" in e for e in contracts.validate_shots(doc))
    doc["shots"][1]["big_movers"] = [{"id": "m"}]
    assert any("missing" in e for e in contracts.validate_shots(doc))
    doc["shots"][1]["big_movers"] = []
    doc["shots"][2]["big_movers"] = []                               # shot_003 is rejected
    assert any("rejected shot has big_movers" in e for e in contracts.validate_shots(doc))


def test_override_checks_the_shot_and_undo_removes_the_field(proj_copy):
    gate0.override_rejection(proj_copy, "shot_003")
    shots = {s["id"]: s for s in read_shots(proj_copy)["shots"]}
    assert shots["shot_003"]["big_movers"] == [] and "big_movers" not in shots["shot_004"]
    assert contracts.validate_shots(read_shots(proj_copy)) == []
    gate0.undo_override(proj_copy, "shot_003")
    assert "big_movers" not in read_shots(proj_copy)["shots"][2]
    assert [e["flagged"] for e in read_history(proj_copy) if e["event"] == "intake_movers"][-1] == []


def test_gate0_shows_and_outlines_the_mover(proj_copy):
    from layered_engine.gui import gate0_app

    doc = read_shots(proj_copy)
    doc["shots"][1]["big_movers"] = [{"id": "mover_1", "start_f": 70, "end_f": 100, "peak_area_pct": 30.2,
                                      "travel_pct": 55.0, "path": [{"f": 70, "x": 0.6, "y": 0.2, "w": 0.3, "h": 0.5},
                                                                   {"f": 100, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.5}]}]
    (proj_copy / "intake" / "shots.json").write_text(json.dumps(doc))
    rows = gate0_app.table_rows(read_shots(proj_copy))
    assert gate0_app.TABLE_HEADERS[7] == "big mover" and rows[1][7] == "f70–100 (30%)" and rows[0][7] == "—"
    info, *_ = gate0_app.shot_details(proj_copy, "shot_002")
    assert "Big mover mover_1" in info and "3D prop" in info
    inside, outside = gate0_app.proxy_frame(proj_copy, 85), gate0_app.proxy_frame(proj_copy, 85, masks=False)
    assert (inside != outside).any()                                 # green outline drawn on a mover frame
    assert (gate0_app.proxy_frame(proj_copy, 30) == gate0_app.proxy_frame(proj_copy, 30, masks=False)).all()
