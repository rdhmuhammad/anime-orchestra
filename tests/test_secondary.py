"""TASK-026 (Phase 2b done test): the offset-from-rest Verlet bake. Frame 0 is exact, hair lags and settles, same hash = same bytes."""

import copy
import json

import numpy as np
import pytest

import figure
from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.layers import parts
from layered_engine.motion import pose, secondary

FPS = 24.0
NODES = [[200.0, 160.0], [200.0, 190.0], [200.0, 220.0], [200.0, 250.0], [200.0, 280.0]]      # a lock hanging from the neck


def rig_data():
    return {"size": (400, 520), "doc": {"rest_root": [0.5, 0.6], "character": "char_01"},
            "parts": {"torso": {"pivot_xy": [200.0, 310.0], "parent": None, "rest_angle_deg": -90.0},
                      "head": {"pivot_xy": [200.0, 160.0], "parent": "torso", "rest_angle_deg": 0.0}}}


def motion(keys_x, frames=96, head_keys=None):
    channels = {"root_x": {"interpolation": "catmull-rom", "unit": "frame_fraction", "keys": keys_x},
                "root_y": {"interpolation": "catmull-rom", "unit": "frame_fraction", "keys": [{"f": 0, "v": 0.6}, {"f": frames - 1, "v": 0.6}]},
                "torso": {"interpolation": "catmull-rom", "unit": "deg", "keys": [{"f": 0, "v": -90.0}, {"f": frames - 1, "v": -90.0}]},
                "head": {"interpolation": "catmull-rom", "unit": "deg",
                         "keys": head_keys or [{"f": 0, "v": 0.0}, {"f": frames - 1, "v": 0.0}]}}
    return {"version": 1, "fps": FPS, "duration_frames": frames, "characters": {"char_01": {"channels": channels}}}


def step_move(frames=96):
    """The character walks 0.1 of the frame to the right between frames 10 and 22, then stands still."""
    return motion([{"f": 0, "v": 0.5}, {"f": 10, "v": 0.5}, {"f": 22, "v": 0.6}, {"f": frames - 1, "v": 0.6}], frames)


def chain(**kw):
    return {"parent": "head", "nodes": NODES, **kw}


def bake(m=None, chains=None, seed=1729):
    return secondary.bake(rig_data(), m or step_move(), "char_01", chains or {"hair": chain()}, seed)


def mags(doc, cid="hair"):
    off = np.array(doc["chains"][cid]["offsets"])
    return np.hypot(off[..., 0], off[..., 1])


def test_frame_zero_offsets_are_exactly_zero():
    doc = bake()
    assert all(v == 0 for node in doc["chains"]["hair"]["offsets"][0] for v in node)
    assert all(str(v) == "0.0" for node in doc["chains"]["hair"]["offsets"][0] for v in node)        # not even -0.0


def test_frame_zero_is_zero_even_when_the_parent_is_moving_at_the_start():
    m = motion([{"f": 0, "v": 0.5}, {"f": 30, "v": 0.7}, {"f": 95, "v": 0.7}])
    assert (mags(bake(m))[0] == 0).all()


def test_a_character_that_never_moves_gives_a_motionless_bake():
    still = motion([{"f": 0, "v": 0.5}, {"f": 95, "v": 0.5}])
    assert not mags(bake(still)).any()


def test_hair_lags_then_settles_after_the_parent_stops():
    doc = bake()
    mag = mags(doc)
    peak = mag.max()
    assert peak > 2.0                                                  # it visibly lags the move
    assert 10 <= int(mag.max(axis=1).argmax()) <= 40                   # during / just after the move
    # the lock hangs back: the parent moves right (+x), the free end is pushed left
    off = np.array(doc["chains"]["hair"]["offsets"])
    assert off[:, -1, 0].min() < -2.0
    # ... and it comes to rest: nothing left at the end
    assert mag[-12:].max() < 0.02 * peak
    assert mag[-1].max() < 0.05
    assert (mag[:, 0] == 0).all()                                      # the pinned root never moves


def test_the_tip_swings_further_than_the_root_end():
    mag = mags(bake())
    assert mag.max(axis=0)[-1] > mag.max(axis=0)[1]


def test_a_head_turn_swings_the_lock_too():
    keys = [{"f": 0, "v": 0.0}, {"f": 8, "v": 0.0}, {"f": 14, "v": 25.0}, {"f": 30, "v": 25.0}, {"f": 95, "v": 25.0}]
    still = motion([{"f": 0, "v": 0.5}, {"f": 95, "v": 0.5}], head_keys=keys)
    assert mags(bake(still)).max() > 1.0


def test_the_same_inputs_give_byte_identical_bakes():
    a = secondary.dumps(bake(chains={"hair": chain(wind_scale=0.5)}))
    b = secondary.dumps(bake(chains={"hair": chain(wind_scale=0.5)}))
    assert a == b


def test_the_input_hash_changes_with_any_input_and_with_nothing_else():
    base = bake()
    assert base["input_hash"] == bake()["input_hash"]
    assert bake(chains={"hair": chain(stiffness=0.02)})["input_hash"] != base["input_hash"]
    assert bake(seed=7)["input_hash"] != base["input_hash"]
    moved = step_move()
    moved["characters"]["char_01"]["channels"]["root_x"]["keys"][2]["v"] = 0.61
    assert bake(moved)["input_hash"] != base["input_hash"]
    assert bake(chains={"other_name": chain()})["input_hash"] != base["input_hash"]


def test_wind_depends_on_the_seed_and_does_not_break_frame_zero():
    still = motion([{"f": 0, "v": 0.5}, {"f": 95, "v": 0.5}])
    a = bake(still, {"hair": chain(wind_scale=1.0)}, seed=1)
    b = bake(still, {"hair": chain(wind_scale=1.0)}, seed=2)
    assert mags(a).max() > 0.2 and a["chains"] != b["chains"]
    assert (mags(a)[0] == 0).all()
    assert not mags(bake(still, {"hair": chain(wind_scale=0.0)}), "hair").any()


def test_each_chain_has_its_own_wind():
    still = motion([{"f": 0, "v": 0.5}, {"f": 95, "v": 0.5}])
    doc = bake(still, {"a": chain(wind_scale=1.0), "b": chain(wind_scale=1.0)})
    assert doc["chains"]["a"]["offsets"] != doc["chains"]["b"]["offsets"]


def test_a_violent_step_input_does_not_explode():
    fast = motion([{"f": 0, "v": 0.2}, {"f": 3, "v": 0.2}, {"f": 4, "v": 0.9}, {"f": 5, "v": 0.9}, {"f": 95, "v": 0.9}])
    doc = bake(fast, {"hair": chain(stiffness=0.05, damping=0.02, inertia=1.0)})
    length = 120.0
    assert mags(doc).max() <= 2 * length                               # a chain cannot leave the disc it can reach
    assert np.isfinite(np.array(doc["chains"]["hair"]["offsets"])).all()
    assert secondary.segment_error(doc) < 1e-4                         # segments stay inextensible


def test_the_bend_limit_holds():
    doc = bake(chains={"hair": chain(max_bend_deg=10.0, inertia=1.0)})
    pos = np.array(NODES)[None] + np.array(doc["chains"]["hair"]["offsets"])
    seg = np.diff(pos, axis=1)
    ang = np.degrees(np.arctan2(seg[..., 1], seg[..., 0]))
    turn = (np.diff(ang, axis=1) + 180) % 360 - 180
    assert np.abs(turn).max() <= 10.0 + 1e-3
    first = (ang[:, 0] - 90.0 + 180) % 360 - 180                      # rest direction is straight down (+y)
    assert np.abs(first).max() <= 10.0 + 1e-3


def test_a_collider_keeps_the_chain_out_of_the_body():
    wall = {"a": [150.0, 150.0], "b": [150.0, 300.0], "radius": 12.0}  # a post just to the left of the lock
    free = mags(bake(chains={"hair": chain()}))
    doc = bake(chains={"hair": chain(colliders=[wall])})
    pos = np.array(NODES)[None] + np.array(doc["chains"]["hair"]["offsets"])
    assert (pos[:, 1:, 0] >= 150.0 + 12.0 - 1e-3).all()               # never inside the post
    assert free.max() > 0


def test_hand_keyed_override_curves_are_added_on_top():
    plain = np.array(bake()["chains"]["hair"]["offsets"])
    ov = chain(override_keys=[{"node": 4, "keys": [{"f": 40, "v": [0.0, 0.0]}, {"f": 50, "v": [6.0, 0.0]}, {"f": 60, "v": [0.0, 0.0]}]}])
    doc = bake(chains={"hair": ov})
    off = np.array(doc["chains"]["hair"]["offsets"])
    assert off[0].max() == 0 and off[0].min() == 0
    assert off[50, 4, 0] - plain[50, 4, 0] == pytest.approx(6.0, abs=1e-3)
    assert np.allclose(off[:35], plain[:35])


def test_an_override_that_moves_frame_zero_is_refused():
    with pytest.raises(UserError, match="frame 0"):
        bake(chains={"hair": chain(override_keys=[{"node": 2, "keys": [{"f": 0, "v": [3.0, 0.0]}]}])})


def test_the_bake_is_fast_enough_to_redo_at_gate_3():
    import time

    t0 = time.perf_counter()
    bake(chains={f"lock_{i}": chain() for i in range(4)})
    assert time.perf_counter() - t0 < 10.0


def test_bad_chains_are_readable_errors():
    with pytest.raises(UserError, match="parent"):
        bake(chains={"hair": {"nodes": NODES}})
    with pytest.raises(UserError, match="nodes"):
        bake(chains={"hair": chain(nodes=[[0, 0]])})
    with pytest.raises(UserError, match="not in the rig"):
        bake(chains={"hair": {**chain(), "parent": "tail"}})
    with pytest.raises(UserError, match="stiffness"):
        bake(chains={"hair": chain(stiffness=3)})
    with pytest.raises(UserError, match="no chains"):
        secondary.bake(rig_data(), step_move(), "char_01", {})
    odd = step_move()
    odd["fps"] = 25.0
    with pytest.raises(UserError, match="120 Hz"):
        bake(odd)


def test_the_document_matches_the_contract():
    doc = bake()
    assert contracts.validate_secondary_motion(doc) == []
    assert doc["substeps"] == 5 and doc["iterations"] == 8 and doc["precision"] == "float64"
    bad = copy.deepcopy(doc)
    bad["chains"]["hair"]["offsets"][0][2] = [1.0, 0.0]
    assert any("frame 0" in p for p in contracts.validate_secondary_motion(bad))
    bad = copy.deepcopy(doc)
    bad["chains"]["hair"]["offsets"][5][0] = [1.0, 0.0]
    assert any("pinned" in p for p in contracts.validate_secondary_motion(bad))
    bad = copy.deepcopy(doc)
    bad["input_hash"] = "md5:abc"
    assert any("input_hash" in p for p in contracts.validate_secondary_motion(bad))


# -- project level ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    project = figure.write_project(tmp_path_factory.mktemp("sec"))
    parts.split_shot(project, "shot_001", landmarks=figure.landmarks(figure.rest_joints()))
    doc = pose.build_document(figure.walk(48), (figure.W, figure.H), 24.0)
    mf = project / "motion.json"
    mf.write_text(json.dumps(doc))
    return project, mf


def test_the_project_bake_writes_a_version_and_reuses_it_for_identical_inputs(built):
    project, mf = built
    chains = {"hair_l": {"parent": "head", "nodes": [[190.0, 100.0], [186.0, 130.0], [184.0, 160.0]], "inertia": 1.0}}
    first = secondary.bake_project(project, "shot_001", chains, mf)
    path = project / first["folder"] / "secondary_motion.json"
    assert first["new_version"] and path.is_file() and first["folder"].endswith("secondary_v001")
    before = path.read_bytes()
    again = secondary.bake_project(project, "shot_001", chains, mf)
    assert not again["new_version"] and again["folder"] == first["folder"] and path.read_bytes() == before
    assert first["chains"]["hair_l"]["frame0_max_px"] == 0
    changed = secondary.bake_project(project, "shot_001", {"hair_l": {**chains["hair_l"], "stiffness": 0.03}}, mf)
    assert changed["new_version"] and changed["folder"].endswith("secondary_v002")
    doc = json.loads(path.read_text())
    assert doc["input_hash"] == first["input_hash"] and contracts.validate_secondary_motion(doc) == []


def test_the_cli_bakes_from_a_chains_file(built, tmp_path, capsys, monkeypatch):
    from layered_engine.cli import main

    project, mf = built
    monkeypatch.setattr(secondary, "resolve_project", lambda arg: __import__("pathlib").Path(arg))   # the figure project has no project.json
    chains = tmp_path / "chains.json"
    chains.write_text(json.dumps({"fringe": {"parent": "head", "nodes": [[200.0, 90.0], [200.0, 115.0]]}}))
    assert main(["secondary", str(project), "shot_001", "--chains", str(chains), "--motion", str(mf)]) == 0
    out = capsys.readouterr().out
    assert "fringe" in out and "input_hash sha256:" in out
