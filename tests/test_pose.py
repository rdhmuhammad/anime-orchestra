"""TASK-024: pose landmarks -> Catmull-Rom spline keyframes; the file validates, velocity is continuous."""

import copy
import json

import numpy as np
import pytest

import figure
from layered_engine import contracts, rig
from layered_engine.errors import UserError
from layered_engine.motion import pose, spline

SIZE = (figure.W, figure.H)


@pytest.fixture(scope="module")
def doc():
    return pose.build_document(figure.walk(96), SIZE, 24.0)


def test_the_document_validates_and_is_smaller_than_the_frames(doc):
    assert contracts.validate_motion_keyframes(doc) == []
    ch = doc["characters"]["char_01"]["channels"]
    assert {"torso", "upper_arm_l", "forearm_l", "root_x", "root_y"} <= set(ch)
    assert len(ch["forearm_l"]["keys"]) < 40                      # 96 frames, two swings: far fewer keys than frames
    assert all(c["interpolation"] == "catmull-rom" for c in ch.values())


def test_velocity_is_continuous_at_every_key(doc):
    for name, ch in doc["characters"]["char_01"]["channels"].items():
        assert spline.max_velocity_jump(ch["keys"]) < 1e-3, name


def test_a_smoothstep_curve_would_fail_the_same_check():
    keys = [{"f": 0, "v": 0.0}, {"f": 10, "v": 10.0}, {"f": 20, "v": 20.0}]        # a straight run through the middle key

    def smoothstep(f):
        seg = min(int(f // 10), 1)
        t = (f - seg * 10) / 10
        return keys[seg]["v"] + (keys[seg + 1]["v"] - keys[seg]["v"]) * (t * t * (3 - 2 * t))

    eps = 1e-4
    v_at_key = (smoothstep(10 + eps) - smoothstep(10 - eps)) / (2 * eps)
    assert v_at_key < 0.01                                          # smoothstep stops dead at a key in a steady run ...
    assert spline.evaluate(keys, 10.001)[0] - spline.evaluate(keys, 9.999)[0] > 0.0019   # ... the spline runs through it


def test_the_splines_follow_the_measured_angles(doc):
    lm = figure.walk(96)
    angles, _, _ = pose.joint_tracks(lm, SIZE)
    sampled = pose.sample(doc, "char_01", np.arange(96))
    raw = np.rad2deg(np.unwrap(np.deg2rad(angles["forearm_l"])))
    assert np.abs(sampled["forearm_l"] - raw).max() < 4.0           # fit tolerance + the 1-frame smoothing of the fast swing


def test_angles_are_local_to_the_parent():
    j = figure.pose(swing=30.0, bend=0.0)
    joints, _ = rig.joints_from(figure.landmarks(j)[:, :2] * list(SIZE))
    present = rig.available_parts(joints)
    rest, _ = rig.joints_from(figure.landmarks(figure.rest_joints())[:, :2] * list(SIZE))
    now, then = rig.local_angles(joints, present), rig.local_angles(rest, present)
    assert now["upper_arm_l"] - then["upper_arm_l"] == pytest.approx(30.0, abs=0.01)
    assert now["forearm_l"] - then["forearm_l"] == pytest.approx(0.0, abs=0.01)    # straight swing: elbow unchanged
    assert now["torso"] == pytest.approx(then["torso"], abs=0.01)


def test_gaps_in_detection_are_filled_and_reported():
    lm = figure.walk(60)
    lm[20:26] = np.nan
    doc = pose.build_document(lm, SIZE, 24.0)
    assert contracts.validate_motion_keyframes(doc) == []
    assert any("interpolated" in w for w in doc["warnings"])


def test_a_low_confidence_limb_is_left_out_not_invented():
    lm = figure.walk(60)
    lm[:, [13, 15], 2] = 0.1                                       # left elbow and wrist never visible
    doc = pose.build_document(lm, SIZE, 24.0)
    ch = doc["characters"]["char_01"]["channels"]
    assert "forearm_l" not in ch and "torso" in ch


def test_no_torso_is_an_error():
    lm = figure.walk(10)
    lm[:, [23, 24], 2] = 0.0
    with pytest.raises(UserError, match="torso"):
        pose.build_document(lm, SIZE, 24.0)


@pytest.mark.parametrize("mutate, expect", [
    (lambda c: c.update(interpolation="step"), "interpolation must be"),
    (lambda c: c.update(interpolation="smoothstep"), "interpolation must be"),
    (lambda c: c["keys"][1].update(easing="ease-in-out"), "easing is not allowed"),
    (lambda c: c["keys"][1].update(f=c["keys"][0]["f"]), "strictly increasing"),
    (lambda c: c["keys"][1].update(f=10_000), "inside 0.."),
    (lambda c: c["keys"][1].update(v="x"), "numeric v"),
    (lambda c: c["keys"][1].update(c=1.5), "confidence"),
    (lambda c: c.update(hold_frames=[[5, 2]]), "hold_frames"),
    (lambda c: c.update(interpolation="cubic-bezier"), "tangent"),
])
def test_bad_channels_are_named(doc, mutate, expect):
    bad = copy.deepcopy(doc)
    mutate(bad["characters"]["char_01"]["channels"]["forearm_l"])
    assert any(expect in p for p in contracts.validate_motion_keyframes(bad)), contracts.validate_motion_keyframes(bad)


def test_cubic_bezier_with_one_tangent_per_key_validates_and_is_continuous():
    keys = [{"f": 0, "v": 0.0, "t": 1.0}, {"f": 10, "v": 12.0, "t": 2.0}, {"f": 20, "v": 5.0, "t": -0.5}]
    d = {"version": 1, "fps": 24, "duration_frames": 21, "characters": {"c": {"channels": {
        "torso": {"interpolation": "cubic-bezier", "keys": keys}}}}}
    assert contracts.validate_motion_keyframes(d) == []
    assert spline.max_velocity_jump(keys, "cubic-bezier") < 1e-3
    assert spline.evaluate(keys, 10, "cubic-bezier")[0] == pytest.approx(12.0)


def test_a_hold_keeps_the_value_and_resumes():
    keys = [{"f": 0, "v": 0.0}, {"f": 10, "v": 10.0}, {"f": 20, "v": 0.0}]
    out = spline.evaluate(keys, [4, 6, 8, 12], hold_frames=[(4, 8)])
    assert out[0] == out[1] == out[2] and out[3] != out[0]


def test_the_fit_respects_its_tolerance():
    t = np.arange(120)
    values = 40 * np.sin(t / 9.0)
    keys = spline.fit(values, 0.5)
    curve = spline.evaluate([{"f": int(k), "v": values[k]} for k in keys], t)
    assert np.abs(curve - values).max() <= 0.5 and len(keys) < 40


def test_extraction_runs_a_backend_over_the_shots_proxy_frames(proj_copy):
    lm = figure.walk(200)
    calls = []

    class Fake:
        name = "fake-pose"

        def detect(self, frame, timestamp_ms):
            calls.append(timestamp_ms)
            return lm[min(len(calls) - 1, len(lm) - 1)]

    from layered_engine.intake.shots import read_shots

    shot = next(s for s in read_shots(proj_copy)["shots"] if contracts.selected(s))
    res = pose.extract_shot(proj_copy, shot["id"], backend=Fake())
    assert res["frames"] == shot["end_f"] - shot["start_f"] + 1 == len(calls)
    assert calls[1] - calls[0] in (41, 42)                           # 24 fps timestamps in ms
    path = proj_copy / res["file"]
    assert pose.check_file(path) == []
    assert (path.parent / "landmarks.npy").is_file()
    again = pose.extract_shot(proj_copy, shot["id"], backend=Fake())
    assert again["file"].endswith("v002/motion_keyframes.json")
    assert json.loads(path.read_text())["source"]["backend"] == "fake-pose"


def test_extraction_refuses_a_rejected_shot(proj_copy):
    from layered_engine.intake.shots import read_shots

    shot = next(s for s in read_shots(proj_copy)["shots"] if s["status"] == "rejected" and not s.get("override"))
    with pytest.raises(UserError, match="rejected"):
        pose.extract_shot(proj_copy, shot["id"], backend=object())


def test_a_missing_model_says_where_to_get_it(tmp_path):
    pytest.importorskip("mediapipe")
    with pytest.raises(UserError, match="missing"):
        pose.MediaPipeBackend(tmp_path / "nope.task")


def test_the_worker_backend_reads_back_landmarks_from_a_separate_python(proj_copy, tmp_path):
    """The protocol with a stand-in worker (the real one needs MediaPipe in its own environment)."""
    import sys

    model = tmp_path / "m.task"
    model.write_bytes(b"x")
    worker = tmp_path / "worker.py"
    worker.write_text("import argparse, numpy as np\nap = argparse.ArgumentParser()\n"
                      "for a in ('model','out','image','video','start','stop','fps'): ap.add_argument('--' + a)\n"
                      "a = ap.parse_args()\n"
                      "n = 1 if a.image else int(a.stop) - int(a.start)\n"
                      "lm = np.tile(np.array([[.5, .5, 1.]]), (33, 1))[None].repeat(n, 0).astype('float32')\n"
                      "lm[0, 0, 0] = np.nan if a.image and 'blank' in a.image else lm[0, 0, 0]\n"
                      "np.save(a.out, lm)\n")
    from layered_engine.intake.shots import read_shots

    backend = pose.WorkerBackend(sys.executable, model, worker)
    shot = next(s for s in read_shots(proj_copy)["shots"] if contracts.selected(s))
    res = pose.extract_shot(proj_copy, shot["id"], backend=backend)
    assert res["frames"] == shot["end_f"] - shot["start_f"] + 1 and res["detected"] == res["frames"]
    one = backend.detect(np.zeros((32, 32, 3), np.uint8), 0)
    assert one.shape == (33, 3)


def test_worker_problems_are_readable(tmp_path):
    import sys

    with pytest.raises(UserError, match="missing"):
        pose.WorkerBackend(sys.executable, tmp_path / "nope.task")
    model = tmp_path / "m.task"
    model.write_bytes(b"x")
    boom = tmp_path / "boom.py"
    boom.write_text("import sys\nsys.stderr.write('model is corrupt')\nsys.exit(1)\n")
    with pytest.raises(UserError, match="model is corrupt"):
        pose.WorkerBackend(sys.executable, model, boom).detect_video(tmp_path / "v.mp4", 0, 5, 24.0)
    with pytest.raises(UserError, match="cannot run"):
        pose.WorkerBackend("no-such-python-xyz", model, boom).detect_video(tmp_path / "v.mp4", 0, 5, 24.0)


def test_without_mediapipe_the_error_names_the_separate_environment(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.delenv(pose.ENV_POSE_PYTHON, raising=False)
    with pytest.raises(UserError, match="LVE_POSE_PYTHON"):
        pose.default_backend()
