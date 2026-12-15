"""TASK-025 (Phase 2 done test): drive the parts from the spline keyframes, smooth 24 fps preview, no joint gaps."""

import json
import shutil
import subprocess
import textwrap

import cv2
import numpy as np
import pytest

import figure
from layered_engine.errors import UserError
from layered_engine.layers import parts
from layered_engine.motion import pose
from layered_engine.render import articulated

SIZE = (figure.W, figure.H)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    project = figure.write_project(tmp_path_factory.mktemp("rig"))
    parts.split_shot(project, "shot_001", landmarks=figure.landmarks(figure.rest_joints()))
    motion = pose.build_document(figure.walk(72), SIZE, 24.0)
    motion_file = project / "motion.json"
    motion_file.write_text(json.dumps(motion))
    return project, motion, motion_file


def _rig(project):
    return articulated.load_rig(parts.latest_parts(project, "shot_001"))


def test_frame_zero_is_the_rest_pose(built):
    project, motion, _ = built
    rig_data = _rig(project)
    plate = cv2.imread(str(project / "shots/shot_001/layers/plate_v001/bg_plate.png"))
    first = next(articulated.render_motion(rig_data, motion, "char_01", plate))
    original = figure.draw(figure.rest_joints())
    a = original[..., 3:4].astype(np.float32) / 255
    expect = np.rint(a * original[..., :3] + (1 - a) * plate).astype(np.uint8)
    wrong = (np.abs(first.astype(int) - expect.astype(int)).max(axis=2) > 30).mean()
    assert wrong < 0.002                                              # a fraction of a degree of smoothing at the very end


def test_the_arm_actually_follows_the_swing(built):
    project, motion, _ = built
    rig_data = _rig(project)
    plate = np.zeros((figure.H, figure.W, 3), np.uint8)
    frames = list(articulated.render_motion(rig_data, motion, "char_01", plate, frames=[0, 9, 18]))
    moved = np.abs(frames[1].astype(int) - frames[0].astype(int)).sum(axis=2) > 30
    assert moved[200:300, 90:150].any()                              # the left forearm region changed
    assert not moved[330:480, 150:250].any()                         # the legs did not
    assert len({f.tobytes() for f in frames}) == 3


def test_every_frame_has_closed_joints(built):
    project, motion, _ = built
    report = articulated.frame_gap_check(_rig(project), motion, "char_01")
    assert report["passed"], report
    assert report["frames_checked"] == 72


def test_motion_is_smooth_with_no_stop_and_go(built):
    _, motion, _ = built
    report = articulated.smoothness(motion, "char_01")
    assert report["passed"], report
    assert max(c["max_velocity_jump"] for c in report["channels"].values()) < 1e-3


def test_a_per_segment_ease_is_caught_as_stop_and_go():
    keys = [{"f": 0, "v": 0.0}, {"f": 10, "v": 10.0}, {"f": 20, "v": 20.0}]
    # smoothstep on every segment halts at the middle key: model it with tangent 0 there (cubic-bezier, explicit tangents)
    stiff = [{**keys[0], "t": 0.0}, {**keys[1], "t": 0.0}, {**keys[2], "t": 0.0}]
    doc = {"characters": {"c": {"channels": {"torso": {"interpolation": "cubic-bezier", "unit": "deg", "keys": stiff}}}}}
    report = articulated.smoothness(doc, "c")
    assert not report["passed"] and report["channels"]["torso"]["stalled_keys"] == 1


def test_a_turning_point_may_stop(built):
    keys = [{"f": 0, "v": 0.0}, {"f": 10, "v": 20.0}, {"f": 20, "v": 0.0}]
    doc = {"characters": {"c": {"channels": {"torso": {"interpolation": "catmull-rom", "unit": "deg", "keys": keys}}}}}
    assert articulated.smoothness(doc, "c")["passed"]


def test_the_preview_is_rendered_to_a_24_fps_video_with_a_report(built):
    project, _, motion_file = built
    res = articulated.make_preview(project, "shot_001", motion_file)
    folder = project / res["folder"]
    assert res["passed"] and res["frames"] == 72
    cap = cv2.VideoCapture(str(folder / "preview.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 72 and round(cap.get(cv2.CAP_PROP_FPS)) == 24
    cap.release()
    assert json.loads((folder / "report.json").read_text())["joint_gaps"]["worst_missing_px"] == 0
    for name in ("index.html", "rig.js", "data.js"):
        assert (folder / name).is_file()
    assert (folder / "assets" / "bg_plate.png").is_file() and (folder / "assets" / "char_01_torso.png").is_file()


def test_a_motion_for_another_character_is_a_readable_error(built, tmp_path):
    project, motion, _ = built
    other = json.loads(json.dumps(motion))
    other["characters"] = {"char_09": other["characters"]["char_01"]}
    path = tmp_path / "other.json"
    path.write_text(json.dumps(other))
    with pytest.raises(UserError, match="char_09"):
        articulated.make_preview(project, "shot_001", path)


def test_an_invalid_motion_file_is_refused(built, tmp_path):
    project, motion, _ = built
    bad = json.loads(json.dumps(motion))
    bad["characters"]["char_01"]["channels"]["torso"]["interpolation"] = "step"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(UserError, match="interpolation"):
        articulated.make_preview(project, "shot_001", path)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_the_browser_preview_poses_the_parts_exactly_like_the_python_renderer(built, tmp_path):
    project, motion, motion_file = built
    res = articulated.make_preview(project, "shot_001", motion_file, web=True)
    folder = project / res["folder"]
    harness = tmp_path / "run.js"
    harness.write_text(textwrap.dedent(f"""
        const fs = require('fs'), vm = require('vm');
        const stub = () => new Proxy(function () {{}}, {{ get: (t, k) => k === 'getContext' ? () => stub() : k === 'value' ? '0' : k === 'style' ? {{}} : stub(), set: () => true, apply: () => stub() }});
        const win = {{}};
        const ctx = {{ window: win, document: {{ getElementById: () => stub() }}, performance: {{ now: () => 0 }},
                      requestAnimationFrame: () => 0, Math, Object, Array, Number, parseInt, parseFloat, JSON, Image: class {{ set src(v) {{ setTimeout(() => this.onload && this.onload(), 0); }} }}, setTimeout, console }};
        vm.createContext(ctx);
        vm.runInContext(fs.readFileSync({json.dumps(str(folder / 'data.js'))}, 'utf8'), ctx);
        vm.runInContext(fs.readFileSync({json.dumps(str(folder / 'rig.js'))}, 'utf8'), ctx);
        const out = {{}};
        for (const f of [0, 7, 19, 40, 71]) out[f] = ctx.window.rigPose(f);
        console.log(JSON.stringify(out));
    """))
    run = subprocess.run(["node", str(harness)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    js = json.loads(run.stdout)
    rig_data = _rig(project)
    for f in (0, 7, 19, 40, 71):
        deltas, offset = articulated.pose_for_frames(rig_data, motion, "char_01", [f])[0]
        mats = articulated.transforms(rig_data["parts"], deltas, offset)
        for name, m in mats.items():
            a, b, c, d, e, g = js[str(f)][name]
            assert np.allclose([[a, c, e], [b, d, g]], m[:2], atol=1e-6), (f, name)
