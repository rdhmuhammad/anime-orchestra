"""TASK-028 (Phase 3 done test): a rigid prop passes behind foreground with a soft colour-matched shadow and stays locked to
the ground during the pan. The browser tests drive the real headless Chromium + Three.js page."""

import copy
import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.render import camera
from layered_engine.render import three_runner as tr

SIZE = (480, 270)
Z_REF = 1.0
FRAMES = 49
HORIZON = 113.4


def timeline(keys=None, frames=FRAMES, z_ref=Z_REF):
    keys = keys or [{"f": 0, "cam_x": 0, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0},
                    {"f": frames - 1, "cam_x": 180, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0}]
    return {"width": SIZE[0], "height": SIZE[1], "fps": 24, "total_frames": frames, "z_ref": z_ref, "camera": {"keys": keys}}


def scene(x=0.0, z=1.5, moving=False, **ground):
    s = tr.example_scene(SIZE, Z_REF, horizon_y=HORIZON, frames=FRAMES)
    path = s["props"][0]["path"]["keys"]
    if moving:
        path[0].update(x=-300.0, z=z)
        path[1].update(x=300.0, z=z)
    else:
        path[0].update(x=x, z=z)
        path[1].update(x=x, z=z)
    s["camera_match"]["camera_height"] = round(tr.ground_height_for(210.0, z, SIZE, Z_REF, HORIZON), 2)
    s["ground"].update(ground)
    return s


# -- geometry (no browser) ---------------------------------------------------------------------------------------------------

CAMS = [dict(cam_x=0, cam_y=0, cam_z=0, zoom=1.0, roll_deg=0), dict(cam_x=180, cam_y=0, cam_z=0, zoom=1.0, roll_deg=0),
        dict(cam_x=-90, cam_y=25, cam_z=0, zoom=1.0, roll_deg=0), dict(cam_x=40, cam_y=0, cam_z=0.4, zoom=1.0, roll_deg=0),
        dict(cam_x=0, cam_y=0, cam_z=0, zoom=1.3, roll_deg=0), dict(cam_x=60, cam_y=-10, cam_z=0.2, zoom=1.1, roll_deg=4.0)]


@pytest.mark.parametrize("cam", CAMS)
def test_a_standing_prop_slides_exactly_like_a_plane_at_its_depth(cam):
    """The 3D pinhole is the 2D one: a world point moves across the picture as a plane at the point's depth would."""
    phi = tr.pitch_rad(SIZE, HORIZON, tr.f_px_for(SIZE[0]))
    k = tr.f_px_for(SIZE[0]) / Z_REF
    rest = tr.camera_states(camera.evaluate([{"f": 0, **CAMS[0]}], [0]), SIZE, Z_REF)[0]
    now = tr.camera_states({c: np.array([v]) for c, v in cam.items()}, SIZE, Z_REF)[0]
    for x, t in [(0.0, 1.5 * k), (-200.0, 2.5 * k), (240.0, 0.9 * k)]:
        y = -tr.ground_height_for(215.0, t / k, SIZE, Z_REF, HORIZON)
        u0, v0 = tr.project_point(rest, SIZE, phi, x, y, t)                 # where it stands in the first frame
        depth_z = (t * math.cos(phi) - y * math.sin(phi)) / k              # its depth along the camera axis, in plane units
        M = camera.plane_matrix(depth_z, Z_REF, cam, (0, 0), ((SIZE[0] - 1) / 2, (SIZE[1] - 1) / 2))
        want = M @ np.array([u0, v0, 1.0])
        got = tr.project_point(now, SIZE, phi, x, y, t)
        assert got == pytest.approx(tuple(want), abs=1e-6), (cam, x, t)


def test_the_camera_height_puts_the_wheels_on_the_asked_row():
    phi = tr.pitch_rad(SIZE, HORIZON, tr.f_px_for(SIZE[0]))
    k = tr.f_px_for(SIZE[0]) / Z_REF
    rest = tr.camera_states(camera.evaluate([{"f": 0, **CAMS[0]}], [0]), SIZE, Z_REF)[0]
    for row, z in [(210.0, 1.5), (240.0, 0.8), (150.0, 4.0)]:
        h = tr.ground_height_for(row, z, SIZE, Z_REF, HORIZON)
        assert tr.project_point(rest, SIZE, phi, 0.0, -h, z * k)[1] == pytest.approx(row, abs=1e-6)
    with pytest.raises(UserError, match="below the horizon"):
        tr.ground_height_for(100.0, 1.5, SIZE, Z_REF, HORIZON)


def test_the_horizon_row_is_where_the_ground_ends():
    phi = tr.pitch_rad(SIZE, HORIZON, tr.f_px_for(SIZE[0]))
    rest = tr.camera_states(camera.evaluate([{"f": 0, **CAMS[0]}], [0]), SIZE, Z_REF)[0]
    far = tr.project_point(rest, SIZE, phi, 0.0, -150.0, 1e9)
    assert far[1] == pytest.approx(HORIZON, abs=0.01)


def test_the_shadow_colour_is_sampled_from_the_plate_and_is_never_black():
    plate = np.zeros((270, 480, 3), np.uint8)
    plate[:] = (150, 120, 110)                                              # BGR: a cool dusk road
    plate[200:240, 100:300] = (120, 60, 55)                                 # bluish shade under a tree
    rgb = tr.sample_shadow_color(plate, HORIZON)
    assert rgb[2] > rgb[0] and max(rgb) >= 28 and abs(rgb[2] - 120) <= 6    # bluer than red, and the plate's own shade
    black = np.full((270, 480, 3), 5, np.uint8)
    assert max(tr.sample_shadow_color(black, HORIZON)) >= 28                # even a black plate gives a tinted shadow


def test_the_scene_contract_catches_bad_files():
    ok = scene()
    assert contracts.validate_3d_scene(ok) == []
    for mutate, expect in [(lambda d: d.update(camera_track="other.json"), "camera_track"),
                           (lambda d: d["camera_match"].update(camera_height=0), "camera_height"),
                           (lambda d: d["ground"].update(shadow_color=[0, 0, 0]), "almost black"),
                           (lambda d: d["ground"].update(shadow_color=[1, 2]), "shadow_color"),
                           (lambda d: d["ground"].update(blur_radius=-1), "blur_radius"),
                           (lambda d: d["props"][0]["model"].update(kind="fbx"), "model.kind"),
                           (lambda d: d["props"][0]["model"].update(kind="glb", file="C:/x.glb"), "relative"),
                           (lambda d: d["props"][0].pop("height_px"), "scale"),
                           (lambda d: d["props"][0]["path"]["keys"][0].update(z=0), "depth"),
                           (lambda d: d["props"][0]["path"]["keys"][1].update(f=0), "strictly"),
                           (lambda d: d["props"].append(copy.deepcopy(d["props"][0])), "unique")]:
        bad = copy.deepcopy(ok)
        mutate(bad)
        assert any(expect in p for p in contracts.validate_3d_scene(bad)), expect


def test_a_prop_path_longer_than_the_timeline_is_refused(tmp_path):
    s = scene()
    s["props"][0]["path"]["keys"][1]["f"] = 500
    with pytest.raises(UserError, match="timeline has"):
        tr.render_props(s, timeline(), tmp_path)


# -- the real browser ----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def browser_ok(tmp_path_factory):
    """One tiny render; every browser test is skipped when this machine cannot run headless Chromium at all."""
    try:
        tr.render_props(scene(), timeline(), tmp_path_factory.mktemp("probe"), frames=range(0, 1), preview=False)
    except UserError as exc:
        if "Chromium" in str(exc) or "Playwright is not installed" in str(exc):
            pytest.skip(str(exc))
        raise


def read(folder, kind, i, pid="train"):
    return cv2.imread(str(Path(folder) / f"{kind}_{pid}_{i:04d}.png"), cv2.IMREAD_UNCHANGED)


def bbox(a):
    ys, xs = np.nonzero(a[..., 3] > 128)
    return xs.min(), ys.min(), xs.max(), ys.max()


@pytest.fixture(scope="module")
def pan_render(browser_ok, tmp_path_factory):
    """A prop standing still in the world while the camera trucks 180 px."""
    out = tmp_path_factory.mktemp("pan")
    rep = tr.render_props(scene(x=0.0, z=1.5), timeline(), out, frames=range(0, FRAMES, 8), preview=False)
    return out, rep


def test_a_standing_prop_stays_locked_to_the_ground_while_the_camera_pans(pan_render):
    out, rep = pan_render
    assert rep["passed"] and rep["anchor_error_px"] <= 0.75
    # picture check, from the rendered pixels: the prop's base centre shifts by cam_x * z_ref / z (z = its depth)
    shifts = []
    for f in (0, 24, 48):
        x0, y0, x1, y1 = bbox(read(out, "3d", f))
        shifts.append(((x0 + x1) / 2, y1))
    cam_x = np.array([0, 90, 180.0])
    depth = 1.5
    want = shifts[0][0] - cam_x * Z_REF / depth
    assert [s[0] for s in shifts] == pytest.approx(list(want), abs=3.0)       # px; the box's far side shows slightly as it slides
    assert max(abs(s[1] - shifts[0][1]) for s in shifts) <= 1.5               # base row does not drift: no sliding up or down


def test_the_shadow_moves_with_the_prop_and_the_ground(pan_render):
    out, _ = pan_render
    cx = []
    for f in (0, 24, 48):
        a = read(out, "shadow", f)[..., 3].astype(np.float64)
        ys, xs = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        cx.append((a * xs).sum() / a.sum())
    assert cx[1] - cx[0] == pytest.approx(-90 / 1.5, abs=3.0) and cx[2] - cx[0] == pytest.approx(-180 / 1.5, abs=4.0)


def test_the_shadow_is_soft_tinted_and_not_black(pan_render):
    out, rep = pan_render
    sh = read(out, "shadow", 24)
    solid = sh[sh[..., 3] > 20]
    assert len(solid) > 500
    r, g, b = (int(np.median(solid[:, i])) for i in (2, 1, 0))
    assert (r, g, b) == tuple(rep_colour for rep_colour in rep["shadow"]["colour_rgb"]) and max(r, g, b) >= 28 and b > r
    assert sh[..., 3].max() <= 0.55 * 255 + 1                              # never fully opaque: the ground shows through
    assert rep["shadow"]["softness_px"] >= tr.MIN_SHADOW_SOFTNESS_PX


def test_blur_radius_really_softens_the_shadow_edge(browser_ok, tmp_path):
    widths = {}
    for blur in (0.0, 7.0):
        out = tmp_path / f"b{int(blur)}"
        widths[blur] = tr.render_props(scene(blur_radius=blur), timeline(), out, frames=range(24, 25), preview=False)["shadow"]["softness_px"]
    assert widths[0.0] < 2.5 and widths[7.0] > widths[0.0] + 2.0


def test_the_shadow_has_the_colour_of_the_plates_own_shade(browser_ok, tmp_path):
    plate = np.full((270, 480, 3), (150, 120, 110), np.uint8)
    plate[200:260, :] = (120, 60, 55)
    s = scene(shadow_color="auto")
    rep = tr.render_props(s, timeline(), tmp_path, plate_bgr=plate, frames=range(0, 1), preview=False)
    r, g, b = rep["shadow"]["colour_rgb"]
    assert b > r and abs(b - 120) <= 8 and not rep["shadow"]["black"]
    assert json.loads((tmp_path / "3d_scene.json").read_text())["ground"]["shadow_color"] == [r, g, b]


def fence_planes(strip=(200, 280)):
    h, w = SIZE[1], SIZE[0]
    bg = np.dstack([np.full((h, w, 3), (170, 190, 200), np.uint8), np.full((h, w), 255, np.uint8)])
    fg = np.zeros((h, w, 4), np.uint8)
    fg[:, strip[0]:strip[1]] = (40, 160, 60, 255)                             # a green fence post, nearer than the prop
    full = np.full((h, w), 255, np.uint8)
    return [{"id": "bg", "z": 3.0, "offset": [0.0, 0.0], "rgba": bg, "valid": full},
            {"id": "fence", "z": 0.6, "offset": [0.0, 0.0], "rgba": fg, "valid": fg[..., 3]}]


def test_the_prop_passes_behind_nearer_planes_and_in_front_of_farther_ones(browser_ok, tmp_path):
    s = scene(x=0.0, z=1.5)
    out = tmp_path / "behind"
    tr.render_props(s, timeline([{"f": 0, "cam_x": 0, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0},
                                 {"f": 48, "cam_x": 0, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0}]),
                    out, frames=range(0, 1), preview=False)
    prop, shadow = read(out, "3d", 0), read(out, "shadow", 0)
    x0, y0, x1, y1 = bbox(prop)
    planes = fence_planes((x0 + 20, x0 + 50))
    cam = camera.cam_at(camera.evaluate([{"f": 0, "cam_x": 0, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0}], [0]), 0)
    behind = tr.composite_frame(planes, cam, SIZE, Z_REF, prop, shadow, 1.5)
    strip = behind[:, x0 + 20:x0 + 50]
    assert (np.abs(strip.astype(int) - np.array([40, 160, 60])).max(axis=2) <= 2).all()          # the post hides it completely
    outside = behind[y0:y1, x0:x0 + 18][prop[y0:y1, x0:x0 + 18, 3] > 250]
    assert len(outside) and (np.abs(outside.astype(int) - np.array([170, 190, 200])).max(axis=1) > 20).all()   # but the rest shows
    in_front = tr.composite_frame(planes, cam, SIZE, Z_REF, prop, shadow, 0.3)                    # the same prop, now nearer than the post
    assert (in_front[y0 + 5:y1 - 5, x0 + 20:x0 + 50][prop[y0 + 5:y1 - 5, x0 + 20:x0 + 50, 3] > 250] != np.array([40, 160, 60])).any()
    over_far = tr.composite_frame(planes, cam, SIZE, Z_REF, prop, shadow, 5.0)                    # farther than the background: hidden by it? no: drawn over the bare list
    assert over_far.shape == behind.shape


def test_the_preview_video_shows_the_train_passing_behind_the_fence(browser_ok, tmp_path):
    s = scene(moving=True, z=1.5)
    planes = fence_planes((230, 250))
    out = tmp_path / "video"
    rep = tr.render_props(s, timeline(), out, planes=planes, frames=range(0, FRAMES, 4))
    assert rep["passed"] and (out / "preview.mp4").is_file()
    cap = cv2.VideoCapture(str(out / "preview.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(range(0, FRAMES, 4))
    cap.release()


def glb_cube() -> bytes:
    pos = np.array([[x, y, z] for x in (-.5, .5) for y in (0, 1) for z in (-.5, .5)], np.float32)
    idx = np.array([0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3], np.uint16)
    blob = pos.tobytes() + idx.tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}], "buffers": [{"byteLength": len(blob)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 96, "target": 34962},
                           {"buffer": 0, "byteOffset": 96, "byteLength": 72, "target": 34963}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [-.5, 0, -.5], "max": [.5, 1, .5]},
                         {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob


def test_a_glb_model_is_loaded_aligned_to_the_ground_and_sized(browser_ok, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "cube.glb").write_bytes(glb_cube())
    s = scene(x=0.0, z=1.5)
    s["props"][0]["model"] = {"kind": "glb", "file": "models/cube.glb"}
    s["props"][0]["height_px"] = 60.0
    out = tmp_path / "out"
    rep = tr.render_props(s, timeline(), out, model_dir=tmp_path, frames=range(0, 1), preview=False)
    x0, y0, x1, y1 = bbox(read(out, "3d", 0))
    assert rep["passed"] and 55 <= (y1 - y0) <= 72              # asked for 60 px tall at its own depth; the roof and the near edge add a little perspective
    assert 208 <= y1 <= 220                                       # its base is on the ground row asked for (210), the near edge a few px below


def test_a_missing_model_is_a_readable_error(browser_ok, tmp_path):
    s = scene()
    s["props"][0]["model"] = {"kind": "glb", "file": "nope.glb"}
    with pytest.raises(UserError, match="did not start"):
        tr.render_props(s, timeline(), tmp_path / "o", model_dir=tmp_path, frames=range(0, 1), preview=False)


def test_software_rendering_flag_works_for_machines_without_a_gpu(browser_ok, tmp_path):
    rep = tr.render_props(scene(), timeline(), tmp_path, frames=range(0, 2), preview=False, force_software=True)
    assert rep["software_rendering"] and rep["passed"] and (tmp_path / "3d_train_0001.png").is_file()


# -- project level ---------------------------------------------------------------------------------------------------------------

@pytest.fixture
def project(tmp_path):
    pdir = tmp_path / "proj"
    shot = pdir / "shots" / "shot_002"
    (shot / "layers" / "plate_v001").mkdir(parents=True)
    plate = np.full((SIZE[1], SIZE[0], 3), (150, 120, 110), np.uint8)
    plate[205:262, :] = (120, 60, 55)
    cv2.imwrite(str(shot / "layers" / "plate_v001" / "bg_plate.png"), plate)
    (shot / "timeline.json").write_text(json.dumps(timeline()))
    (pdir / "project.json").write_text(json.dumps({"version": 1, "name": "proj"}))
    (pdir / "history.jsonl").write_text("")
    return pdir


def test_the_cli_writes_an_example_scene_then_renders_it(browser_ok, project, capsys, monkeypatch):
    from layered_engine.cli import main

    monkeypatch.setattr(tr, "resolve_project", lambda arg: Path(arg))
    assert main(["prop", str(project), "shot_002", "--example"]) == 0
    scene_file = project / "shots" / "shot_002" / "3d_scene.json"
    assert contracts.validate_3d_scene(json.loads(scene_file.read_text())) == []
    assert main(["prop", str(project), "shot_002", "--example"]) == 2                     # never overwrites
    capsys.readouterr()
    assert main(["prop", str(project), "shot_002", "--frames", "0", "3", "--no-preview"]) == 0
    out = capsys.readouterr().out
    assert "ground lock" in out and "PASSED" in out
    folder = next((project / "shots" / "shot_002" / "props").glob("render_v001"))
    assert (folder / "3d_train_0000.png").is_file() and (folder / "shadow_train_0003.png").is_file()
    derived = json.loads((folder / "3d_scene.json").read_text())
    assert derived["ground"]["shadow_color"] != "auto" and derived["camera_match"]["fov_deg"] > 0
    assert json.loads((folder / "report.json").read_text())["passed"]


def test_a_shot_without_a_timeline_or_scene_says_what_to_run(project):
    (project / "shots" / "shot_002" / "timeline.json").unlink()
    with pytest.raises(UserError, match="camera-test"):
        tr.run_shot(project, "shot_002")
    (project / "shots" / "shot_002" / "timeline.json").write_text(json.dumps(timeline()))
    with pytest.raises(UserError, match="--example"):
        tr.run_shot(project, "shot_002")
