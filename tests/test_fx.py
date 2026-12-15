"""TASK-029: procedural shader FX (petals, glow). The FX pass renders deterministically from a seed, and petals and lights parallax with
the shared camera. The browser tests drive the real headless Chromium + WebGL2 page in web/fx/."""

import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.render import camera
from layered_engine.render import fx_runner as fx

SIZE = (480, 270)
Z_REF = 1.0
FRAMES = 49
CENTRE = ((SIZE[0] - 1) / 2.0, (SIZE[1] - 1) / 2.0)


def key(f, cam_x=0.0, cam_y=0.0, cam_z=0.0, zoom=1.0, roll=0.0):
    return {"f": f, "cam_x": cam_x, "cam_y": cam_y, "cam_z": cam_z, "zoom": zoom, "roll_deg": roll}


def timeline(keys=None, frames=FRAMES):
    keys = keys or [key(0), key(frames - 1, cam_x=180.0)]
    return {"width": SIZE[0], "height": SIZE[1], "fps": 24, "total_frames": frames, "z_ref": Z_REF, "camera": {"keys": keys}}


def petals(depth=(0.7, 2.2), **kw):
    return {"id": "petals", "kind": "petals", "count": 70, "depth_z": list(depth), **fx.DEFAULT_PETALS, **kw}


def lamp(x=300.0, y=120.0, z=1.5, **kw):
    return {"x": x, "y": y, "depth_z": z, "radius_px": 30.0, "color": [255, 214, 140], "intensity": 0.85, "flicker": 0.12, **kw}


def scene(layers=None, seed=7):
    return {"version": 1, "seed": seed, "camera_track": "timeline.json#camera",
            "layers": layers if layers is not None else [petals(), {"id": "lamp_glow", "kind": "glow", "lights": [lamp()]}]}


def track_of(tl):
    return camera.evaluate(tl["camera"]["keys"], np.arange(tl["total_frames"]))


# -- the contract and the planning (no browser) ------------------------------------------------------------------------------

def test_the_example_scene_is_valid():
    assert contracts.validate_fx_scene(fx.example_scene(SIZE, Z_REF)) == []


def test_the_scene_contract_catches_bad_files():
    ok = scene()
    assert contracts.validate_fx_scene(ok) == []
    for mutate, expect in [(lambda d: d.update(camera_track="other.json"), "camera_track"),
                           (lambda d: d.update(seed=-1), "seed"),
                           (lambda d: d.update(seed=1.5), "seed"),
                           (lambda d: d.update(layers=[]), "at least one"),
                           (lambda d: d["layers"][0].update(kind="fog"), "petals or glow"),
                           (lambda d: d["layers"][0].update(count=0), "count"),
                           (lambda d: d["layers"][0].update(count=contracts.FX_MAX_PETALS + 1), "count"),
                           (lambda d: d["layers"][0].update(depth_z=[0, 2]), "depth_z"),
                           (lambda d: d["layers"][0].update(depth_z=[3, 1]), "depth_z"),
                           (lambda d: d["layers"][0].update(size_px=[9, 4]), "size_px"),
                           (lambda d: d["layers"][0].update(opacity=0), "opacity"),
                           (lambda d: d["layers"][0].update(flutter=2), "flutter"),
                           (lambda d: d["layers"][0].update(palette=[]), "palette"),
                           (lambda d: d["layers"][0].update(palette=[[255, 0]]), "palette"),
                           (lambda d: d["layers"][1]["lights"][0].update(radius_px=0), "radius_px"),
                           (lambda d: d["layers"][1]["lights"][0].update(color=[300, 0, 0]), "color"),
                           (lambda d: d["layers"][1]["lights"][0].update(depth_z=0), "depth_z"),
                           (lambda d: d["layers"][1]["lights"][0].update(flicker=0.9), "flicker"),
                           (lambda d: d["layers"][1].update(lights=[]), "lights"),
                           (lambda d: d["layers"].append(copy.deepcopy(d["layers"][0])), "unique")]:
        bad = copy.deepcopy(ok)
        mutate(bad)
        assert any(expect in p for p in contracts.validate_fx_scene(bad)), expect


def test_each_layer_gets_its_own_stable_seed_from_the_scene_seed():
    a, b = petals(), {**petals(), "id": "petals_near"}
    assert fx.layer_seed(7, a) == fx.layer_seed(7, a)                        # a pure function of the inputs
    assert fx.layer_seed(7, a) != fx.layer_seed(8, a) and fx.layer_seed(7, a) != fx.layer_seed(7, b)
    assert fx.layer_seed(7, {**a, "seed": 123}) == 123 and 0 <= fx.layer_seed(7, a) < 2 ** 32


def test_the_petal_region_covers_the_frame_on_the_layers_planes_at_every_frame():
    tl = timeline()
    track = track_of(tl)
    layer = petals(depth=(0.7, 2.2))
    (x0, y0, w, h), total = fx.petal_domain(layer, track, SIZE, Z_REF)
    still_w = SIZE[0]
    assert total >= layer["count"]
    for i in (0, 24, 48):
        for z in (0.7, 2.2):
            M = np.vstack([camera.plane_matrix(z, Z_REF, camera.cam_at(track, i), (0, 0), CENTRE), [0, 0, 1]])
            for sx, sy in ((0, 0), (SIZE[0] - 1, 0), (0, SIZE[1] - 1), (SIZE[0] - 1, SIZE[1] - 1)):
                px, py, _ = np.linalg.inv(M) @ np.array([sx, sy, 1.0])
                assert x0 < px < x0 + w and y0 < py < y0 + h, (i, z)
    assert w > still_w                                                         # the 180 px pan needs a wider region than the picture
    # more camera travel, more petals to keep `count` on screen; a still camera needs barely more than the margin
    still = fx.petal_domain(layer, track_of(timeline([key(0), key(48)])), SIZE, Z_REF)[1]
    assert still < total


def test_a_pan_that_would_need_thousands_of_petals_is_refused():
    tl = timeline([key(0), key(48, cam_x=9000.0)])
    with pytest.raises(UserError, match="petals would be needed"):
        fx.petal_domain(petals(count=300), track_of(tl), SIZE, Z_REF)


def test_lights_are_projected_by_the_cameras_own_plane_matrix_and_nearer_ones_slide_faster():
    tl = timeline([key(0), key(24, cam_x=90.0, cam_y=10.0, zoom=1.2, roll=3.0), key(48, cam_x=180.0, cam_z=0.2, zoom=1.0)])
    track = track_of(tl)
    layer = {"id": "g", "kind": "glow", "lights": [lamp(x=100, y=80, z=0.6, flicker=0), lamp(x=100, y=80, z=3.0, flicker=0)]}
    frames = fx.glow_frames(layer, 1, track, SIZE, Z_REF, 24.0)
    for i in (0, 12, 30, 48):
        for k, z in enumerate((0.6, 3.0)):
            M = camera.plane_matrix(z, Z_REF, camera.cam_at(track, i), (0, 0), CENTRE)
            want = M @ np.array([100.0, 80.0, 1.0])
            assert (frames[i][k]["x"], frames[i][k]["y"]) == pytest.approx(tuple(want), abs=1e-9)
            assert frames[i][k]["r"] == pytest.approx(30.0 * math.hypot(M[0, 0], M[1, 0]))
    flat = fx.glow_frames(layer, 1, track_of(timeline()), SIZE, Z_REF, 24.0)
    near, far = flat[48][0]["x"] - flat[0][0]["x"], flat[48][1]["x"] - flat[0][1]["x"]
    assert near == pytest.approx(-180 / 0.6, abs=1e-6) and far == pytest.approx(-180 / 3.0, abs=1e-6)


def test_lamp_flicker_is_seeded_bounded_and_really_flickers():
    track = track_of(timeline())
    layer = {"id": "g", "kind": "glow", "lights": [lamp(intensity=0.8, flicker=0.2)]}
    a = [f[0]["k"] for f in fx.glow_frames(layer, 5, track, SIZE, Z_REF, 24.0)]
    assert a == [f[0]["k"] for f in fx.glow_frames(layer, 5, track, SIZE, Z_REF, 24.0)]          # same seed, same flicker
    assert a != [f[0]["k"] for f in fx.glow_frames(layer, 6, track, SIZE, Z_REF, 24.0)]
    assert 0.8 * 0.8 - 1e-9 <= min(a) and max(a) <= 0.8 * 1.2 + 1e-9 and max(a) - min(a) > 0.05
    assert max(abs(np.diff(a))) < 0.11                                                            # a wander, not strobing
    steady = fx.glow_frames({**layer, "lights": [lamp(intensity=0.8, flicker=0.0)]}, 5, track, SIZE, Z_REF, 24.0)
    assert {round(f[0]["k"], 9) for f in steady} == {0.8}


def solid(w=SIZE[0], h=SIZE[1], bgr=(120, 100, 90)):
    return np.dstack([np.full((h, w, 3), bgr, np.uint8), np.full((h, w), 255, np.uint8)])


def test_a_pass_is_laid_between_the_planes_by_its_depth():
    bg = {"id": "bg", "z": 3.0, "offset": [0.0, 0.0], "rgba": solid(bgr=(170, 190, 200)), "valid": solid()[..., 3]}
    post = np.zeros((SIZE[1], SIZE[0], 4), np.uint8)
    post[:, 200:260] = (40, 160, 60, 255)
    fence = {"id": "fence", "z": 0.6, "offset": [0.0, 0.0], "rgba": post, "valid": post[..., 3]}
    red = np.zeros((SIZE[1], SIZE[0], 4), np.uint8)
    red[100:140, 180:300] = (0, 0, 255, 255)                                                      # a stand-in FX pass
    cam = camera.cam_at(camera.evaluate([key(0)], [0]), 0)
    behind = fx.composite_passes([bg, fence], cam, SIZE, Z_REF, [(red, 1.5)])                     # between the planes
    assert tuple(behind[120, 230]) == (40, 160, 60) and tuple(behind[120, 200 - 5 + 5 - 10]) == (0, 0, 255)  # the post hides it, the rest shows
    assert tuple(behind[10, 10]) == (170, 190, 200)
    in_front = fx.composite_passes([bg, fence], cam, SIZE, Z_REF, [(red, 0.3)])                   # nearer than the post
    assert tuple(in_front[120, 230]) == (0, 0, 255)
    far = fx.composite_passes([bg, fence], cam, SIZE, Z_REF, [(red, 5.0)])                        # farther than the backdrop: still over it
    assert tuple(far[120, 230]) == (40, 160, 60) and tuple(far[120, 190]) == (0, 0, 255)


# -- the real browser -----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def browser_ok(tmp_path_factory):
    """One tiny render; every browser test is skipped when this machine cannot run headless Chromium with WebGL2 at all."""
    try:
        fx.render_fx(scene(), timeline(), tmp_path_factory.mktemp("probe"), frames=range(0, 1), preview=False)
    except UserError as exc:
        if "Chromium" in str(exc) or "Playwright is not installed" in str(exc):
            pytest.skip(str(exc))
        raise


def frames_of(sc, tl, picks, seed=None, software=False):
    out = {}
    for i, passes, _, _ in fx.render_passes(sc, tl, picks, seed, software):
        out[i] = passes
    return out


def alpha(img):
    return img[..., 3].astype(np.float32)


def shift_between(a, b):
    """(dx, dy) that moves picture `a` onto `b`, by phase correlation of their alpha."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(alpha(a), alpha(b), win)
    return dx, dy


def test_the_same_seed_gives_the_same_pixels_in_any_order_in_fresh_browsers(browser_ok):
    res = fx.verify_deterministic(scene(), timeline(), frames=[0, 13, 30, 48])
    assert res["identical"] and res["differing"] == []


def test_a_frame_rendered_alone_equals_the_same_frame_in_a_sequence(browser_ok):
    in_run = frames_of(scene(), timeline(), range(0, 31))[30]
    alone = frames_of(scene(), timeline(), [30])[30]
    for lid in in_run:
        assert np.array_equal(in_run[lid], alone[lid]), lid


def test_a_different_seed_gives_a_different_picture_and_the_seed_override_works(browser_ok):
    a = frames_of(scene(seed=7), timeline(), [10])[10]
    b = frames_of(scene(seed=8), timeline(), [10])[10]
    c = frames_of(scene(seed=8), timeline(), [10], seed=7)[10]                 # --seed 7 over a scene that says 8
    for lid in ("petals", "lamp_glow"):
        assert np.array_equal(a[lid], c[lid]), lid
    assert (alpha(a["petals"]) != alpha(b["petals"])).mean() > 0.01            # the petals are somewhere else
    assert not np.array_equal(a["lamp_glow"], b["lamp_glow"])                  # and the lamp flickers differently


def test_the_report_carries_a_digest_that_follows_the_seed(browser_ok, tmp_path):
    r1 = fx.render_fx(scene(seed=7), timeline(), tmp_path / "a", frames=range(0, 6), preview=False)
    r2 = fx.render_fx(scene(seed=7), timeline(), tmp_path / "b", frames=range(0, 6), preview=False)
    r3 = fx.render_fx(scene(seed=9), timeline(), tmp_path / "c", frames=range(0, 6), preview=False)
    for lid in ("petals", "lamp_glow"):
        assert r1["layers"][lid]["digest"] == r2["layers"][lid]["digest"] != r3["layers"][lid]["digest"]
    assert r1["passed"] and r1["layers"]["petals"]["blank_frames"] == 0
    for i in range(6):                                                         # and so are the files
        for lid in ("petals", "lamp_glow"):
            f = f"fx_{lid}_{i:04d}.png"
            assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    assert json.loads((tmp_path / "a" / "fx_scene.json").read_text())["seed"] == 7


def test_the_passes_are_transparent_straight_alpha_petals_in_the_scenes_colours(browser_ok):
    img = frames_of(scene(), timeline(), [12])[12]["petals"]
    assert img.shape == (SIZE[1], SIZE[0], 4)
    cover = (img[..., 3] > 8).mean()
    assert 0.005 < cover < 0.12                                                # petals, not a veil
    solid_px = img[img[..., 3] > 200][:, :3].astype(int)
    assert len(solid_px) > 200
    b, g, r = (float(np.median(solid_px[:, c])) for c in range(3))
    assert r > 180 and r > g > b - 30                                          # pink: red high, then green, blue close behind
    assert (img[..., 3] == 0).mean() > 0.85 and (img[img[..., 3] == 0][:, :3] == 0).all()    # nothing drawn where alpha is 0


def test_petals_fall_at_the_asked_speed_scaled_by_depth(browser_ok):
    for z in (1.0, 2.0):
        sc = scene([petals(depth=(z, z), count=40, fall_px_s=[48, 48], sway_px=[0, 0], wind_px_s=0, flutter=0.0)])
        tl = timeline([key(0), key(48)])
        got = frames_of(sc, tl, [10, 16])
        dx, dy = shift_between(got[10]["petals"], got[16]["petals"])
        assert dy == pytest.approx(48 * (Z_REF / z) * 6 / 24, abs=0.6) and abs(dx) < 0.6, z      # 6 frames = 0.25 s


def test_petals_parallax_with_depth_when_the_camera_pans(browser_ok):
    """Standing petals: a near layer slides across the picture faster than a far one, by cam_x * z_ref / z."""
    tl = timeline([key(0), key(48, cam_x=180.0)])
    for z in (0.8, 1.0, 3.0):
        sc = scene([petals(depth=(z, z), count=60, fall_px_s=[0, 0], sway_px=[0, 0], wind_px_s=0, flutter=0.0)])
        got = frames_of(sc, tl, [0, 12])
        dx, dy = shift_between(got[0]["petals"], got[12]["petals"])           # cam_x 0 -> 45
        assert dx == pytest.approx(-45 * Z_REF / z, abs=0.6) and abs(dy) < 0.6, z


@pytest.mark.parametrize("move", [dict(cam_x=60.0, cam_y=-20.0), dict(zoom=1.4), dict(cam_z=0.5), dict(roll=6.0), dict(cam_x=-40.0, zoom=1.2, roll=-4.0)],
                         ids=["truck", "zoom", "dolly", "roll", "combined"])
def test_petals_follow_the_plane_matrix_under_truck_zoom_dolly_and_roll(browser_ok, move):
    """With flutter off a petal field is a fixed set of cards on one plane: the picture at any frame is the rest picture
    warped by camera.plane_matrix. This checks the shader's own copy of that formula (all of its channels) against the original."""
    z = 2.0
    sc = scene([petals(depth=(z, z), count=120, fall_px_s=[0, 0], sway_px=[0, 0], wind_px_s=0, flutter=0.0, size_px=[20, 36])])
    tl = timeline([key(0), key(24, **move), key(48, **move)])
    got = frames_of(sc, tl, [0, 40])
    rest, now = alpha(got[0]["petals"]), alpha(got[40]["petals"])
    cam0, cam1 = camera.cam_at(track_of(tl), 0), camera.cam_at(track_of(tl), 40)
    M0 = np.vstack([camera.plane_matrix(z, Z_REF, cam0, (0, 0), CENTRE), [0, 0, 1]])
    M1 = np.vstack([camera.plane_matrix(z, Z_REF, cam1, (0, 0), CENTRE), [0, 0, 1]])
    rel = (M1 @ np.linalg.inv(M0))[:2]
    warped = cv2.warpAffine(rest, rel, SIZE, flags=cv2.INTER_LINEAR)
    inside = cv2.warpAffine(np.full_like(rest, 255), rel, SIZE, flags=cv2.INTER_NEAREST) > 250        # where the rest picture has content to warp
    inside = cv2.erode(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    err = np.abs(warped - now)[inside].mean() / 255.0
    ident = np.abs(rest - now)[inside].mean() / 255.0 if not np.allclose(rel, np.eye(3)[:2]) else 1.0
    assert err < 0.012, (move, err)
    assert err < ident * 0.35 or ident < 0.03, (move, err, ident)               # and the move is big enough that ignoring it would show


def test_a_glow_is_drawn_where_the_camera_projects_its_light(browser_ok, tmp_path):
    tl = timeline([key(0), key(24, cam_x=90.0, cam_y=10.0, zoom=1.2, roll=3.0), key(48, cam_x=180.0, cam_z=0.2, zoom=1.0)])
    sc = scene([{"id": "glow", "kind": "glow", "lights": [lamp(x=100, y=120, z=0.9, radius_px=20), lamp(x=330, y=100, z=2.5, radius_px=24)]}])
    rep = fx.render_fx(sc, tl, tmp_path, frames=range(0, FRAMES, 4), preview=False)
    assert rep["glow_error_px"] is not None and rep["glow_error_px"] <= fx.GLOW_TOL_PX
    assert rep["glow_error_px"] < 0.1                                           # measured: a few hundredths of a pixel
    assert rep["passed"]


def test_a_near_lamp_slides_across_the_picture_faster_than_a_far_one(browser_ok):
    sc = scene([{"id": "glow", "kind": "glow", "lights": [lamp(x=300, y=60, z=0.8, radius_px=14, flicker=0), lamp(x=300, y=200, z=3.0, radius_px=14, flicker=0)]}])
    got = frames_of(sc, timeline([key(0), key(48, cam_x=90.0)]), [0, 48])
    moved = []
    for row in (60, 200):
        peaks = []
        for i in (0, 48):
            a = alpha(got[i]["glow"])
            band = a[max(row - 8, 0):row + 9]
            peaks.append(float((band.sum(axis=0) * np.arange(SIZE[0])).sum() / band.sum()))
        moved.append(peaks[1] - peaks[0])
    assert moved[0] == pytest.approx(-90 / 0.8, abs=1.0) and moved[1] == pytest.approx(-90 / 3.0, abs=1.0)


def test_glow_has_a_hot_core_a_soft_halo_and_follows_the_flicker(browser_ok):
    still = scene([{"id": "glow", "kind": "glow", "lights": [lamp(x=240, y=135, z=1.0, radius_px=30, intensity=0.9, flicker=0.0)]}])
    img = frames_of(still, timeline([key(0), key(48)]), [5])[5]["glow"]
    cx, cy = 240, 135
    centre, edge, rim, far = img[cy, cx], img[cy, cx + 15], img[cy, cx + 30], img[cy, cx + 90]
    assert centre[3] >= 235 and min(centre[:3]) >= 210                          # hot core: opaque and near white
    assert 40 < edge[3] < centre[3] - 60 and 4 < rim[3] < edge[3] // 2 and far[3] <= 3     # a halo that fades smoothly, gone by three radii
    assert edge[2] > edge[0] + 40                                               # the halo has the lamp's warm colour (BGR: red above blue)
    steps = np.diff([float(frames_of(scene([{"id": "glow", "kind": "glow", "lights": [lamp(x=240, y=135, z=1.0, radius_px=30, intensity=0.9, flicker=0.3)]}]),
                                       timeline([key(0), key(48)]), [i])[i]["glow"][cy, cx + 20, 3]) for i in range(0, 24, 3)])
    assert np.abs(steps).max() > 3                                              # the halo breathes with the planned flicker


def test_the_preview_video_lays_petals_and_glow_between_the_planes(browser_ok, tmp_path):
    bg = {"id": "bg", "z": 3.0, "offset": [0.0, 0.0], "rgba": solid(bgr=(90, 70, 60)), "valid": solid()[..., 3]}
    post = np.zeros((SIZE[1], SIZE[0], 4), np.uint8)
    post[:, 220:260] = (40, 160, 60, 255)
    fence = {"id": "fence", "z": 0.5, "offset": [0.0, 0.0], "rgba": post, "valid": post[..., 3]}
    rep = fx.render_fx(scene(), timeline(), tmp_path, planes=[bg, fence], frames=range(0, FRAMES, 6))
    assert rep["passed"] and (tmp_path / "preview.mp4").is_file()
    cap = cv2.VideoCapture(str(tmp_path / "preview.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(range(0, FRAMES, 6))
    cap.release()


def test_software_rendering_flag_works_for_machines_without_a_gpu(browser_ok, tmp_path):
    rep = fx.render_fx(scene(), timeline(), tmp_path, frames=range(0, 2), preview=False, force_software=True)
    assert rep["software_rendering"] and rep["passed"]
    assert (tmp_path / "fx_petals_0001.png").is_file()


def test_an_out_of_range_frame_is_refused(tmp_path):
    with pytest.raises(UserError, match="outside the timeline"):
        fx.render_fx(scene(), timeline(), tmp_path, frames=range(40, 60))


# -- project level ----------------------------------------------------------------------------------------------------------------

@pytest.fixture
def project(tmp_path):
    pdir = tmp_path / "proj"
    shot = pdir / "shots" / "shot_002"
    shot.mkdir(parents=True)
    (shot / "timeline.json").write_text(json.dumps(timeline()))
    (pdir / "project.json").write_text(json.dumps({"version": 1, "name": "proj"}))
    (pdir / "history.jsonl").write_text("")
    return pdir


def test_the_cli_writes_an_example_scene_then_renders_it_and_verifies_determinism(browser_ok, project, capsys, monkeypatch):
    from layered_engine.cli import main

    monkeypatch.setattr(fx, "resolve_project", lambda arg: Path(arg))
    assert main(["fx", str(project), "shot_002", "--example"]) == 0
    scene_file = project / "shots" / "shot_002" / "fx_scene.json"
    assert contracts.validate_fx_scene(json.loads(scene_file.read_text())) == []
    assert main(["fx", str(project), "shot_002", "--example"]) == 2                       # never overwrites
    capsys.readouterr()
    assert main(["fx", str(project), "shot_002", "--frames", "0", "3", "--no-preview", "--verify", "--seed", "5"]) == 0
    out = capsys.readouterr().out
    assert "seed 5" in out and "deterministic: yes" in out and "PASSED" in out
    folder = project / "shots" / "shot_002" / "fx" / "render_v001"
    assert (folder / "fx_petals_0000.png").is_file() and (folder / "fx_lamp_glow_0003.png").is_file()
    report = json.loads((folder / "report.json").read_text())
    assert report["passed"] and report["deterministic"] and report["seed"] == 5
    assert main(["fx", str(project), "shot_002", "--frames", "0", "3", "--no-preview", "--seed", "5"]) == 0
    again = json.loads((project / "shots" / "shot_002" / "fx" / "render_v002" / "report.json").read_text())
    assert again["layers"]["petals"]["digest"] == report["layers"]["petals"]["digest"]      # a second run reproduces the first


def test_a_shot_without_a_timeline_or_scene_says_what_to_run(project):
    (project / "shots" / "shot_002" / "timeline.json").unlink()
    with pytest.raises(UserError, match="camera-test"):
        fx.run_shot(project, "shot_002")
    (project / "shots" / "shot_002" / "timeline.json").write_text(json.dumps(timeline()))
    with pytest.raises(UserError, match="--example"):
        fx.run_shot(project, "shot_002")
