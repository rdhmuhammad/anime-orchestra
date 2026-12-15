"""Phase 4 done test machinery (TASK-032): the z-order compositor, the character library, memory and the whole run."""

import json
import shutil

import cv2
import numpy as np
import pytest

from conftest import needs_ffmpeg
from layered_engine import library, media, memwatch
from layered_engine.errors import UserError
from layered_engine.gates import gate0, gate1, gate2, gate3
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate, cutout
from layered_engine.project import read_history
from layered_engine.render import camera, compose, encode, phase4

GREEN = np.array([60, 200, 60], np.uint8)


def fill_green(rgb, hole):
    out = rgb.copy()
    out[hole > 127] = GREEN[::-1]
    return out


@pytest.fixture
def proj(intake_done, tmp_path):
    """Two chunks of two shots: shots 1+2 then 5+6 (3 and 4 are rejected)."""
    from layered_engine import workspace

    src, _, _ = intake_done
    root = workspace.init_workspace(tmp_path / "ws")
    dst = workspace.projects_dir(root) / src.name
    shutil.copytree(src, dst)
    gate0.set_chunk_budget(dst, 720, 2)
    gate0.approve(dst)
    return dst


def events(p, name):
    return [e for e in read_history(p) if e["event"] == name]


def prep(p, shot, **kw):
    return phase4.prepare_shot(p, shot, runner=fill_green, pan_segment=None, **kw)


# =========================================================================================================================
# memory
# =========================================================================================================================

def test_peak_memory_sees_an_allocation_and_reports_the_ram():
    with memwatch.PeakMemory(interval=0.01) as m:
        block = np.ones(60 * 1024 * 1024, np.uint8)            # ~60 MB, touched so it is resident
        block[::4096] = 2
        import time

        time.sleep(0.1)
        del block
    rep = m.report()
    assert m.peak_mb >= m.start_mb + 40 and rep["samples"] >= 3 and rep["total_ram_mb"] > 1000 and rep["interval_s"] == 0.01


# =========================================================================================================================
# the compositor
# =========================================================================================================================

def test_the_compositor_needs_a_timeline(proj):
    with pytest.raises(UserError, match="no timeline.json"):
        compose.ShotComposer(proj, "shot_001")


def test_a_hold_shot_shows_the_plate_with_the_character_over_it(proj, fake_model):
    prep(proj, "shot_001")
    comp = compose.ShotComposer(proj, "shot_001")
    assert comp.describe()["characters"] == ["char_01"] and comp.total == 60
    frame = comp.render(10)
    small = lambda img: cv2.resize(img, comp.size, interpolation=cv2.INTER_AREA)         # noqa: E731  plate and cutout are storyboard-sized, the camera counts proxy pixels
    plate = small(cv2.imread(str(next((proj / "shots/shot_001/layers").glob("plate_v*/bg_plate.png")))))
    char = small(cv2.imread(str(next((proj / "shots/shot_001/layers").glob("v001/char_01.png"))), cv2.IMREAD_UNCHANGED))
    a = char[..., 3:4].astype(np.float32) / 255
    expect = np.rint(char[..., :3] * a + plate * (1 - a)).astype(np.uint8)
    assert frame.shape == plate.shape and np.abs(frame.astype(int) - expect.astype(int)).max() <= 1   # plate + cutout, nothing else
    assert (frame != plate).any(axis=2).sum() > 100                                                   # the character is really drawn
    assert np.array_equal(comp.render(10), frame) and not np.array_equal(comp.render(0)[:0], frame)


def test_frames_outside_the_timeline_are_refused(proj, fake_model):
    prep(proj, "shot_001")
    comp = compose.ShotComposer(proj, "shot_001")
    with pytest.raises(UserError, match="outside"):
        comp.render(60)


def test_a_card_in_front_of_a_nearer_plane_is_hidden_by_it(proj, fake_model):
    prep(proj, "shot_001")
    comp = compose.ShotComposer(proj, "shot_001")
    h, w = comp.size[1], comp.size[0]
    wall = np.zeros((h, w, 4), np.uint8)
    wall[..., 2] = 255
    wall[..., 3] = 255
    wall[:, : w // 2 + 1] = 0                                 # a red foreground wall over the right half, nearer than z_ref
    comp.planes = comp.planes + [{"id": "wall", "z": comp.z_ref * 0.5, "offset": [0.0, 0.0], "rgba": wall, "valid": wall[..., 3]}]
    frame = comp.render(0)
    assert (frame[:, w // 2 + 2:, 2] > 240).all() and (frame[:, w // 2 + 2:, :2] < 15).all()           # the wall hides the character


def test_fx_and_prop_passes_are_laid_between_the_planes_at_their_depth(proj, fake_model):
    prep(proj, "shot_001")
    shot = proj / "shots" / "shot_001"
    base = compose.ShotComposer(proj, "shot_001").render(5)
    out = shot / "fx" / "render_v001"
    out.mkdir(parents=True)
    h, w = base.shape[:2]
    px = np.zeros((h, w, 4), np.uint8)
    px[20:60, 20:60] = (0, 0, 255, 255)                       # an opaque red square
    for i in range(60):
        cv2.imwrite(str(out / f"fx_petals_{i:04d}.png"), px)
    (out / "fx_scene.json").write_text(json.dumps({"seed": 1, "layers": [{"id": "petals", "kind": "petals", "depth_z": [0.5, 2.0]}]}))
    comp = compose.ShotComposer(proj, "shot_001")
    assert comp.describe()["fx"] == ["petals"]
    frame = comp.render(5)
    assert (frame[20:60, 20:60] == (0, 0, 255)).all()
    assert np.array_equal(frame[100:], base[100:])           # nothing else changed
    assert compose.ShotComposer(proj, "shot_001", with_passes=False).describe()["fx"] == []


def test_a_panning_shot_follows_the_camera_track(proj, fake_model):
    prep(proj, "shot_002")
    comp = compose.ShotComposer(proj, "shot_002")
    f0, f59 = comp.render(0), comp.render(59)
    assert comp.timeline["camera"]["move"] == "truck"
    shift, _ = cv2.phaseCorrelate(cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(f59, cv2.COLOR_BGR2GRAY).astype(np.float32))
    assert abs(abs(shift[0]) - 0.06 * comp.size[0]) < 3         # the 6 % truck of the synthetic shot (51 px of 854)


def test_output_size_is_applied(proj, fake_model):
    prep(proj, "shot_001")
    assert compose.ShotComposer(proj, "shot_001", (480, 270)).render(0).shape == (270, 480, 3)


# =========================================================================================================================
# the layered frame source and Gate 3's preview
# =========================================================================================================================

@needs_ffmpeg
def test_the_layered_source_refuses_an_unapproved_shot_and_renders_an_approved_one(proj, fake_model):
    src = compose.LayeredFrames(proj)
    with pytest.raises(UserError, match="shot_001 is not ready to render"):
        list(src({"id": "shot_001", "split_of": None, "start_f": 0, "end_f": 59, "n": 60}))
    prep(proj, "shot_001")
    frames = list(src({"id": "shot_001", "split_of": None, "start_f": 0, "end_f": 59, "n": 60}))
    assert len(frames) == 60 and frames[0].shape == (540, 960, 3) and src.used["shot_001"]["characters"] == ["char_01"]


@needs_ffmpeg
def test_the_composite_preview_is_what_gate_3_reviews(proj, fake_model):
    prep(proj, "shot_001")
    sources = gate3.preview_sources(proj, "shot_001")
    assert sources[0]["kind"] == "composite"
    info = media.probe(proj / sources[0]["file"])
    assert info["fps"] == pytest.approx(12.0) and info["frames"] == 30 and info["height"] == 240
    assert gate3.status(proj, "shot_001") == "approved" and gate3.latest_proxy(proj, "shot_001")


# =========================================================================================================================
# the library
# =========================================================================================================================

def test_only_an_approved_character_can_be_published(proj, fake_model):
    with pytest.raises(UserError, match="Gate 2 is not approved"):
        library.publish(proj, "shot_001", "hero")
    prep(proj, "shot_001")
    with pytest.raises(UserError, match="lowercase"):
        library.publish(proj, "shot_001", "Hero Man")
    rec = library.publish(proj, "shot_001", "hero", note="chunk 1")
    assert rec["version"] == "v001" and rec["published"] and rec["source"]["shot"] == "shot_001"
    entry = library.read(proj, "hero")
    original = next((proj / "shots/shot_001/layers").glob("v001/char_01.png")).read_bytes()
    assert (entry["dir"] / "char_01.png").read_bytes() == original and entry["canvas"] == [960, 540]
    (ev,) = events(proj, "library_publish")
    assert ev["name"] == "hero" and ev["inputs_hash"] == f"sha256:{entry['sha256']}"
    assert library.libraries_dir(proj).name == "libraries" and library.libraries_dir(proj).is_dir()


def test_publishing_the_same_bytes_again_is_a_no_op_and_changed_bytes_make_a_new_version(proj, fake_model):
    prep(proj, "shot_001")
    first = library.publish(proj, "shot_001", "hero")
    again = library.publish(proj, "shot_001", "hero")
    assert again["published"] is False and again["version"] == "v001" and len(library.versions(proj, "hero")) == 1
    assert first["sha256"] == again["sha256"]
    prep(proj, "shot_002")
    other = library.publish(proj, "shot_002", "hero")
    assert other["version"] == "v002" and len(library.versions(proj, "hero")) == 2
    assert library.read(proj, "hero", "v001")["sha256"] == first["sha256"]                # the old version is untouched


def test_a_library_image_that_changed_is_refused(proj, fake_model):
    prep(proj, "shot_001")
    rec = library.publish(proj, "shot_001", "hero")
    (library.read(proj, "hero")["dir"] / rec["file"]).write_bytes(b"tampered")
    with pytest.raises(UserError, match="changed since it was published"):
        library.read(proj, "hero")
    with pytest.raises(UserError, match="no character 'nobody'"):
        library.read(proj, "nobody")
    with pytest.raises(UserError, match="has no hero v009"):
        library.read(proj, "hero", "v009")


def test_reuse_puts_the_approved_art_into_another_shot(proj, fake_model):
    prep(proj, "shot_001")
    lib = library.publish(proj, "shot_001", "hero")
    res = prep(proj, "shot_005", reuse="hero")
    assert "library:hero" in res["did"] and "gate_2" in res["did"] and gate3.status(proj, "shot_005") == "approved"
    (ref,) = phase4.manifest_library_refs(proj, "shot_005")
    assert ref["name"] == "hero" and ref["version"] == "v001" and ref["sha256"] == lib["sha256"] and ref["source"]["shot"] == "shot_001"
    folder = clean_plate.latest_version(proj / "shots/shot_005/layers", "manifest_v")
    layer = next(m for m in json.loads((folder / "layers_manifest.json").read_text()) if m["type"] == "character_part")
    art = folder / layer["file"]
    assert ref["placement"]["identical_pixels"] and art.read_bytes() == (library.read(proj, "hero")["dir"] / "char_01.png").read_bytes()
    assert gate2.status(proj, "shot_005") == "approved"
    assert phase4.manifest_library_refs(proj, "shot_001") == []
    (ev,) = events(proj, "library_reuse")
    assert ev["shot"] == "shot_005" and ev["inputs_hash"] == f"sha256:{lib['sha256']}"
    assert compose.ShotComposer(proj, "shot_005").describe()["reused"] == ["hero@v001"]
    with pytest.raises(UserError, match="already comes from the library"):
        library.publish(proj, "shot_005", "hero2")


def test_library_art_may_stick_out_of_the_hole_but_the_shots_own_art_may_not(proj, fake_model):
    from layered_engine import contracts

    prep(proj, "shot_001")
    folder = clean_plate.latest_version(proj / "shots/shot_001/layers", "manifest_v")
    layers = json.loads((folder / "layers_manifest.json").read_text())
    char = next(m for m in layers if m["type"] == "character_part")
    big = np.zeros((540, 960, 4), np.uint8)
    big[...] = (10, 20, 30, 255)                                      # opaque everywhere: far outside the plate's hole
    cv2.imwrite(str(folder / "big.png"), big)
    char.update(file="big.png", bounds=[0, 0, 960, 540])
    assert any("not covered by the clean plate's hole" in e for e in contracts.validate_layers_manifest(layers, folder))
    char["library"] = {"name": "hero", "version": "v001", "sha256": "0" * 64}
    assert contracts.validate_layers_manifest(layers, folder) == []


def test_a_reused_character_is_moved_so_its_feet_meet_the_shots_own(proj, fake_model):
    prep(proj, "shot_001")
    library.publish(proj, "shot_001", "hero")
    entry = library.read(proj, "hero")
    img = cv2.imread(str(entry["dir"] / entry["file"]), cv2.IMREAD_UNCHANGED)
    (lx, ly), (bx, by, bw, bh) = entry["pivot_xy"], entry["bounds"]
    # another shot's character: feet 12 px to the right and 7 px up, a quarter shorter
    shot_pivot, shot_bounds = [lx + 12, ly - 7], [bx + 12, by - 7, bw, bh * 0.75]
    moved, info = library.align(img, entry["pivot_xy"], entry["bounds"], shot_pivot, shot_bounds, (img.shape[1], img.shape[0]))
    assert info["identical_pixels"] is False and info["scale"] == pytest.approx(0.75) and info["dx"] == pytest.approx(12) and info["dy"] == pytest.approx(-7)
    ys, xs = np.nonzero(moved[..., 3] > 128)
    assert ys.max() == pytest.approx(shot_pivot[1], abs=2)                                  # feet land on the shot's feet
    assert (ys.max() - ys.min()) == pytest.approx(0.75 * bh, abs=3)                         # and it is as tall as the shot's character
    assert abs((xs.min() + xs.max()) / 2 - shot_pivot[0]) < 3
    same, info = library.align(img, entry["pivot_xy"], entry["bounds"], entry["pivot_xy"], entry["bounds"], (img.shape[1], img.shape[0]))
    assert info["identical_pixels"] and same is img


# =========================================================================================================================
# the whole done test
# =========================================================================================================================

@pytest.mark.slow
@needs_ffmpeg
def test_the_done_test_runs_end_to_end_and_reports(proj, fake_model):
    rep = phase4.run_done_test(proj, "hero", runner=fill_green, min_seconds=5.0, min_shots=2, pan_segment=None)
    got = {c["id"]: c for c in rep["checks"]}
    assert rep["passed"], [c for c in rep["checks"] if not c["passed"]]
    assert set(got) == {"chunk", "memory", "no_images", "layered", "frames", "reuse"}
    assert rep["chunks"] == ["chunk_01", "chunk_02"] and rep["library"]["source"]["shot"] == "shot_001"
    assert {r["shot"] for r in rep["reused"]} == {"shot_005", "shot_006"} and all(r["sha256"] == rep["library"]["sha256"] for r in rep["reused"])
    assert [e["frames"] for e in rep["encode"]] == [120, 120] and rep["master"]["frames"] == 360
    assert rep["memory"]["peak_mb"] > 0 and rep["memory"]["budget_mb"] > rep["memory"]["peak_mb"]
    assert media.probe(proj / rep["encode"][0]["file"])["frames"] == 120
    assert (proj / rep["file"]).is_file() and events(proj, "phase4_done_test")[0]["passed"] is True
    c1 = json.loads(next((proj / "output").glob("chunk_01_v*.json")).read_text())
    assert c1["layered"] is True and c1["memory"]["peak_rss_mb"] > 0 and c1["frame_files_written"] == 0 and c1["note"] is None
    # a second run adds a version and never rewrites the first
    again = phase4.run_done_test(proj, "hero", runner=fill_green, min_seconds=5.0, pan_segment=None)
    assert again["file"] != rep["file"] and again["passed"] and len(list((proj / "output").glob("done_test_v*.json"))) == 2


@pytest.mark.slow
@needs_ffmpeg
def test_a_chunk_shorter_than_30_s_fails_the_length_check(proj, fake_model):
    rep = phase4.run_done_test(proj, "hero", runner=fill_green, pan_segment=None, join=False)       # default: 30 s
    got = {c["id"]: c for c in rep["checks"]}
    assert not rep["passed"] and not got["chunk"]["passed"] and "5.0 s" in got["chunk"]["detail"] and got["reuse"]["passed"]


@pytest.mark.slow
@needs_ffmpeg
def test_one_chunk_cannot_show_reuse_and_a_tiny_budget_fails_memory(proj, fake_model):
    rep = phase4.run_done_test(proj, "hero", chunks=["chunk_01"], runner=fill_green, min_seconds=5.0, memory_budget_mb=1, pan_segment=None)
    got = {c["id"]: c for c in rep["checks"]}
    assert not got["reuse"]["passed"] and "second chunk" in got["reuse"]["detail"] and not got["memory"]["passed"]
    assert rep["master"] is None
    with pytest.raises(UserError, match="no such chunk"):
        phase4.run_done_test(proj, "hero", chunks=["chunk_09"], runner=fill_green)


def test_the_done_test_needs_an_approved_plan(intake_done, tmp_path):
    src, _, _ = intake_done
    dst = tmp_path / "fresh"
    shutil.copytree(src, dst)
    with pytest.raises(UserError, match="Gate 0 is not approved"):
        phase4.run_done_test(dst)
    with pytest.raises(UserError, match="no library to publish to"):
        library.libraries_dir(dst)
