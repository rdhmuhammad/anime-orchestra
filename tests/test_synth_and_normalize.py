import json

import numpy as np

from layered_engine import media
from layered_engine.intake.normalize import make_proxy, source_frame
from layered_engine.project import load_project, read_history
from layered_engine.testing import synth


def test_synth_clip_matches_truth(synth_clip):
    path, truth = synth_clip
    info = media.probe(path)
    assert (info["width"], info["height"]) == (960, 540)
    assert info["fps_fraction"] == "24000/1001"
    assert info["frames"] == len(synth.SHOTS) * synth.FRAMES_PER_SHOT
    on_disk = json.loads(path.with_suffix(".truth.json").read_text())
    assert on_disk["cuts_s"] == truth["cuts_s"] and len(truth["cuts_s"]) == len(synth.SHOTS) - 1


def test_synth_is_deterministic(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    synth.generate(a, seed=3)
    synth.generate(b, seed=3)
    fa = next(media.iter_frames(a, start=70))
    fb = next(media.iter_frames(b, start=70))
    assert np.array_equal(fa, fb)


def test_proxy_is_24fps_480p(synth_project):
    pdir, truth = synth_project
    proj = load_project(pdir)
    proxy = media.probe(pdir / "intake" / "proxy.mp4")
    assert proxy["fps_fraction"] == "24/1"
    assert proxy["height"] == 480 and proxy["width"] % 2 == 0
    assert abs(proxy["width"] / proxy["height"] - 960 / 540) < 0.01
    assert abs(proxy["frames"] - round(truth["duration_s"] * 24)) <= 1
    assert proj["proxy"]["frames"] == proxy["frames"]
    assert proj["source_info"]["fps_fraction"] == "24000/1001"
    assert {"python", "numpy", "opencv", "scenedetect", "ffmpeg"} <= proj["tool_versions"].keys()
    assert any(e["event"] == "intake_normalize" for e in read_history(pdir))


def test_no_frame_sequences_written(synth_project):
    """Only storyboard frames may exist as PNG (at most one per shot); never frame sequences."""
    pdir, truth = synth_project
    pngs = list(pdir.rglob("*.png"))
    assert all(p.parent.name == "storyboard" and p.parent.parent.parent.name == "shots" for p in pngs)
    assert len(pngs) <= len(truth["shots"])


def test_make_proxy_is_cached(synth_project):
    pdir, _ = synth_project
    before = (pdir / "intake" / "proxy.mp4").stat().st_mtime_ns
    make_proxy(pdir)
    assert (pdir / "intake" / "proxy.mp4").stat().st_mtime_ns == before


def test_source_frame_is_full_res_and_on_timeline(synth_project):
    pdir, truth = synth_project
    # project frame 24 = 1.0 s; the flash shot's white frames must come back white at full res
    flash_t = truth["shots"][4]["flash_s"][0]
    frame = source_frame(pdir, int(np.ceil(flash_t * 24)))
    assert frame.shape == (540, 960, 3)
    assert frame.mean() > 245
