import numpy as np

from layered_engine.intake import shots
from layered_engine.testing.synth import expected_cut_frames


def test_shots_from_cuts_contiguous():
    out = shots.shots_from_cuts([10, 30], 50)
    assert [(s["start_f"], s["end_f"]) for s in out] == [(0, 9), (10, 29), (30, 49)]
    assert [s["id"] for s in out] == ["shot_001", "shot_002", "shot_003"]


def test_is_flash_detects_same_picture_after_spike():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
    white = np.full_like(a, 255)
    flash_seq = np.stack([a] * 10 + [white] * 2 + [a] * 10)
    cut_seq = np.stack([a] * 10 + [b] * 10)
    assert shots.is_flash(flash_seq, 10)
    assert not shots.is_flash(cut_seq, 10)


def test_synthetic_cuts_found_and_flash_ignored(intake_done):
    pdir, truth, result = intake_done
    doc = result["shots"]
    found = [c["f"] for c in doc["cuts"]]
    expected = expected_cut_frames(truth)
    assert len(found) == len(expected), (found, expected)
    for f, e in zip(found, expected):
        assert abs(f - e) <= 1, (found, expected)
    # flash inside shot 5 must not split it
    flash_f = round(truth["shots"][4]["flash_s"][0] * 24)
    assert all(abs(f - flash_f) > 3 for f in found)
    # coverage: contiguous, every frame once
    s = doc["shots"]
    assert s[0]["start_f"] == 0 and s[-1]["end_f"] == doc["frames"] - 1
    assert all(b["start_f"] == a["end_f"] + 1 for a, b in zip(s, s[1:]))
    assert doc["detector"]["name"] == "AdaptiveDetector" and doc["detector"]["min_scene_len"] == 12
    assert (pdir / "intake" / "shots.json").is_file()
