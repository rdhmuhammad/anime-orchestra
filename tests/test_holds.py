import numpy as np
import pytest

from layered_engine.intake import holds


def frames_from(pattern):
    """pattern like 'aabbbc' -> frames where equal letters are identical drawings."""
    rng = np.random.default_rng(0)
    pics = {}
    for ch in pattern:
        pics.setdefault(ch, (rng.random((60, 80)) * 255).astype(np.uint8))
    return [pics[ch].copy() for ch in pattern]


def test_detect_holds_points_to_last_distinct():
    assert holds.detect_holds(frames_from("aabbbc")) == [0, 0, 2, 2, 2, 5]


def test_hold_never_spans_a_cut():
    assert holds.detect_holds(frames_from("aaaa"), {2}) == [0, 0, 2, 2]


def test_small_noise_is_still_a_hold():
    f = frames_from("a")[0]
    noisy = np.clip(f.astype(int) + np.random.default_rng(1).integers(-5, 6, f.shape), 0, 255).astype(np.uint8)
    assert holds.detect_holds([f, noisy]) == [0, 0]


@pytest.mark.parametrize("pattern,label", [
    ("abcdefghij", "on_1s"),
    ("aabbccddeeff", "on_2s"),
    ("abbcccdddeeeffg", "on_3s"),
    ("aaaaaaaaab", "still"),
    ("abbcdddeffg", "mixed"),
])
def test_summarize(pattern, label):
    hold_of = holds.detect_holds(frames_from(pattern))
    assert holds.summarize(hold_of, 0, len(pattern) - 1) == label


def test_synthetic_hold_labels(intake_done):
    import json

    pdir, truth, result = intake_done
    labels = {exp["name"]: got["holds"] for exp, got in zip(truth["shots"], result["shots"]["shots"])}
    assert labels["on_twos"] == "on_2s"
    assert labels["static"] == "on_1s"
    hold_of = json.loads((pdir / "intake" / "holds.json").read_text())["hold_of"]
    on2 = result["shots"]["shots"][5]
    seg = hold_of[on2["start_f"]:on2["end_f"] + 1]
    held = sum(1 for i, h in enumerate(seg, on2["start_f"]) if h != i)
    assert held >= 0.45 * len(seg)  # ~every second frame repeats the drawing
