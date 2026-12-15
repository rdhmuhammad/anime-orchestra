import cv2
import numpy as np
import pytest

from layered_engine.intake import camera_check
from layered_engine.project import DEFAULT_SETTINGS, read_history

CFG = DEFAULT_SETTINGS["intake"]["camera"]


def test_classify_reasons_are_readable():
    m = {"pan_pct": [23.4, 0.0], "scale_pct": 0.1, "rot_deg": 0.0, "bg_residual_pct": 1.0}
    assert camera_check.classify(m, CFG) == ("rejected", "pan 23% > 10%", "truck")
    m = {"pan_pct": [0.2, 0.1], "scale_pct": 3.0, "rot_deg": 2.0, "bg_residual_pct": 9.0}
    status, reason, move = camera_check.classify(m, CFG)
    assert status == "rejected" and move == "hold"
    assert "zoom 3.0% > 2%" in reason and "rotation 2.0° > 1°" in reason and "background moving 9.0% > 5%" in reason
    assert camera_check.classify({"pan_pct": [6, 0], "scale_pct": 0, "rot_deg": 0, "bg_residual_pct": 0}, CFG)[0] == "accepted"


def test_pure_translation_is_measured_without_drift():
    rng = np.random.default_rng(1)
    world = (rng.random((240, 600)) * 255).astype(np.uint8)
    world = np.asarray(__import__("cv2").GaussianBlur(world, (3, 3), 0))
    frames = [world[:, x:x + 427].copy() for x in range(0, 41)]  # 40 px over 41 frames ≈ 9.4%
    m = camera_check.analyse_pairs(frames)
    assert m["pan_pct"][0] == pytest.approx(100 * 40 / 427, abs=0.3)
    assert m["pan_pct"][1] < 0.3 and m["rot_deg"] < 0.2 and m["scale_pct"] < 0.3
    assert m["bg_residual_pct"] < 1.0


@pytest.fixture(scope="module")
def checked(intake_done):
    pdir, truth, result = intake_done
    return result["shots"], truth, pdir


def test_synthetic_shots_classified_as_truth(checked):
    doc, truth, _ = checked
    assert len(doc["shots"]) == len(truth["shots"])
    for got, exp in zip(doc["shots"], truth["shots"]):
        assert got["status"] == exp["expect"], (exp["name"], got)
        if exp["expect"] == "rejected":
            assert exp["reason_contains"] in got["reason"], (exp["name"], got["reason"])
        else:
            assert got["camera"]["move"] == exp["move"], (exp["name"], got["camera"])
            assert "reason" not in got


def test_slow_pan_measured_within_one_point(checked):
    doc, truth, _ = checked
    assert doc["shots"][1]["camera"]["pan_pct"][0] == pytest.approx(truth["shots"][1]["pan_pct"], abs=1.0)


def test_camera_check_logged(checked):
    _, _, pdir = checked
    events = [e for e in read_history(pdir) if e["event"] == "intake_camera_check"]
    assert events and events[-1]["rejected"] == 2


def test_big_moving_object_is_not_camera_motion():
    """Real-clip regression (2026-12-14): a train covering most of the frame faked a 4.9% zoom and 1.1° rotation."""
    import cv2

    rng = np.random.default_rng(2)
    world = cv2.GaussianBlur((rng.random((240, 427)) * 255).astype(np.uint8), (3, 3), 0)
    train = cv2.GaussianBlur((rng.random((150, 900)) * 255).astype(np.uint8), (3, 3), 0)
    frames = []
    for k in range(60):
        f = world.copy()
        x = 427 - k * 15                      # the "train" slides left across the frame, 15 px per frame
        a, b = max(x, 0), min(x + 900, 427)
        if b > a:
            f[60:210, a:b] = train[:, a - x:b - x]
        frames.append(f)
    m = camera_check.analyse_pairs(frames)
    status, reason, move = camera_check.classify(m, CFG)
    assert m["scale_pct"] < 1.0 and m["rot_deg"] < 0.5 and max(m["pan_pct"]) < 1.0, m
    assert move == "hold"


def test_unmeasurable_camera_is_rejected():
    m = {"pan_pct": [0, 0], "scale_pct": 0, "rot_deg": 0, "bg_residual_pct": 0, "unreliable_pct": 80.0}
    status, reason, _ = camera_check.classify(m, CFG)
    assert status == "rejected" and "unmeasurable" in reason


def test_single_frame_estimate_spike_does_not_decide_the_extent():
    """Real-clip regression (2026-12-14): one badly matched frame (rotation -0.7°) rejected a calm handheld shot."""
    assert camera_check._median_filter([0, 0, 0, 5, 0, 0, 0]) == [0.0] * 7
    assert camera_check._median_filter([0, 1, 2, 3, 4, 5, 6]) == [0, 1, 2, 3, 4, 5, 6]   # a steady move is untouched
    assert camera_check._median_filter([7.0]) == [7.0] and camera_check._median_filter([1, 2]) == [1.0, 2.0]
    rng = np.random.default_rng(4)
    base = cv2.GaussianBlur((rng.random((240, 427)) * 255).astype(np.uint8), (5, 5), 0)
    frames = [base.copy() for _ in range(30)]
    h, w = base.shape
    frames[15] = cv2.warpAffine(base, cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0), (w, h))   # one frame off by 3°
    m = camera_check.analyse_pairs(frames)
    assert m["rot_deg"] < 0.3, m


def _walker_clip(n=40):
    """Static textured background, a big textured 'character' walking 6 px/frame (ground truth box per frame)."""
    rng = np.random.default_rng(5)
    bg = cv2.GaussianBlur((rng.random((240, 427)) * 255).astype(np.uint8), (3, 3), 0)
    body = cv2.GaussianBlur((rng.random((140, 90)) * 255).astype(np.uint8), (3, 3), 0)
    frames, boxes = [], []
    for k in range(n):
        f, x = bg.copy(), 40 + 6 * k
        f[70:210, x:x + 90] = body
        frames.append(f)
        boxes.append((x, 70, x + 90, 210))
    return frames, boxes


def _box_mask(box, shape=(240, 427)):
    m = np.zeros(shape, np.uint8)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = 255
    return m


def test_walking_character_is_masked_out_of_the_residual():
    """TASK-018: a walking character on a static background must be accepted, and its motion must not count."""
    frames, boxes = _walker_clip()
    unmasked = camera_check.analyse_pairs(frames)
    masks = [_box_mask(b) if k % camera_check.MASK_EVERY == 0 else None for k, b in enumerate(boxes)]
    keeps = camera_check.character_keeps(masks, [None] * len(frames))
    masked = camera_check.analyse_pairs(frames, keeps)
    assert unmasked["bg_residual_pct"] > 3.0, unmasked          # without masks the walker looks like a moving background
    assert masked["bg_residual_pct"] < 0.5 < 3.0 < unmasked["bg_residual_pct"], masked
    assert camera_check.classify(masked, CFG)[0] == "accepted"


def test_character_keeps_cover_frames_between_key_frames_and_merge_overlays():
    frames, boxes = _walker_clip(9)
    masks = [_box_mask(b) if k in (0, 4, 8) else None for k, b in enumerate(boxes)]
    overlay = np.full((240, 427), 255, np.uint8)
    overlay[:10, :] = 0
    keeps = camera_check.character_keeps(masks, [overlay] * 9)
    assert all(k.shape == (240, 427) for k in keeps)
    for k, box in enumerate(boxes):                       # the walker at frame k is inside the ignored area
        x0, y0, x1, y1 = box
        assert not keeps[k][y0:y1, x0:x1].any(), k
    assert not keeps[3][:10].any() and keeps[3][100, 420] == 255   # overlay kept, far background still analysed
    assert camera_check.character_keeps([None] * 3, [None] * 3) == [None] * 3


def test_masks_run_on_proxy_frames_only_every_few_frames(synth_project, monkeypatch):
    """The segmentation callable gets proxy-sized frames, and only every MASK_EVERY-th frame of a shot."""
    pdir, _ = synth_project
    from layered_engine.project import load_project

    proxy = load_project(pdir)["proxy"]
    seen = []

    def fake(bgr):
        seen.append(bgr.shape[:2])
        return np.zeros(bgr.shape[:2], np.float32)

    monkeypatch.setattr(camera_check, "character_masker", lambda project_dir, model: fake)
    doc = camera_check.check_shots(pdir)
    assert seen and all(s == (proxy["height"], proxy["width"]) for s in seen)
    total = sum(s["end_f"] - s["start_f"] + 1 for s in doc["shots"])
    assert len(seen) <= total / camera_check.MASK_EVERY + len(doc["shots"])
    assert doc["camera_check"]["character_masks"]["model"] == "anime"
