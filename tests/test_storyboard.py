import cv2
import numpy as np
import pytest

from layered_engine import media
from layered_engine.intake import storyboard
from layered_engine.project import load_project


def test_pick_sharpest_ties_go_earliest():
    assert storyboard.pick_sharpest([1.0, 3.0, 3.0, 2.0]) == 1
    assert storyboard.pick_sharpest([5.0]) == 0


def test_sharpness_prefers_unblurred():
    rng = np.random.default_rng(0)
    img = (rng.random((120, 160)) * 255).astype(np.uint8)
    assert storyboard.sharpness(img) > storyboard.sharpness(cv2.GaussianBlur(img, (9, 9), 3))


def test_thumbnail_max_side():
    assert storyboard.thumbnail(np.zeros((540, 960, 3), np.uint8), 320).shape == (180, 320, 3)
    assert storyboard.thumbnail(np.zeros((100, 80, 3), np.uint8), 320).shape == (100, 80, 3)


@pytest.fixture(scope="module")
def picked(intake_done):
    pdir, _, result = intake_done
    return result["shots"], pdir


def test_one_full_res_frame_per_accepted_shot(picked):
    doc, pdir = picked
    accepted = [s for s in doc["shots"] if s["status"] == "accepted"]
    assert len(accepted) == 4
    for s in doc["shots"]:
        if s["status"] != "accepted":
            assert "storyboard" not in s
            continue
        (sb,) = s["storyboard"]
        assert sb["kind"] == "shot_start"
        assert s["start_f"] <= sb["f"] < s["start_f"] + 12
        img = cv2.imread(str(pdir / sb["file"]))
        assert img.shape == (540, 960, 3)
        thumb = cv2.imread(str(pdir / sb["thumb"]))
        assert max(thumb.shape[:2]) <= 320
    # no other full-res frames anywhere in the project
    assert len(list(pdir.rglob("*.png"))) == len(accepted)


def test_chosen_frame_is_sharpest_and_matches_proxy(picked):
    doc, pdir = picked
    proj = load_project(pdir)
    proxy = pdir / proj["proxy"]["file"]
    for s in (x for x in doc["shots"] if x.get("storyboard")):
        frames = list(media.iter_frames(proxy, gray=True, start=s["start_f"], stop=s["start_f"] + 12))
        scores = [storyboard.sharpness(g) for g in frames]
        assert s["storyboard"][0]["f"] == s["start_f"] + storyboard.pick_sharpest(scores)
        # the full-res PNG is the same moment as proxy frame f (and clearly not the previous shot)
        full = cv2.imread(str(pdir / s["storyboard"][0]["file"]))
        small = cv2.resize(full, (proj["proxy"]["width"], proj["proxy"]["height"]), interpolation=cv2.INTER_AREA)
        f = s["storyboard"][0]["f"]
        proxy_f = next(media.iter_frames(proxy, start=f, stop=f + 1))
        assert np.abs(small.astype(int) - proxy_f.astype(int)).mean() < 6


def test_rerun_is_stable(picked):
    doc, pdir = picked
    again = storyboard.pick_storyboards(pdir)
    assert [s.get("storyboard") for s in again["shots"]] == [s.get("storyboard") for s in doc["shots"]]
    assert [s.get("holds") for s in again["shots"]] == [s.get("holds") for s in doc["shots"]]  # fields kept
