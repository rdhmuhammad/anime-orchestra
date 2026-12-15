"""Per-chunk FFmpeg encode and final join (TASK-031)."""

import json
import shutil

import cv2
import numpy as np
import pytest

from conftest import needs_ffmpeg
from layered_engine import media
from layered_engine.errors import UserError
from layered_engine.gates import gate0
from layered_engine.intake.shots import read_shots
from layered_engine.project import read_history
from layered_engine.render import encode


# -- cross-fade maths (no FFmpeg) -------------------------------------------------------------------------------------

def solid(value, n):
    return [np.full((4, 6, 3), value, np.uint8) for _ in range(n)]


def means(frames):
    return [float(f.mean()) for f in frames]


def test_stitch_without_overlap_is_plain_concatenation():
    out = list(encode.stitch([(solid(10, 3), 3, 0), (solid(200, 2), 2, 0)]))
    assert means(out) == [10, 10, 10, 200, 200]


def test_stitch_crossfades_the_overlap_and_keeps_the_true_length():
    a, b = solid(0, 20), solid(240, 20)
    out = list(encode.stitch([(a, 20, 12), (b, 20, 0)]))
    assert len(out) == 20 + 20 - 12
    m = means(out)
    assert m[:8] == [0] * 8 and m[-8:] == [240] * 8          # outside the overlap each shot is itself
    ramp = m[8:20]
    assert len(ramp) == 12 and ramp == sorted(ramp)           # a monotone ramp ...
    assert 0 < ramp[0] < 30 and 210 < ramp[-1] < 240          # ... that neither repeats nor skips an end frame
    assert all(abs((y - x) - 240 / 13) < 1.01 for x, y in zip(ramp, ramp[1:]))   # evenly spaced, 12 steps of 1/13


def test_stitch_three_pieces():
    out = list(encode.stitch([(solid(0, 15), 15, 4), (solid(100, 15), 15, 4), (solid(200, 15), 15, 0)]))
    assert len(out) == 45 - 8


def test_stitch_detects_a_short_piece():
    with pytest.raises(UserError, match="should have 20 frames"):
        list(encode.stitch([(solid(0, 18), 20, 0)]))
    with pytest.raises(UserError, match="ended inside"):
        list(encode.stitch([(solid(0, 20), 20, 12), (solid(0, 5), 20, 0)][:1] + [([], 20, 0)]))
    with pytest.raises(UserError, match="does not exist"):
        list(encode.stitch([(solid(0, 20), 20, 12)]))


def part(i, split_of, start, end, overlap):
    return {"id": f"{split_of}{'ab'[i]}", "split_of": split_of, "start_f": start, "end_f": end, "overlap_out": overlap,
            "n": end - start + 1}


def test_units_group_consecutive_parts_of_one_shot():
    pieces = [{"id": "shot_001", "split_of": None, "start_f": 0, "end_f": 9, "overlap_out": 0, "n": 10},
              part(0, "shot_002", 10, 49, 12), part(1, "shot_002", 38, 70, 0)]
    units = encode.chunk_units(pieces)
    assert [u["ids"] for u in units] == [["shot_001"], ["shot_002a", "shot_002b"]]
    assert units[1]["frames"] == 40 + 33 - 12 and units[1]["overlap_out"] == 0 and units[1]["end_f"] == 70
    # a part whose next part lives in another chunk keeps its overlap for the join
    (unit,) = encode.chunk_units([part(0, "shot_002", 10, 49, 12)])
    assert unit["frames"] == 40 and unit["overlap_out"] == 12


# -- with FFmpeg -----------------------------------------------------------------------------------------------------

@pytest.fixture
def proj(intake_done, tmp_path):
    src, _, _ = intake_done
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    return dst


def frame_files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in encode.FRAME_FILES)


class Flat:
    """Frame source for tests: every part of a split shot has its own flat colour."""

    name = "flat"
    layered = True

    def __init__(self, project, colours):
        self.size = encode.output_size(project)
        self.colours = colours

    def __call__(self, piece):
        value = self.colours.get(piece["id"], 128)
        return (np.full((self.size[1], self.size[0], 3), value, np.uint8) for _ in range(piece["n"]))


@needs_ffmpeg
def test_encode_needs_an_approved_plan(proj):
    with pytest.raises(UserError, match="Gate 0 is not approved"):
        encode.encode_chunk(proj, "chunk_01")
    gate0.approve(proj)
    with pytest.raises(UserError, match="no chunk chunk_09"):
        encode.encode_chunk(proj, "chunk_09")
    with pytest.raises(UserError, match="unknown video format"):
        encode.encode_chunk(proj, "chunk_01", fmt="avi")


@needs_ffmpeg
def test_chunk_encode_pipes_frames_and_leaves_no_images(proj):
    gate0.approve(proj)
    before = frame_files(proj)
    rep = encode.encode_chunk(proj, "chunk_01")
    assert rep["frames"] == 240 == rep["frames_in_file"]
    assert media.probe(proj / rep["file"])["frames"] == 240
    assert rep["size"] == [960, 540] and rep["crossfades"] == []
    assert [u["ids"] for u in rep["units"]] == [["shot_001"], ["shot_002"], ["shot_005"], ["shot_006"]]
    assert rep["layered"] is False and "not a render of the layers" in rep["note"]
    # acceptance: no frame sequence of any kind on disk, before or after
    assert frame_files(proj) == before
    assert rep["frame_files_written"] == 0
    (ev,) = [e for e in read_history(proj) if e["event"] == "encode_chunk"]
    assert ev["chunk"] == "chunk_01" and ev["frames"] == 240 and ev["inputs_hash"] == gate0.plan_hash(proj)


@needs_ffmpeg
def test_encoding_again_writes_a_new_version(proj):
    gate0.approve(proj)
    first = encode.encode_chunk(proj, "chunk_01")
    second = encode.encode_chunk(proj, "chunk_01")
    assert first["file"].endswith("chunk_01_v001.mp4") and second["file"].endswith("chunk_01_v002.mp4")
    assert (proj / first["file"]).is_file() and (proj / first["file"]).stat().st_size > 0
    assert encode.latest_chunk_report(proj, "chunk_01")["version"] == 2


@needs_ffmpeg
def test_webm_chunk(proj):
    gate0.approve(proj)
    rep = encode.encode_chunk(proj, "chunk_01", Flat(proj, {}), fmt="webm")
    info = media.probe(proj / rep["file"])
    assert rep["file"].endswith(".webm") and info["codec"] == "vp9" and info["frames"] == 240


@needs_ffmpeg
def test_source_frames_match_the_proxy_timeline(proj):
    got = list(encode.source_frames(proj, 100, 104, (480, 270)))
    assert len(got) == 5 and got[0].shape == (270, 480, 3)
    cap = cv2.VideoCapture(str(proj / "intake" / "proxy.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ok, proxy = cap.read()
    cap.release()
    ref = cv2.resize(proxy, (480, 270), interpolation=cv2.INTER_AREA)
    assert ok and float(np.abs(got[0].astype(int) - ref.astype(int)).mean()) < 6
    with pytest.raises(UserError, match="ended after"):
        list(encode.source_frames(proj, 355, 380, (480, 270)))


@needs_ffmpeg
def test_join_keeps_every_frame_and_puts_rejected_shots_back_as_source(proj):
    gate0.approve(proj)
    with pytest.raises(UserError, match="not encoded yet"):
        encode.join_master(proj)
    encode.encode_chunk(proj, "chunk_01", Flat(proj, {"shot_001": 40, "shot_002": 80, "shot_005": 160, "shot_006": 220}))
    master = encode.join_master(proj)
    assert master["frames"] == 360 == master["frames_in_file"] == master["clip_frames"]
    assert master["rejected_as_source"] == ["shot_003", "shot_004"] and master["crossfades"] == []
    frames = list(media.iter_frames(proj / master["file"]))
    assert len(frames) == 360
    level = lambda i: float(frames[i].mean())              # noqa: E731
    assert abs(level(30) - 40) < 8 and abs(level(90) - 80) < 8          # accepted shots from the chunk video (two lossy generations)
    assert abs(level(250) - 160) < 8 and abs(level(330) - 220) < 8      # ... in cut order, across the rejected gap
    ref = list(encode.source_frames(proj, 150, 150, (960, 540)))[0]      # shot_003 is plain source footage
    assert float(np.abs(frames[150].astype(int) - ref.astype(int)).mean()) < 4
    assert [e["event"] for e in read_history(proj)].count("encode_master") == 1
    assert encode.join_master(proj)["file"].endswith("master_v002.mp4")  # never overwrites


@needs_ffmpeg
def test_join_refuses_a_stale_chunk(proj):
    gate0.approve(proj)
    encode.encode_chunk(proj, "chunk_01")
    gate0.set_chunk_budget(proj, 720, 2, "smaller chunks")
    with pytest.raises(UserError, match="Gate 0 is not approved"):
        encode.join_master(proj)
    gate0.approve(proj)
    with pytest.raises(UserError, match="not encoded yet|earlier plan"):
        encode.join_master(proj)


def split_plan(proj):
    """A budget that splits the 60-frame shots into two parts each (12 frames shared)."""
    gate0.set_chunk_budget(proj, 50, 1, "split long shots")
    gate0.approve(proj)
    return gate0.read_queue(proj)


@needs_ffmpeg
def test_split_shot_parts_in_different_chunks_crossfade_at_the_join(proj):
    queue = split_plan(proj)
    assert {p["overlap_frames"] for p in queue["parts"] if p["id"].endswith("a")} == {12}
    pa = next(p for p in queue["parts"] if p["id"] == "shot_001a")
    pb = next(p for p in queue["parts"] if p["id"] == "shot_001b")
    assert pa["end_f"] - pb["start_f"] + 1 == 12
    colours = {p["id"]: (0 if p["id"].endswith("a") else 240) for p in queue["parts"]}
    for c in queue["chunks"]:
        encode.encode_chunk(proj, c["id"], Flat(proj, colours))
    master = encode.join_master(proj)
    assert master["frames"] == 360 == master["frames_in_file"]
    fades = [c for c in master["crossfades"] if c["between"][0] == "shot_001a"]
    assert fades == [{"between": ["shot_001a", "shot_001b"], "frames": 12}] and len(master["crossfades"]) == 4
    frames = list(media.iter_frames(proj / master["file"]))
    level = [float(f.mean()) for f in frames]
    lo, hi = pb["start_f"], pb["start_f"] + 12              # the 12 shared frames of shot_001, on the project timeline
    assert level[lo - 1] < 8 and level[hi] > 215            # part a before it, part b after it
    ramp = level[lo:hi]
    assert ramp == sorted(ramp) and 0 < ramp[0] < 40 and 190 < ramp[-1] < 240
    assert len([v for v in ramp if 12 < v < 228]) >= 9      # a real fade, not a cut


@needs_ffmpeg
def test_split_shot_parts_inside_one_chunk_crossfade_in_the_chunk(proj):
    # the planner rarely keeps both parts of a shot together; write such a queue by hand to exercise the path
    queue = gate0.read_queue(proj)
    queue["parts"] = [{"id": "shot_001a", "split_of": "shot_001", "start_f": 0, "end_f": 35, "overlap_frames": 12},
                      {"id": "shot_001b", "split_of": "shot_001", "start_f": 24, "end_f": 59, "overlap_frames": 0}]
    queue["chunks"] = [{"id": "chunk_01", "shots": ["shot_001a", "shot_001b", "shot_002"], "frames": 36 + 36 + 60, "status": "queued"},
                       {"id": "chunk_02", "shots": ["shot_005", "shot_006"], "frames": 120, "status": "queued"}]
    queue["budget"]["max_frames"] = 200
    (proj / "intake" / "queue.json").write_text(json.dumps(queue), encoding="utf-8")
    gate0.approve(proj)
    rep = encode.encode_chunk(proj, "chunk_01", Flat(proj, {"shot_001a": 0, "shot_001b": 240, "shot_002": 120}))
    assert rep["crossfades"] == [{"between": ["shot_001a", "shot_001b"], "frames": 12}]
    assert rep["frames"] == 132 - 12 == rep["frames_in_file"]
    assert [u["ids"] for u in rep["units"]] == [["shot_001a", "shot_001b"], ["shot_002"]]
    assert [u["frames"] for u in rep["units"]] == [60, 60]
    level = [float(f.mean()) for f in media.iter_frames(proj / rep["file"])]
    assert level[23] < 6 and level[36] > 225 and level[70] > 100                # a, then b, then shot_002 (grey 120)
    assert level[24:36] == sorted(level[24:36])

    encode.encode_chunk(proj, "chunk_02")
    master = encode.join_master(proj)
    assert master["frames"] == 360 and master["crossfades"] == []        # the fade was already inside the chunk


@needs_ffmpeg
def test_cli_encode_and_join(proj, capsys):
    from layered_engine.cli import main

    gate0.approve(proj)
    assert main(["encode", str(proj)]) == 0
    assert main(["join", str(proj)]) == 0
    out = capsys.readouterr().out
    assert "chunk_01: 240 frames" in out and "master: 360 frames" in out and "plain source" in out
    assert json.loads((proj / "output" / "master_v001.json").read_text())["clip_frames"] == 360
    assert read_shots(proj)["frames"] == 360
