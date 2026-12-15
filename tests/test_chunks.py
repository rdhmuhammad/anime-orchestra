import json

import numpy as np
import pytest

from layered_engine.intake import chunks

BUDGET = {"max_frames": 720, "max_shots": 8, "split_overlap_frames": 12}


def S(i, start, end, status="accepted", **kw):
    return {"id": f"shot_{i:03d}", "start_f": start, "end_f": end, "status": status, **kw}


def seq(lengths, statuses=None):
    out, pos = [], 0
    for i, n in enumerate(lengths, 1):
        st = statuses[i - 1] if statuses else "accepted"
        out.append(S(i, pos, pos + n - 1, st))
        pos += n
    return out


def flat(n):
    return np.ones(n)


def test_exact_budget_fits_one_chunk():
    sh = seq([360, 360, 1])
    q = chunks.plan_chunks(sh, flat(721), BUDGET)
    assert [c["shots"] for c in q["chunks"]] == [["shot_001", "shot_002"], ["shot_003"]]
    assert [c["frames"] for c in q["chunks"]] == [720, 1]


def test_shot_cap_of_eight():
    q = chunks.plan_chunks(seq([10] * 17), flat(170), BUDGET)
    assert [len(c["shots"]) for c in q["chunks"]] == [8, 8, 1]
    assert all(c["status"] == "queued" for c in q["chunks"])


def test_rejected_not_queued_but_override_is():
    sh = seq([50, 50, 50], ["accepted", "rejected", "rejected"])
    sh[2]["override"] = True
    q = chunks.plan_chunks(sh, flat(150), BUDGET)
    assert q["chunks"][0]["shots"] == ["shot_001", "shot_003"]


def test_long_shot_split_at_motion_minimum_with_overlap():
    n = 1500
    motion = np.full(n, 10.0)
    motion[600:630] = 0.5            # a calm moment inside the allowed window
    sh = [S(1, 0, n - 1)]
    q = chunks.plan_chunks(sh, motion, BUDGET)
    parts = q["parts"]
    assert len(parts) >= 3 and all(p["split_of"] == "shot_001" for p in parts)
    assert all(p["end_f"] - p["start_f"] + 1 <= 720 for p in parts)
    for a, b in zip(parts, parts[1:]):
        assert a["end_f"] - b["start_f"] + 1 == 12      # 12 shared frames
        assert a["overlap_frames"] == 12
    assert parts[0]["start_f"] == 0 and parts[-1]["end_f"] == n - 1
    centre = parts[0]["end_f"] - 5                    # split centre of the first join
    assert 600 <= centre <= 630
    assert [p["id"] for p in parts][:2] == ["shot_001a", "shot_001b"]
    # each part is queued like a shot
    queued = [sid for c in q["chunks"] for sid in c["shots"]]
    assert queued == [p["id"] for p in parts]


def test_short_shots_never_cut():
    q = chunks.plan_chunks(seq([700, 30, 700]), flat(1430), BUDGET)
    assert q["parts"] == []
    assert [c["shots"] for c in q["chunks"]] == [["shot_001"], ["shot_002"], ["shot_003"]]


def test_motion_curve_shape():
    th = np.zeros((5, 4, 4, 3), np.uint8)
    th[3] = 100
    m = chunks.motion_curve(th)
    assert m.shape == (5,) and m[0] == 0 and m[3] == 100 and m[4] == 100


@pytest.fixture(scope="module")
def queued(intake_done):
    pdir, _, result = intake_done
    return result["queue"], pdir


def test_synthetic_queue(queued):
    q, pdir = queued
    assert json.loads((pdir / "intake" / "queue.json").read_text()) == q
    assert q["chunks"] == [{"id": "chunk_01", "shots": ["shot_001", "shot_002", "shot_005", "shot_006"],
                            "frames": 240, "status": "queued"}]
