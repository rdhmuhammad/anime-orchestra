"""0a′ — hold detection for anime animated on 2s/3s (task TASK-005).

Spec: wiki patterns/intake/hold-detection.
A frame is a hold when it repeats the last *distinct* drawing: fewer than HOLD_MAX_CHANGED of its pixels differ by
more than HOLD_PIXEL_DIFF gray levels (proxy at half size, 3x3 blur to absorb compression noise). Each shot is then
summarized from the run lengths of its drawings.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from layered_engine import media
from layered_engine.intake.shots import SHOTS_NAME, read_shots, write_shots
from layered_engine.project import append_event, load_project, resolve_project

HOLDS_NAME = "intake/holds.json"
ANALYSIS_SCALE = 0.5
HOLD_PIXEL_DIFF = 12        # gray levels
HOLD_MAX_CHANGED = 0.0003   # 0.03% of pixels — synthetic clip: holds 0.000%, moving frames ~0.28%
STILL_SHARE = 0.8           # one drawing covering >= 80% of the shot -> "still"
PATTERN_SHARE = 0.6         # a run length covering >= 60% of drawings -> on_Ns


def changed_fraction(a: np.ndarray, b: np.ndarray) -> float:
    return float((cv2.absdiff(a, b) > HOLD_PIXEL_DIFF).mean())


def detect_holds(frames, shot_starts: set[int] = frozenset()) -> list[int]:
    """hold_of[n] = index of the distinct frame that frame n repeats (n itself when it is a new drawing).

    A frame in `shot_starts` always starts a new drawing: a hold never spans a cut.
    """
    hold_of: list[int] = []
    last_img = None
    for n, img in enumerate(frames):
        if last_img is not None and n not in shot_starts and changed_fraction(img, last_img) < HOLD_MAX_CHANGED:
            hold_of.append(hold_of[-1])
        else:
            hold_of.append(n)
            last_img = img
    return hold_of


def summarize(hold_of: list[int], start: int, end: int) -> str:
    """on_1s / on_2s / on_3s / still / mixed for the frames start..end (inclusive)."""
    seg = hold_of[start:end + 1]
    if not seg:
        return "mixed"
    runs = list(Counter(seg).values())  # frames per drawing, in order of appearance
    if max(runs) >= STILL_SHARE * len(seg):
        return "still"
    body = runs[1:-1] if len(runs) > 2 else runs  # first/last drawing may be cut by the shot boundary
    length, count = Counter(body).most_common(1)[0]
    if count >= PATTERN_SHARE * len(body) and length in (1, 2, 3):
        return f"on_{length}s"
    return "mixed"


def compute_holds(project_dir: Path, only: set[str] | None = None) -> dict:
    """Hold detection for the whole clip, or (`only`) re-done for just those shots inside the existing holds.json.

    A hold never spans a cut, so the shots outside `only` keep their values.
    """
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    size = (round(proj["proxy"]["width"] * ANALYSIS_SCALE), round(proj["proxy"]["height"] * ANALYSIS_SCALE))
    proxy = project_dir / proj["proxy"]["file"]

    def prepared(start: int = 0, stop: int | None = None):
        return (cv2.GaussianBlur(cv2.resize(g, size, interpolation=cv2.INTER_AREA), (3, 3), 0)
                for g in media.iter_frames(proxy, gray=True, start=start, stop=stop))

    doc = read_shots(project_dir)
    if only is not None and not (project_dir / HOLDS_NAME).is_file():
        only = None                      # nothing to patch yet: do the whole clip
    if only is None:
        hold_of = detect_holds(prepared(), {s["start_f"] for s in doc["shots"]})
    else:
        hold_of = json.loads((project_dir / HOLDS_NAME).read_text(encoding="utf-8"))["hold_of"]
        for shot in doc["shots"]:
            if shot["id"] in only:
                local = detect_holds(prepared(shot["start_f"], shot["end_f"] + 1), {0})
                hold_of[shot["start_f"]:shot["end_f"] + 1] = [shot["start_f"] + n for n in local]
    for shot in doc["shots"]:
        if only is None or shot["id"] in only:
            shot["holds"] = summarize(hold_of, shot["start_f"], shot["end_f"])
    out = {"method": "changed-pixel fraction vs last distinct frame", "analysis_scale": ANALYSIS_SCALE,
           "pixel_diff": HOLD_PIXEL_DIFF, "max_changed": HOLD_MAX_CHANGED, "hold_of": hold_of}
    (project_dir / HOLDS_NAME).write_text(json.dumps(out) + "\n", encoding="utf-8")
    write_shots(project_dir, doc)
    held = sum(1 for n, h in enumerate(hold_of) if h != n)
    append_event(project_dir, "intake_holds", files=[HOLDS_NAME, SHOTS_NAME], held_frames=held,
                 **({"only": sorted(only)} if only is not None else {}))
    return out


def add_cli(steps) -> None:
    p = steps.add_parser("holds", help="0a′: mark held (repeated) drawings and label shots on_1s/2s/3s")
    p.add_argument("project")

    def run(args):
        pdir = resolve_project(args.project)
        out = compute_holds(pdir)
        held = sum(1 for n, h in enumerate(out["hold_of"]) if h != n)
        print(f"{held} held frame(s) of {len(out['hold_of'])}")
        for s in read_shots(pdir)["shots"]:
            print(f"  {s['id']}: {s['holds']}")

    p.set_defaults(func=run)
