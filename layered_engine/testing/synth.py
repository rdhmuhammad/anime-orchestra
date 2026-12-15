"""Deterministic synthetic reference clips with ground truth, for intake tests (task TASK-003).

The default clip has six shots at 23.976 fps (so resampling to 24 is exercised):

| shot       | content                                         | expected intake result          |
| static     | static camera, small character walking          | accepted, move hold             |
| slow_pan   | 6% horizontal truck                             | accepted, move truck            |
| fast_pan   | 25% horizontal truck                            | rejected (pan)                  |
| moving_bg  | static camera, many blobs drifting              | rejected (background moving)    |
| flash      | static camera, 2 white impact-flash frames      | accepted, flash is not a cut    |
| on_twos    | character animated on 2s                        | accepted, holds on_2s           |
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from layered_engine.media import VideoWriter

WIDTH, HEIGHT = 960, 540
FPS_FRACTION = "24000/1001"
FPS = 24000 / 1001
FRAMES_PER_SHOT = 60

SHOTS = [
    {"name": "static", "expect": "accepted", "move": "hold"},
    {"name": "slow_pan", "expect": "accepted", "move": "truck", "pan_pct": 6.0},
    {"name": "fast_pan", "expect": "rejected", "reason_contains": "pan", "pan_pct": 25.0},
    {"name": "moving_bg", "expect": "rejected", "reason_contains": "background"},
    {"name": "flash", "expect": "accepted", "move": "hold", "flash_frames": [30, 31]},
    {"name": "on_twos", "expect": "accepted", "move": "hold", "holds": "on_2s"},
]


def _background(rng: np.random.Generator, width: int, height: int, hue: int) -> np.ndarray:
    """Textured painted-looking background with a distinct palette per shot."""
    hsv = np.zeros((height, width, 3), np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = np.linspace(60, 160, height, dtype=np.uint8)[:, None]
    hsv[..., 2] = np.linspace(230, 120, height, dtype=np.uint8)[:, None]
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    for _ in range(90):
        h = int((hue + rng.integers(-25, 26)) % 180)
        color = cv2.cvtColor(np.uint8([[[h, rng.integers(40, 255), rng.integers(40, 255)]]]), cv2.COLOR_HSV2BGR)[0, 0]
        color = tuple(int(c) for c in color)
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        if rng.random() < 0.5:
            w, hh = int(rng.integers(10, 120)), int(rng.integers(10, 120))
            cv2.rectangle(img, (x, y), (x + w, y + hh), color, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(6, 50)), color, -1, lineType=cv2.LINE_AA)
    for _ in range(25):
        p1 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        p2 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        cv2.line(img, p1, p2, (30, 30, 30), 2, lineType=cv2.LINE_AA)
    return img


def _character(img: np.ndarray, x: int, y: int) -> None:
    """A small flat-coloured 'character' (~1.5% of the frame) with feet at (x, y)."""
    cv2.rectangle(img, (x - 18, y - 90), (x + 18, y - 30), (60, 60, 200), -1)
    cv2.rectangle(img, (x - 14, y - 30), (x - 4, y), (40, 40, 40), -1)
    cv2.rectangle(img, (x + 4, y - 30), (x + 14, y), (40, 40, 40), -1)
    cv2.circle(img, (x, y - 108), 18, (180, 200, 240), -1, lineType=cv2.LINE_AA)


def _shot_frames(spec: dict, index: int, seed: int, n: int = FRAMES_PER_SHOT):
    rng = np.random.default_rng(seed + index * 101)
    hue = (index * 31 + 10) % 180
    pan_px = int(round(WIDTH * spec.get("pan_pct", 0.0) / 100.0))
    bg = _background(rng, WIDTH + pan_px, HEIGHT, hue)
    blobs = None
    if spec["name"] == "moving_bg":
        n = 60
        blobs = {"pos": rng.uniform([0, 0], [WIDTH, HEIGHT], (n, 2)), "vel": rng.uniform(-16, 16, (n, 2)),
                 "r": rng.integers(25, 55, n), "col": rng.integers(0, 255, (n, 3))}
    for k in range(n):
        if spec["name"] == "flash" and k in spec["flash_frames"]:
            yield np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
            continue
        offset = int(round(pan_px * k / (n - 1))) if pan_px else 0
        frame = bg[:, offset:offset + WIDTH].copy()
        if blobs is not None:
            pos = blobs["pos"] + blobs["vel"] * k
            pos[:, 0] %= WIDTH
            pos[:, 1] %= HEIGHT
            for (px, py), r, c in zip(pos, blobs["r"], blobs["col"]):
                cv2.circle(frame, (int(px), int(py)), int(r), tuple(int(v) for v in c), -1)
                cv2.circle(frame, (int(px), int(py)), int(r) // 2, tuple(int(255 - v) for v in c), -1)
        step = (k // 2) * 2 if spec.get("holds") == "on_2s" else k
        if spec["name"] in ("static", "on_twos", "flash"):
            _character(frame, 300 + 3 * step, 470)
        else:
            _character(frame, 420 - offset, 470)  # stands still in the world
        yield frame


LONG_CYCLE = ("static", "slow_pan", "flash", "on_twos")        # the accepted kinds, repeated by `long_shots`


def long_shots(count: int) -> list[dict]:
    """`count` accepted shots cycling through the accepted kinds (for chunk-sized clips, e.g. the Phase 4 done test)."""
    by_name = {s["name"]: s for s in SHOTS}
    return [dict(by_name[LONG_CYCLE[i % len(LONG_CYCLE)]]) for i in range(count)]


def generate(out: str | Path, seed: int = 7, shots: list[dict] | None = None, frames_per_shot: int = FRAMES_PER_SHOT) -> dict:
    """Write the synthetic clip and `<out>.truth.json`; return the truth dict."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = shots if shots is not None else SHOTS
    with VideoWriter(out, WIDTH, HEIGHT, FPS_FRACTION) as writer:
        for i, spec in enumerate(specs):
            for frame in _shot_frames(spec, i, seed, frames_per_shot):
                writer.write(frame)
    shots_truth = []
    for i, spec in enumerate(specs):
        start = i * frames_per_shot
        entry = {**spec, "start_s": start / FPS, "end_s": (start + frames_per_shot) / FPS}
        if "flash_frames" in spec:
            entry["flash_s"] = [(start + f) / FPS for f in spec["flash_frames"]]
        shots_truth.append(entry)
    truth = {
        "seed": seed,
        "size": [WIDTH, HEIGHT],
        "source_fps": FPS_FRACTION,
        "frames_per_shot": frames_per_shot,
        "duration_s": len(specs) * frames_per_shot / FPS,
        "cuts_s": [s["start_s"] for s in shots_truth[1:]],
        "shots": shots_truth,
    }
    truth_path = out.with_suffix(".truth.json")
    truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


def expected_cut_frames(truth: dict, fps: int = 24) -> list[int]:
    return [round(t * fps) for t in truth["cuts_s"]]


FIGURE_BGR = (60, 60, 200)      # the torso colour `_character` draws


def figure_box(bgr: np.ndarray, pad: tuple[int, int] = (30, 60)) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) around the synthetic 'character' in a frame, found by its torso colour (None when it is not there).

    Real cutout models take the whole painted-noise scene for this stick figure; a box around it is what a person would draw
    at Gate 2 (`recut --box`), so the Phase 4 run on the synthetic clip uses one."""
    mask = (np.abs(bgr.astype(np.int16) - np.array(FIGURE_BGR, np.int16)).sum(axis=2) < 12).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    x, y, w, h, _area = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    px, py = pad
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(bgr.shape[1], x + w + px), min(bgr.shape[0], y + h + py + 70)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def shot_boxes(project_dir: Path, shot_id: str) -> list[tuple[int, int, int, int]] | None:
    """`boxes_for` hook of the Phase 4 run: the box around the figure in the shot's storyboard frame."""
    from layered_engine.intake.shots import read_shots

    shot = next(s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id)
    bgr = cv2.imread(str(Path(project_dir) / shot["storyboard"][0]["file"]), cv2.IMREAD_COLOR)
    box = figure_box(bgr)
    return [box] if box else None


def register(sub) -> None:
    p = sub.add_parser("synth", help="Write a synthetic test clip with ground truth")
    p.add_argument("out", help="output .mp4 path")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--long", type=int, default=None, metavar="SHOTS",
                   help="instead of the six-shot clip: this many accepted shots (static, slow pan, flash, on twos, ...)")
    p.add_argument("--frames-per-shot", type=int, default=FRAMES_PER_SHOT)

    def run(a):
        truth = generate(a.out, a.seed, long_shots(a.long) if a.long else None, a.frames_per_shot)
        print(f"Wrote {a.out} and {Path(a.out).with_suffix('.truth.json')} ({len(truth['shots'])} shots, {truth['duration_s']:.1f} s)")

    p.set_defaults(func=run)
