"""0e — chunk planner → intake/queue.json (task TASK-009).

Spec: wiki patterns/intake/chunk-planner, decisions/chunk-by-shots.
Chunks are runs of consecutive whole shots within a frame and shot budget. A shot longer than the frame budget is
split at its lowest-motion point into parts that share an overlap (cross-faded at the join). Rejected shots are
not queued. Every chunk stays "queued" until Gate 0 approves the plan.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from layered_engine.contracts import selected as is_selected
from layered_engine.intake.shots import load_thumbs, read_shots
from layered_engine.project import append_event, load_project, resolve_project

QUEUE_NAME = "intake/queue.json"


def motion_curve(thumbs: np.ndarray) -> np.ndarray:
    """Per-frame motion: mean abs difference to the previous thumbnail (frame 0 → 0)."""
    t = thumbs.astype(np.int16)
    d = np.abs(np.diff(t, axis=0)).mean(axis=(1, 2, 3))
    return np.concatenate([[0.0], d])


def split_long_shot(shot: dict, motion: np.ndarray, max_frames: int, overlap: int) -> list[dict]:
    """Split a shot longer than `max_frames` at low-motion points; consecutive parts share `overlap` frames."""
    start, end = shot["start_f"], shot["end_f"]
    if end - start + 1 <= max_frames:
        return [shot]
    if max_frames <= 2 * overlap:
        raise ValueError("chunk budget must be larger than twice the split overlap")
    half = overlap // 2
    smooth = np.convolve(motion, np.ones(overlap) / overlap, mode="same") if overlap > 1 else motion
    parts, pos = [], start
    while end - pos + 1 > max_frames:
        # part [pos, s + half - 1] must fit the budget; the next part starts at s - half
        lo = pos + max(max_frames // 2, overlap)
        hi = pos + max_frames - half
        # keep the remainder long enough to hold its own overlap
        hi = min(hi, end - overlap)
        s = lo + int(np.argmin(smooth[lo:hi + 1])) if hi >= lo else hi
        parts.append((pos, s + half - 1))
        pos = s - half
    parts.append((pos, end))
    letters = "abcdefghijklmnopqrstuvwxyz"
    return [{"id": f"{shot['id']}{letters[i]}", "split_of": shot["id"], "start_f": a, "end_f": b,
             "overlap_frames": overlap if i < len(parts) - 1 else 0} for i, (a, b) in enumerate(parts)]


def plan_chunks(shots: list[dict], motion: np.ndarray, budget: dict) -> dict:
    max_frames, max_shots = int(budget["max_frames"]), int(budget["max_shots"])
    overlap = int(budget.get("split_overlap_frames", 12))
    items, parts = [], []
    for shot in shots:
        if not is_selected(shot):
            continue
        pieces = split_long_shot(shot, motion, max_frames, overlap)
        if len(pieces) > 1:
            parts.extend(pieces)
        items.extend((p["id"], p["end_f"] - p["start_f"] + 1) for p in pieces)
    chunks, current, frames = [], [], 0
    for sid, n in items:
        if current and (frames + n > max_frames or len(current) >= max_shots):
            chunks.append((current, frames))
            current, frames = [], 0
        current.append(sid)
        frames += n
    if current:
        chunks.append((current, frames))
    return {
        "budget": {"max_frames": max_frames, "max_shots": max_shots, "split_overlap_frames": overlap},
        "chunks": [{"id": f"chunk_{i + 1:02d}", "shots": ids, "frames": n, "status": "queued"}
                   for i, (ids, n) in enumerate(chunks)],
        "parts": parts,
    }


def build_queue(project_dir: Path) -> dict:
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    doc = read_shots(project_dir)
    queue = plan_chunks(doc["shots"], motion_curve(load_thumbs(project_dir)), proj["chunk_budget"])
    (project_dir / QUEUE_NAME).write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "intake_chunks", files=[QUEUE_NAME], chunks=len(queue["chunks"]),
                 split_parts=len(queue["parts"]))
    return queue


def add_cli(steps) -> None:
    p = steps.add_parser("chunks", help="0e: group accepted shots into chunks -> intake/queue.json")
    p.add_argument("project")

    def run(args):
        q = build_queue(resolve_project(args.project))
        for c in q["chunks"]:
            print(f"  {c['id']}: {c['frames']} frames, shots {', '.join(c['shots'])}")
        for part in q["parts"]:
            print(f"  split {part['split_of']} -> {part['id']} frames {part['start_f']}-{part['end_f']}")

    p.set_defaults(func=run)
