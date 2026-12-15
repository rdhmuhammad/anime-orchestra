"""`lve intake run` — Layer 0 end to end (task TASK-010).

Spec: wiki concepts/layer-0-video-intake, patterns/contracts/intake-json.
normalize → shots → camera check → big movers → holds → storyboard → chunks, then validate shots.json and queue.json and print
a short summary (what the LLM orchestrator reads instead of frames; see decisions/llm-as-orchestrator-only).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from layered_engine import contracts
from layered_engine.intake import camera_check, chunks, holds, movers, shots, storyboard
from layered_engine.intake.normalize import make_proxy
from layered_engine.project import append_event, load_project, resolve_project

SUMMARY_MAX_LINES = 40


def run_intake(project_dir: Path, force: bool = False) -> dict:
    project_dir = Path(project_dir)
    t0 = time.perf_counter()
    timings = {}

    def step(name, fn):
        t = time.perf_counter()
        result = fn()
        timings[name] = round(time.perf_counter() - t, 2)
        return result

    step("normalize", lambda: make_proxy(project_dir, force=force))
    step("shots", lambda: shots.detect_shots(project_dir))
    step("camera", lambda: camera_check.check_shots(project_dir))
    step("movers", lambda: movers.detect(project_dir))
    step("holds", lambda: holds.compute_holds(project_dir))
    step("storyboard", lambda: storyboard.pick_storyboards(project_dir))
    queue = step("chunks", lambda: chunks.build_queue(project_dir))
    doc = shots.read_shots(project_dir)
    contracts.check(contracts.validate_shots(doc) + contracts.validate_queue(queue, doc))
    timings["total"] = round(time.perf_counter() - t0, 2)
    proj = load_project(project_dir)
    accepted = sum(1 for s in doc["shots"] if contracts.selected(s))
    append_event(project_dir, "intake_run", inputs_hash=f"sha256:{proj['source']['sha256']}",
                 files=[shots.SHOTS_NAME, chunks.QUEUE_NAME], shots=len(doc["shots"]), accepted=accepted,
                 rejected=len(doc["shots"]) - accepted, chunks=len(queue["chunks"]), seconds=timings)
    return {"shots": doc, "queue": queue, "timings": timings}


def summary(result: dict, max_lines: int = SUMMARY_MAX_LINES) -> str:
    doc, queue = result["shots"], result["queue"]
    sel = [s for s in doc["shots"] if contracts.selected(s)]
    rej = [s for s in doc["shots"] if not contracts.selected(s)]
    head = [f"Intake: {len(doc['shots'])} shots ({len(sel)} accepted, {len(rej)} rejected), "
            f"{doc['frames']} frames @ {doc['fps']} fps, {len(doc['flashes'])} flash(es) ignored, "
            f"{result['timings']['total']:.1f} s"]
    rows = []
    for s in doc["shots"]:
        cam = s["camera"]
        if contracts.selected(s):
            detail = f"{cam['move']:5s} pan {cam['pan_pct'][0]:4.1f}%  {s['holds']:6s} storyboard f{s['storyboard'][0]['f']}"
        else:
            detail = f"REJECTED: {s['reason']}"
        rows.append(f"  {s['id']}  {s['start_f']:>5}-{s['end_f']:<5} {detail}")
    tail = [f"Chunks ({len(queue['chunks'])}):"]
    tail += [f"  {c['id']} {c['frames']:>4} f: {', '.join(c['shots'])}" for c in queue["chunks"]]
    if queue["parts"]:
        tail.append(f"Split shots: {', '.join(sorted({p['split_of'] for p in queue['parts']}))}")
    budget = max_lines - len(head) - min(len(tail), max_lines // 2)
    if len(rows) > budget:
        # keep every rejection visible (they need a decision); elide accepted rows
        keep = [r for r in rows if "REJECTED" in r][: max(budget - 1, 0)]
        rows = keep + [f"  … {len(rows) - len(keep)} accepted shot(s) not listed (see intake/shots.json)"]
    if len(tail) > max_lines // 2:
        tail = tail[: max_lines // 2 - 1] + [f"  … {len(queue['chunks'])} chunks in intake/queue.json"]
    return "\n".join(head + rows + tail)


def add_cli(steps) -> None:
    p = steps.add_parser("run", help="Run all of Layer 0 and validate shots.json / queue.json")
    p.add_argument("project")
    p.add_argument("--force", action="store_true", help="rebuild the proxy too")
    p.add_argument("--json", action="store_true", help="print the timings as JSON after the summary")

    def run(args):
        result = run_intake(resolve_project(args.project), force=args.force)
        print(summary(result))
        if args.json:
            print(json.dumps(result["timings"]))

    p.set_defaults(func=run)
