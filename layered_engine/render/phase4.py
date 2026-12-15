"""Phase 4 done test (task TASK-032): a 30 s multi-shot chunk end to end without running out of memory, and a second chunk that
reuses the first chunk's approved character assets.

Spec: wiki concepts/mvp-build-order, patterns/rendering/phase4-done-test.

`run_done_test` takes a project whose Gate 0 is approved and drives every accepted shot of the chosen chunks through the
layers and gates, then encodes the chunks and joins the master:

  per shot   Gate 1 -> cutout -> clean plate -> manifest (or the library's character) -> camera test -> Gate 2
             -> composite preview -> 12 fps proxy -> Gate 3
  chunk 1    its first shot's approved character is published to the library (`library.publish`)
  chunk 2..  each shot's manifest takes that library character (`library.reuse`)
  encode     `compose.LayeredFrames` through `encode.encode_chunk`, memory sampled while it runs; then `encode.join_master`

The gates are approved by the script, with a note that says so: a person does not review each shot in this test, so
it proves the machinery and the memory use, not the look. The test records which checks passed and the numbers behind
them in `output/done_test_vNNN.json`; it never overwrites an earlier report.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from layered_engine import library, memwatch
from layered_engine.errors import UserError
from layered_engine.gates import common, gate0, gate1, gate2, gate3
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate, cutout, pan_plate
from layered_engine.project import append_event, load_project, now_iso, resolve_project
from layered_engine.render import camera, compose, encode

AUTO_NOTE = "automatic approval by the Phase 4 done test, not a person's review"
MEMORY_SHARE = 0.75            # the budget: peak RSS of the process and its children may use this share of the installed RAM
MIN_SECONDS = 30.0             # the first chunk has to be at least this long
SHOT_MIN = 2                   # ... and hold at least this many shots


def chunk_shot_ids(project_dir: Path, chunk: dict) -> list[str]:
    """Shot ids of a chunk, in order (parts of a split shot count once)."""
    pieces = encode._pieces(project_dir)
    out: list[str] = []
    for pid in chunk["shots"]:
        sid = pieces[pid]["split_of"] or pid
        if sid not in out:
            out.append(sid)
    return out


# -- one shot ----------------------------------------------------------------------------------------------------------

def prepare_shot(project_dir: Path, shot_id: str, model: str = "birefnet", runner: Callable | None = None,
                 reuse: str | None = None, note: str = AUTO_NOTE, pan_segment="auto", boxes_for: Callable | None = None) -> dict:
    """Everything between the storyboard frame and an approved Gate 3, skipping what already exists. Returns what it did."""
    project_dir = Path(project_dir)
    t0 = time.perf_counter()
    did: list[str] = []
    layers = project_dir / "shots" / shot_id / "layers"

    if gate1.status(project_dir, shot_id) != "approved":
        gate1.approve(project_dir, shot_id, note=note)
        did.append("gate_1")
    if clean_plate.latest_version(layers, "v") is None:
        cutout.cut_shot(project_dir, shot_id, model, boxes=boxes_for(project_dir, shot_id) if boxes_for else None)
        did.append("cutout")
    if clean_plate.latest_version(layers, "plate_v") is None:
        clean_plate.make_plate(project_dir, shot_id, runner=runner)
        did.append("plate")
    if clean_plate.latest_version(layers, "manifest_v") is None:
        if reuse:
            library.reuse(project_dir, shot_id, reuse, note=note)
            did.append(f"library:{reuse}")
        else:
            gate2.make_manifest(project_dir, shot_id, note=note)
            did.append("manifest")
    shot = next(s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id)
    if (shot.get("camera") or {}).get("move", "hold") != "hold" and clean_plate.latest_version(layers, "pan_plate_v") is None:
        pan_plate.make_pan_plate(project_dir, shot_id, segment=pan_segment, runner=runner)      # a moving camera needs the stitched plate
        did.append("pan_plate")
    if clean_plate.latest_version(layers, "camera_test_v") is None:
        camera.run_camera_test(project_dir, shot_id)
        did.append("camera_test")
    if gate2.status(project_dir, shot_id) != "approved":
        gate2.approve(project_dir, shot_id, note)
        did.append("gate_2")
    if gate3.latest_proxy(project_dir, shot_id) is None or gate3.status(project_dir, shot_id) == "changed":
        compose.make_preview(project_dir, shot_id, note=note)
        gate3.make_proxy(project_dir, shot_id, kind="composite", note=note)
        did.append("preview")
    if gate3.status(project_dir, shot_id) != "approved":
        gate3.approve(project_dir, shot_id, note)
        did.append("gate_3")
    return {"shot": shot_id, "did": did, "seconds": round(time.perf_counter() - t0, 2)}


# -- the whole test ----------------------------------------------------------------------------------------------------

def _check(cid: str, label: str, passed: bool, detail: str) -> dict:
    return {"id": cid, "label": label, "passed": bool(passed), "detail": detail}


def manifest_library_refs(project_dir: Path, shot_id: str) -> list[dict]:
    folder = clean_plate.latest_version(Path(project_dir) / "shots" / shot_id / "layers", "manifest_v")
    if folder is None:
        return []
    layers = json.loads((folder / "layers_manifest.json").read_text(encoding="utf-8"))
    return [m["library"] for m in layers if m.get("library")]


def run_done_test(project_dir: Path, character: str = "hero", chunks: list[str] | None = None, model: str = "birefnet",
                  runner: Callable | None = None, min_seconds: float = MIN_SECONDS, min_shots: int = SHOT_MIN,
                  memory_budget_mb: float | None = None, fmt: str = "mp4", join: bool = True,
                  say: Callable[[str], None] = lambda s: None, pan_segment="auto", boxes_for: Callable | None = None) -> dict:
    project_dir = Path(project_dir)
    if not gate0.is_approved(project_dir):
        raise UserError("Gate 0 is not approved (or the plan changed since): approve the intake first")
    queue = encode.read_queue(project_dir)
    plan = [c for c in queue["chunks"] if not chunks or c["id"] in chunks]
    if chunks and len(plan) != len(set(chunks)):
        raise UserError(f"no such chunk in the plan: {', '.join(sorted(set(chunks) - {c['id'] for c in plan}))}")
    if not plan:
        raise UserError("the plan has no chunks")
    proj = load_project(project_dir)
    fps = float(proj["fps"])
    budget = float(memory_budget_mb) if memory_budget_mb else round(memwatch.total_mb() * MEMORY_SHARE)
    t0 = time.perf_counter()
    prep: list[dict] = []
    encodes: list[dict] = []
    published: dict | None = None
    reused: list[dict] = []
    checks: list[dict] = []

    with memwatch.PeakMemory() as whole:
        for n, chunk in enumerate(plan):
            shots = chunk_shot_ids(project_dir, chunk)
            for sid in shots:
                say(f"{chunk['id']}: preparing {sid}")
                with memwatch.PeakMemory() as mem:
                    done = prepare_shot(project_dir, sid, model, runner, reuse=character if published and n > 0 else None, pan_segment=pan_segment, boxes_for=boxes_for)
                done["peak_rss_mb"] = round(mem.peak_mb, 1)
                done["chunk"] = chunk["id"]
                prep.append(done)
                if published is None and n == 0:
                    published = library.publish(project_dir, sid, character, note=f"approved in {chunk['id']} by the Phase 4 done test")
                    say(f"library: {character} {published['version']} from {sid} ({'new' if published['published'] else 'already there'})")
                if published and n > 0:
                    reused += [{"chunk": chunk["id"], "shot": sid, **ref} for ref in manifest_library_refs(project_dir, sid)]
            say(f"{chunk['id']}: encoding")
            source = compose.LayeredFrames(project_dir)
            rep = encode.encode_chunk(project_dir, chunk["id"], source=source, fmt=fmt)
            rep["chunk_shots"] = shots
            encodes.append(rep)
        master = encode.join_master(project_dir, fmt) if join and len(plan) == len(queue["chunks"]) else None

    first = encodes[0]
    first_seconds = first["frames"] / fps
    checks.append(_check("chunk", f"A chunk of at least {min_seconds:g} s with at least {min_shots} shots",
                         first_seconds >= min_seconds - 1e-9 and len(first["chunk_shots"]) >= min_shots,
                         f"{plan[0]['id']}: {first['frames']} frames = {first_seconds:.1f} s, shots {', '.join(first['chunk_shots'])}"))
    peak = max([whole.peak_mb] + [e["memory"]["peak_rss_mb"] for e in encodes] + [p["peak_rss_mb"] for p in prep])
    checks.append(_check("memory", "No out-of-memory", peak <= budget,
                         f"peak {peak:.0f} MB of {memwatch.total_mb():.0f} MB installed (budget {budget:.0f} MB = {budget / memwatch.total_mb():.0%})"))
    checks.append(_check("no_images", "Frames piped, not stored", all(e["frame_files_written"] == 0 for e in encodes)
                         and not [p for p in (project_dir / "output").rglob("*") if p.suffix.lower() in encode.FRAME_FILES],
                         f"{sum(e['frames'] for e in encodes)} frames encoded, no image file under output/"))
    checks.append(_check("layered", "Frames come from the layers", all(e["layered"] for e in encodes),
                         ", ".join(f"{e['chunk']}: {len(e['shots_rendered'] or {})} piece(s) rendered" for e in encodes)))
    total = read_shots(project_dir)["frames"]
    checks.append(_check("frames", "Every video holds exactly its frames",
                         all(e["frames"] == e["frames_in_file"] for e in encodes) and (master is None or master["frames"] == total),
                         ", ".join(f"{e['chunk']} {e['frames_in_file']}" for e in encodes) + (f"; master {master['frames']} of {total}" if master else "; no master (not every chunk was encoded)")))
    if len(plan) < 2:
        checks.append(_check("reuse", "Chunk 2 reuses chunk 1's approved character", False, "the test covers one chunk only: a second chunk is needed"))
    else:
        entry = library.read(project_dir, character, published["version"])          # refuses a changed library image
        later = [s for e in encodes[1:] for s in e["chunk_shots"]]
        got = {r["shot"] for r in reused}
        same = all(r["sha256"] == entry["sha256"] and r["version"] == entry["version"] for r in reused)
        origin_in_chunk1 = entry["source"]["shot"] in first["chunk_shots"]
        checks.append(_check("reuse", "Chunk 2 reuses chunk 1's approved character",
                             bool(reused) and got == set(later) and same and origin_in_chunk1,
                             f"{character} {entry['version']} (sha256 {entry['sha256'][:12]}) from {entry['source']['shot']} in {plan[0]['id']}; "
                             f"used by {len(got)} of {len(later)} later shot(s)" + ("" if same else "; a shot used another image")))

    report = {"time": now_iso(), "project": project_dir.name, "fps": fps, "character": character, "chunks": [c["id"] for c in plan],
              "passed": all(c["passed"] for c in checks), "checks": checks,
              "memory": {**whole.report(), "budget_mb": budget, "peak_mb": round(peak, 1)},
              "library": {"name": character, "version": published["version"], "sha256": published["sha256"], "source": published["source"]} if published else None,
              "reused": reused, "prepare": prep,
              "encode": [{k: e[k] for k in ("chunk", "file", "frames", "seconds", "chunk_shots", "memory", "size")} for e in encodes],
              "master": {k: master[k] for k in ("file", "frames", "seconds")} if master else None,
              "gate_note": AUTO_NOTE, "seconds": round(time.perf_counter() - t0, 1)}
    out = project_dir / "output"
    out.mkdir(exist_ok=True)
    path = common.write_new_json(out, "done_test", report)
    report["file"] = path.relative_to(project_dir).as_posix()
    append_event(project_dir, "phase4_done_test", passed=report["passed"], file=report["file"], peak_mb=report["memory"]["peak_mb"],
                 seconds=report["seconds"], character=character)
    return report


# -- command line ------------------------------------------------------------------------------------------------------

def add_cli(sub) -> None:
    p = sub.add_parser("done-test", help="Phase 4 done test: render chunks end to end from the layers, measure memory, reuse a character")
    p.add_argument("project")
    p.add_argument("--chunks", nargs="+", default=None, help="chunk ids (default: all)")
    p.add_argument("--character", default="hero", help="library name the first chunk's character is published under")
    p.add_argument("--model", default="birefnet", help="cutout model (birefnet, isnet-anime, ...)")
    p.add_argument("--min-seconds", type=float, default=MIN_SECONDS)
    p.add_argument("--memory-budget-mb", type=float, default=None, help=f"default {MEMORY_SHARE * 100:.0f}%% of the installed RAM")
    p.add_argument("--format", choices=("mp4", "webm"), default="mp4")
    p.add_argument("--synthetic-figure", action="store_true",
                   help="the clip is the synthetic one (`lve synth`): box the stick figure for the cutout, as a person would at Gate 2")

    def run(args):
        from layered_engine.testing import synth

        rep = run_done_test(resolve_project(args.project), args.character, args.chunks, args.model, min_seconds=args.min_seconds,
                            memory_budget_mb=args.memory_budget_mb, fmt=args.format, say=print,
                            boxes_for=synth.shot_boxes if args.synthetic_figure else None,
                            pan_segment=None if args.synthetic_figure else "auto")
        for c in rep["checks"]:
            print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['label']}: {c['detail']}")
        print(f"{'PASSED' if rep['passed'] else 'FAILED'} in {rep['seconds']} s -> {rep['file']}")
        return 0 if rep["passed"] else 1

    p.set_defaults(func=run)

    c = sub.add_parser("compose-preview", help="4: low-res 12 fps composite of a shot's layers, the preview Gate 3 reviews")
    c.add_argument("project")
    c.add_argument("shot")

    def run_preview(args):
        r = compose.make_preview(resolve_project(args.project), args.shot)
        print(f"{r['shot']}: {r['frames']} frames at {r['fps']:g} fps, {r['size'][0]}x{r['size'][1]} -> {r['file']}")

    c.set_defaults(func=run_preview)
