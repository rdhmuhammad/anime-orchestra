"""Layer 4 — per-chunk FFmpeg encode and the final join (task TASK-031).

Spec: wiki concepts/layer-4-composite-and-encode, patterns/intake/chunk-planner.

Frames travel as raw BGR through a pipe into FFmpeg's stdin; nothing here writes an image file, let alone a
per-layer PNG sequence. Two steps, both versioned and never overwriting an earlier file:

  * `encode_chunk`  one video per chunk of intake/queue.json -> output/<chunk>_vNNN.mp4|webm (+ .json report). The
    pieces of a chunk are concatenated; two consecutive parts of one split shot are cross-faded over their shared
    overlap (12 frames by default) so the chunk plays the shot at its true length.
  * `join_master`   output/master_vNNN.mp4|webm: every shot in cut order. Accepted shots come from their chunk's
    video, rejected shots as plain source frames (decisions/keep-rejected-shots-as-source-cuts). A split shot whose
    parts landed in different chunks is cross-faded here, over the same overlap. The master has exactly as many
    frames as the project timeline.

Where a chunk's frames come from is a plug-in (`FrameSource`: piece -> BGR frames). The default, `SourceFrames`, is
the resampled source video at output size: the pass-through used for rejected shots and the stand-in until the
z-order compositor delivers layered frames (`render.compose.LayeredFrames`, `lve encode --layered`). Without it the frames are
not a render of the layers, and the report says so.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cv2
import numpy as np

from layered_engine import contracts, media, memwatch
from layered_engine.errors import UserError
from layered_engine.intake import chunks as chunk_planner
from layered_engine.intake.shots import read_shots
from layered_engine.project import append_event, load_project, resolve_project

DEFAULT_CROSSFADE = 12
FRAME_FILES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".exr")

FrameSource = Callable[[dict], Iterable[np.ndarray]]


# -- sizes and the default frame source -------------------------------------------------------------------------------

def output_size(project_dir: Path) -> tuple[int, int]:
    """(width, height) of the output: the source size capped at `max_output_height`, both sides even."""
    proj = load_project(project_dir)
    info = proj.get("source_info") or proj.get("proxy")
    if not info:
        raise UserError("the project has no source info yet: run `lve intake normalize` first")
    w, h = int(info["width"]), int(info["height"])
    cap = int(proj.get("max_output_height", h))
    if h > cap:
        w, h = round(w * cap / h), cap
    return max(2, w // 2 * 2), max(2, h // 2 * 2)


def source_frames(project_dir: Path, start_f: int, end_f: int, size: tuple[int, int]) -> Iterator[np.ndarray]:
    """Project-timeline frames start_f..end_f of the source video at `size`, decoded through a pipe.

    The same `fps` filter that built the proxy picks the frames, so frame numbers agree with every other module.
    """
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    n = end_f - start_f + 1
    w, h = size
    cmd = [media._tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-i", str(project_dir / proj["source"]["file"]),
           "-an", "-vf", f"fps={int(proj['fps'])},trim=start_frame={start_f}:end_frame={end_f + 1},scale={w}:{h}:flags=area",
           "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size_bytes = w * h * 3
    got = 0
    try:
        while got < n:
            raw = proc.stdout.read(size_bytes)
            if len(raw) < size_bytes:
                break
            got += 1
            yield np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
    finally:
        proc.stdout.close()
        if got < n:
            proc.kill()
        err = proc.stderr.read().decode(errors="replace")
        proc.stderr.close()
        proc.wait()
    if got < n:
        raise UserError(f"the source video ended after {got} of {n} frames (frames {start_f}-{end_f}): {err[-300:]}")


class SourceFrames:
    """Default frame source: plain resampled source frames at output size."""

    name = "source"
    layered = False

    def __init__(self, project_dir: Path):
        self.project_dir = Path(project_dir)
        self.size = output_size(project_dir)

    def __call__(self, piece: dict) -> Iterator[np.ndarray]:
        return source_frames(self.project_dir, piece["start_f"], piece["end_f"], self.size)


# -- cross-fade -----------------------------------------------------------------------------------------------------

def blend(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """(1 - weight) * a + weight * b."""
    return cv2.addWeighted(a, 1.0 - weight, b, weight, 0.0)


def fade_weights(k: int) -> list[float]:
    """Weights of the incoming shot over k frames: strictly between 0 and 1, so neither end repeats a frame."""
    return [(i + 1) / (k + 1) for i in range(k)]


def stitch(sequence: Iterable[tuple[Iterable[np.ndarray], int, int]]) -> Iterator[np.ndarray]:
    """Concatenate pieces, cross-fading the last `overlap_out` frames of a piece into the first ones of the next.

    `sequence` yields (frames, n, overlap_out). A piece holds all `n` of its frames, the overlap included; the
    result has sum(n) - sum(overlap_out) frames. Memory stays at one overlap's worth of frames.
    """
    pending: list[np.ndarray] = []
    for frames, n, overlap_out in sequence:
        it = iter(frames)
        k_in = len(pending)
        used = 0
        for a, w in zip(pending, fade_weights(k_in)):
            b = next(it, None)
            if b is None:
                raise UserError(f"a piece of {n} frames ended inside its {k_in}-frame cross-fade")
            used += 1
            yield blend(a, b, w)
        pending = []
        hold: deque[np.ndarray] = deque()
        for frame in it:
            used += 1
            hold.append(frame)
            if len(hold) > overlap_out:
                yield hold.popleft()
        if used != n or len(hold) != overlap_out:
            raise UserError(f"a piece should have {n} frames but gave {used}")
        pending = list(hold)
    if pending:
        raise UserError("the last piece still wants to cross-fade into a next piece that does not exist")


# -- the plan: pieces, units, chunks ---------------------------------------------------------------------------------

def _pieces(project_dir: Path) -> dict[str, dict]:
    """Every queued piece by id: a whole shot, or a part of a split shot (with split_of and overlap_frames)."""
    doc = read_shots(project_dir)
    queue = read_queue(project_dir)
    out = {s["id"]: {"id": s["id"], "start_f": s["start_f"], "end_f": s["end_f"], "split_of": None, "overlap_out": 0}
           for s in doc["shots"] if contracts.selected(s)}
    for p in queue["parts"]:
        out.pop(p["split_of"], None)
        out[p["id"]] = {"id": p["id"], "start_f": p["start_f"], "end_f": p["end_f"], "split_of": p["split_of"],
                        "overlap_out": int(p.get("overlap_frames", 0))}
    for p in out.values():
        p["n"] = p["end_f"] - p["start_f"] + 1
    return out


def read_queue(project_dir: Path) -> dict:
    return json.loads((Path(project_dir) / chunk_planner.QUEUE_NAME).read_text(encoding="utf-8"))


def chunk_units(pieces: list[dict]) -> list[dict]:
    """Group a chunk's pieces into units: parts of one split shot that follow each other form one unit.

    A unit is what the join treats as one block: its frame count already has the inside cross-fades taken out, and
    `overlap_out` is the overlap it still shares with the next unit (a part in the next chunk).
    """
    units: list[dict] = []
    for p in pieces:
        prev = units[-1] if units else None
        if prev and p["split_of"] and prev["split_of"] == p["split_of"] and prev["overlap_out"] > 0:
            prev["ids"].append(p["id"])
            prev["frames"] += p["n"] - prev["overlap_out"]
            prev["overlap_out"] = p["overlap_out"]
            prev["end_f"] = p["end_f"]
        else:
            units.append({"ids": [p["id"]], "split_of": p["split_of"], "start_f": p["start_f"], "end_f": p["end_f"],
                          "frames": p["n"], "overlap_out": p["overlap_out"]})
    return units


def _next_version(folder: Path, stem: str) -> int:
    done = [int(p.stem.rsplit("_v", 1)[1]) for p in folder.glob(f"{stem}_v[0-9][0-9][0-9].json")]
    return max(done, default=0) + 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _plan_hash(project_dir: Path) -> str:
    from layered_engine.gates import gate0

    return gate0.plan_hash(project_dir)


def _require_approved(project_dir: Path) -> None:
    from layered_engine.gates import gate0

    if not gate0.is_approved(project_dir):
        raise UserError("Gate 0 is not approved (or the plan changed since): approve the intake first")


def _open_writer(path: Path, size: tuple[int, int], fps: float, fmt: str) -> media.VideoWriter:
    try:
        return media.VideoWriter(path, size[0], size[1], fps, fmt=fmt)
    except OSError as exc:
        raise UserError(f"cannot start FFmpeg: {exc}") from exc


def _write_all(frames: Iterable[np.ndarray], path: Path, size: tuple[int, int], fps: float, fmt: str) -> int:
    """Pipe `frames` into FFmpeg; the video is removed again if anything fails on the way."""
    writer = _open_writer(path, size, fps, fmt)
    count = 0
    try:
        for frame in frames:
            writer.write(frame)
            count += 1
    except BaseException:
        try:
            writer.proc.stdin.close()
        except OSError:
            pass
        writer.proc.kill()
        writer.proc.wait()
        path.unlink(missing_ok=True)
        raise
    writer.close()
    return count


# -- per-chunk encode ------------------------------------------------------------------------------------------------

def encode_chunk(project_dir: Path, chunk_id: str, source: FrameSource | None = None, fmt: str = "mp4",
                 require_approval: bool = True) -> dict:
    """Encode one chunk to output/<chunk>_vNNN.<fmt> and write its report next to it."""
    project_dir = Path(project_dir)
    if fmt not in media.VIDEO_FORMATS:
        raise UserError(f"unknown video format {fmt!r}: choose {' or '.join(media.VIDEO_FORMATS)}")
    if require_approval:
        _require_approved(project_dir)
    queue = read_queue(project_dir)
    chunk = next((c for c in queue["chunks"] if c["id"] == chunk_id), None)
    if chunk is None:
        raise UserError(f"no chunk {chunk_id}; the plan has {', '.join(c['id'] for c in queue['chunks']) or 'none'}")
    pieces_by_id = _pieces(project_dir)
    pieces = [pieces_by_id[i] for i in chunk["shots"]]
    source = source or SourceFrames(project_dir)
    size = getattr(source, "size", None) or output_size(project_dir)
    fps = float(load_project(project_dir)["fps"])
    out_root = project_dir / "output"
    out_root.mkdir(exist_ok=True)
    n = _next_version(out_root, chunk_id)
    path = out_root / f"{chunk_id}_v{n:03d}.{fmt}"

    sequence = ((source(p), p["n"], p["overlap_out"] if i + 1 < len(pieces) and pieces[i + 1]["split_of"] == p["split_of"] else 0)
                for i, p in enumerate(pieces))
    t0 = time.perf_counter()
    with memwatch.PeakMemory() as mem:
        frames = _write_all(stitch(sequence), path, size, fps, fmt)
    seconds = round(time.perf_counter() - t0, 2)
    units = chunk_units(pieces)
    expected = sum(u["frames"] for u in units)      # a unit's count has its inside cross-fades taken out already
    if frames != expected:
        path.unlink(missing_ok=True)
        raise UserError(f"{chunk_id} encoded {frames} frames, expected {expected}")
    probed = media.probe(path)["frames"]
    report = {"chunk": chunk_id, "version": n, "file": path.relative_to(project_dir).as_posix(), "format": fmt,
              "size": list(size), "fps": fps, "frames": frames, "frames_in_file": probed,
              "pieces": [p["id"] for p in pieces], "units": units,
              "crossfades": [{"between": [a["id"], b["id"]], "frames": a["overlap_out"]}
                             for a, b in zip(pieces, pieces[1:]) if a["split_of"] and a["split_of"] == b["split_of"] and a["overlap_out"]],
              "frame_source": getattr(source, "name", "custom"), "layered": bool(getattr(source, "layered", True)),
              "frame_files_written": 0, "plan_hash": _plan_hash(project_dir), "seconds": seconds, "memory": mem.report(),
              "shots_rendered": getattr(source, "used", None),
              "sha256": _sha256(path),
              "note": None if getattr(source, "layered", True) else
              "frames are the plain source video, not a render of the layers (pass --layered to render the layers)"}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "encode_chunk", chunk=chunk_id, file=report["file"], frames=frames, format=fmt,
                 inputs_hash=report["plan_hash"], seconds=seconds, layered=report["layered"])
    return report


def latest_chunk_report(project_dir: Path, chunk_id: str) -> dict | None:
    files = sorted((Path(project_dir) / "output").glob(f"{chunk_id}_v[0-9][0-9][0-9].json"))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


# -- final join ------------------------------------------------------------------------------------------------------

class _Sequential:
    """Hand out consecutive slices of one video file, decoded once from the top."""

    def __init__(self, path: Path):
        self.it = media.iter_frames(path)

    def take(self, n: int) -> Iterator[np.ndarray]:
        for _ in range(n):
            frame = next(self.it, None)
            if frame is None:
                raise UserError("a chunk video is shorter than its report says: encode the chunk again")
            yield frame


def master_plan(project_dir: Path) -> list[dict]:
    """Every block of the master in cut order: units from the chunk reports and rejected shots as source blocks."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    reports = {}
    phash = _plan_hash(project_dir)
    for c in read_queue(project_dir)["chunks"]:
        rep = latest_chunk_report(project_dir, c["id"])
        if rep is None:
            raise UserError(f"{c['id']} is not encoded yet: run `lve encode {project_dir.name}` first")
        if rep["plan_hash"] != phash:
            raise UserError(f"{c['id']} was encoded for an earlier plan: encode it again")
        reports[c["id"]] = rep
    blocks = []
    for rep in reports.values():
        for u in rep["units"]:
            blocks.append({"kind": "chunk", "chunk": rep["chunk"], "file": rep["file"], **u})
    for s in doc["shots"]:
        if not contracts.selected(s):
            blocks.append({"kind": "source", "ids": [s["id"]], "split_of": None, "start_f": s["start_f"], "end_f": s["end_f"],
                           "frames": s["end_f"] - s["start_f"] + 1, "overlap_out": 0})
    blocks.sort(key=lambda b: b["start_f"])
    for a, b in zip(blocks, blocks[1:]):
        want = a["overlap_out"]
        if want and (b["split_of"] != a["split_of"] or b["start_f"] != a["end_f"] + 1 - want):
            raise UserError(f"{a['ids'][-1]} wants to cross-fade {want} frames into {b['ids'][0]}, which does not continue it")
    if blocks and blocks[-1]["overlap_out"]:
        raise UserError("the last block still wants to cross-fade into a next one")
    return blocks


def join_master(project_dir: Path, fmt: str = "mp4", require_approval: bool = True) -> dict:
    """Join the latest chunk encodes and the rejected shots into output/master_vNNN.<fmt>."""
    project_dir = Path(project_dir)
    if fmt not in media.VIDEO_FORMATS:
        raise UserError(f"unknown video format {fmt!r}: choose {' or '.join(media.VIDEO_FORMATS)}")
    if require_approval:
        _require_approved(project_dir)
    doc = read_shots(project_dir)
    blocks = master_plan(project_dir)
    expected = sum(b["frames"] for b in blocks) - sum(b["overlap_out"] for b in blocks)
    if expected != doc["frames"]:
        raise UserError(f"the blocks add up to {expected} frames but the clip has {doc['frames']}: "
                        "re-encode the chunks")
    sizes = {tuple(latest_chunk_report(project_dir, b["chunk"])["size"]) for b in blocks if b["kind"] == "chunk"}
    if len(sizes) > 1:
        raise UserError(f"the chunks were encoded at different sizes {sorted(sizes)}: encode them again")
    size = sizes.pop() if sizes else output_size(project_dir)
    fps = float(load_project(project_dir)["fps"])
    readers: dict[str, _Sequential] = {}

    def frames_of(block: dict):
        if block["kind"] == "chunk":
            reader = readers.setdefault(block["chunk"], _Sequential(project_dir / block["file"]))
            return reader.take(block["frames"])
        return source_frames(project_dir, block["start_f"], block["end_f"], size)

    out_root = project_dir / "output"
    n = _next_version(out_root, "master")
    path = out_root / f"master_v{n:03d}.{fmt}"
    t0 = time.perf_counter()
    with memwatch.PeakMemory() as mem:
        frames = _write_all(stitch((frames_of(b), b["frames"], b["overlap_out"]) for b in blocks), path, size, fps, fmt)
    seconds = round(time.perf_counter() - t0, 2)
    if frames != expected:
        path.unlink(missing_ok=True)
        raise UserError(f"the master has {frames} frames, expected {expected}")
    chunk_reports = {b["chunk"]: latest_chunk_report(project_dir, b["chunk"]) for b in blocks if b["kind"] == "chunk"}
    report = {"version": n, "file": path.relative_to(project_dir).as_posix(), "format": fmt, "size": list(size), "fps": fps,
              "frames": frames, "frames_in_file": media.probe(path)["frames"], "clip_frames": doc["frames"],
              "chunks": {c: {"file": r["file"], "sha256": r["sha256"]} for c, r in chunk_reports.items()},
              "rejected_as_source": [b["ids"][0] for b in blocks if b["kind"] == "source"],
              "crossfades": [{"between": [a["ids"][-1], b["ids"][0]], "frames": a["overlap_out"]}
                             for a, b in zip(blocks, blocks[1:]) if a["overlap_out"]],
              "layered": all(r["layered"] for r in chunk_reports.values()) if chunk_reports else False,
              "frame_files_written": 0, "plan_hash": _plan_hash(project_dir), "seconds": seconds, "memory": mem.report(),
              "sha256": _sha256(path),
              "audio": "none: the master carries no audio track yet"}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "encode_master", file=report["file"], frames=frames, format=fmt, inputs_hash=report["plan_hash"],
                 chunks=sorted(chunk_reports), crossfades=len(report["crossfades"]), seconds=seconds)
    return report


# -- command line ----------------------------------------------------------------------------------------------------

def add_cli(sub) -> None:
    p = sub.add_parser("encode", help="4: encode every chunk (or the named ones) to output/, one video per chunk")
    p.add_argument("project")
    p.add_argument("chunks", nargs="*", help="chunk ids, e.g. chunk_01 (default: all)")
    p.add_argument("--format", choices=media.VIDEO_FORMATS, default="mp4")
    p.add_argument("--layered", action="store_true",
                   help="render each shot from its approved layers (planes, characters, FX, props) instead of the plain source video")

    def run(args):
        project = resolve_project(args.project)
        ids = args.chunks or [c["id"] for c in read_queue(project)["chunks"]]
        source = None
        if args.layered:
            from layered_engine.render.compose import LayeredFrames

            source = LayeredFrames(project)
        for cid in ids:
            r = encode_chunk(project, cid, source=source, fmt=args.format)
            print(f"{cid}: {r['frames']} frames, {len(r['crossfades'])} cross-fade(s), {r['seconds']} s, "
                  f"peak {r['memory']['peak_rss_mb']} MB -> {r['file']}")
            if r["note"]:
                print(f"  note: {r['note']}")

    p.set_defaults(func=run)

    j = sub.add_parser("join", help="4: join the chunk videos and the rejected source shots into output/master_vNNN")
    j.add_argument("project")
    j.add_argument("--format", choices=media.VIDEO_FORMATS, default="mp4")

    def run_join(args):
        r = join_master(resolve_project(args.project), args.format)
        print(f"master: {r['frames']} frames, {len(r['crossfades'])} cross-fade(s), {r['seconds']} s -> {r['file']}")
        if r["rejected_as_source"]:
            print(f"  rejected shots kept as plain source: {', '.join(r['rejected_as_source'])}")
        if not r["layered"]:
            print("  note: the chunk videos are plain source frames, not a render of the layers")

    j.set_defaults(func=run_join)
