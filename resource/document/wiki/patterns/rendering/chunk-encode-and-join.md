# Chunk Encode and Final Join

**Summary**: How `lve encode` and `lve join` pipe frames into FFmpeg one chunk at a time and then join the chunk videos and the rejected shots into a master that has exactly the clip's frames, cross-fading the 12-frame overlap of split shots; no image file is ever written.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(a), §(c) Gate 3, §(f) Phase 4, §(i.6)
**Last updated**: 2026-12-15

---

Code: `layered_engine/render/encode.py` (`encode_chunk`, `join_master`, `stitch`, CLI `lve encode` / `lve join`), `media.VideoWriter` (now takes `fmt="mp4"|"webm"`). 15 tests in `tests/test_encode.py`.

## What it does

- **Frames travel through a pipe.** A `FrameSource` (piece → BGR frames) feeds `media.VideoWriter`, i.e. FFmpeg `-f rawvideo -pix_fmt bgr24 -i -`. The code has no call that writes an image; the test snapshots every image file in the project before and after an encode and finds none, and each report says `frame_files_written: 0`. Memory stays at one overlap's worth of frames plus FFmpeg's buffers.
- **One video per chunk** of `intake/queue.json`: `output/<chunk>_vNNN.mp4` (H.264, CRF 18, `veryfast`) or `.webm` (VP9, CRF 30, `-deadline realtime`), plus `<chunk>_vNNN.json` with frames, probed frame count, the pieces, `units`, cross-fades, `plan_hash` and sha256. A second encode writes `_v002`; nothing is overwritten.
- **Final join** `output/master_vNNN.<fmt>` + report: every shot in cut order. Accepted shots come from their chunk's video, rejected shots (not overridden) as plain source frames ([[decisions/keep-rejected-shots-as-source-cuts]]). The master must have exactly the clip's frame count (`doc["frames"]`) or nothing is kept.
- Both refuse to run unless Gate 0 is approved and unchanged ([[concepts/approval-gates]]); the join also refuses a chunk video encoded for an earlier plan (`plan_hash`).

## Cross-fade

`stitch()` concatenates pieces; the last `overlap_out` frames of a piece are blended into the first frames of the next with weights `(i+1)/(k+1)` for the incoming shot (k = 12: 1/13 … 12/13), so neither end repeats a frame and the ramp is even. A piece holds all its frames, overlap included, so the result has `sum(n) − sum(overlap)` frames: a shot split into two parts comes out at its true length. Parts of a split shot are consecutive pieces ([[patterns/intake/chunk-planner]]: part *a* = `[pos, s+5]`, part *b* starts at `s−6`).

Where the cross-fade happens depends on where the planner put the parts:

- **Both parts in one chunk** (a hand-written queue; the planner rarely does it): faded inside the chunk encode. The chunk's `units` then list them as one unit with the inside fade already taken out.
- **Parts in different chunks** (what the planner makes): each chunk video keeps its part whole, overlap included, and the join fades the tail of one into the head of the next. Tested with different flat colours per part: the 12 overlap frames ramp monotonically from part *a*'s colour to part *b*'s.

## Why the join works on units, not chunks

A chunk is a run of consecutive *accepted* shots, so it can span a rejected shot: on the synthetic clip `chunk_01` holds shots 1, 2, 5, 6 while 3 and 4 are rejected. The join therefore reads each chunk report's `units` (a unit = one shot, or the consecutive parts of one split shot that share a chunk), sorts units and rejected shots by start frame, and takes each chunk video's frames in order with one sequential decoder per chunk. The plan is checked before any frame is read: a unit that wants to fade must be followed by the continuation of the same shot at exactly `end_f + 1 − overlap`.

## Frame source

`SourceFrames` (the default) is the resampled **source video** at output size (source size capped at `max_output_height`, even sides), decoded through a pipe with the same `fps` filter that built the analysis proxy, so frame numbers agree with every other module. It is the pass-through for rejected shots and what `lve encode` writes without `--layered`; its reports say `layered: false` and carry a `note`. With `--layered` (`compose.LayeredFrames`, TASK-032) each shot is rendered from its approved planes, characters, props and FX instead ([[patterns/rendering/shot-compositor]]), and the report lists `shots_rendered`. Each chunk and master report also records `memory` (peak resident set of the process and its children, sampled every 0.1 s, `memwatch.PeakMemory`).

Other limits:

- **No audio.** The master has no audio track (`audio: "none…"` in its report). The timeline's `audio` list is empty today.
- **Two lossy generations.** The join decodes the chunk videos and encodes again. Flat grey levels come back about 3 levels darker per generation (8-bit limited-range round trip), which the tests allow for.
- **Source decode cost.** `source_frames` decodes from the start of the file to the piece, so rejected shots late in a long clip cost a full decode each.
- The Phase 4 done test (30 s chunk, no out-of-memory, chunk 2 reuses chunk 1's assets) is run by `lve done-test`: [[patterns/rendering/phase4-done-test]].

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-031-per-chunk-ffmpeg-encode-and-final-join|TASK-031]] · Per-chunk FFmpeg encode and final join · P3
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/layer-4-composite-and-encode]]
- [[patterns/intake/chunk-planner]]
- [[decisions/chunk-by-shots]]
- [[decisions/keep-rejected-shots-as-source-cuts]]
- [[concepts/hardware-target]]
- [[patterns/rendering/shot-compositor]]
- [[patterns/rendering/phase4-done-test]]
