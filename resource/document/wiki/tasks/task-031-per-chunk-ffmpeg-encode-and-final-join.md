---
code: TASK-031
title: Per-chunk FFmpeg encode and final join
status: done
priority: P3
phase: phase-4
depends: [TASK-025, TASK-021]
docs: [concepts/layer-4-composite-and-encode, patterns/intake/chunk-planner, patterns/rendering/chunk-encode-and-join]
files: [layered_engine/render/encode.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-031 · Per-chunk FFmpeg encode and final join

**Summary**: Pipe composited frames into FFmpeg per chunk and join chunks with cross-faded overlaps.

## Acceptance Criteria
- [ ] No per-layer PNG sequences on disk
- [ ] Split shots join with a 12-frame cross-fade

## Flow
1. Read the linked docs: [[concepts/layer-4-composite-and-encode]], [[patterns/intake/chunk-planner]].
2. FFmpeg rawvideo stdin.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. started
- 2026-12-15: in-progress → done. render/encode.py: lve encode pipes rawvideo into FFmpeg per chunk (mp4/webm), lve join builds master with 12-frame cross-fades of split shots and rejected shots as source frames; reports show frame_files_written 0 and exact frame count (tests/test_encode.py, 15 passed; full suite 452 passed, 1 skipped). Synthetic data only; frames are plain source because no z-order compositor exists; no audio in master.
