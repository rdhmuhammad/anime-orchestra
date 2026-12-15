---
code: TASK-004
title: Normalize to project fps and build the analysis proxy
status: done
priority: P0
phase: phase-0
depends: [TASK-002]
docs: [decisions/resample-to-project-fps-with-proxy, concepts/layer-0-video-intake]
files: [layered_engine/intake/normalize.py, tests/test_normalize.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-004 · Normalize to project fps and build the analysis proxy

**Summary**: Resample the source once to `project.fps` (24) and write a 480p analysis proxy; never write full-resolution frame sequences.

## Acceptance Criteria
- [x] `intake/proxy.mp4` exists at exactly project fps with height 480 (width even, aspect kept)
- [x] Frame count equals round(duration × fps) ± 1
- [x] Probe info (source fps, resolution, duration, codec) is stored in `project.json`
- [x] A frame reader yields proxy frames as numpy arrays without writing PNGs
- [x] `seek_source_frame(f)` returns the full-res source frame at time f / fps

## Flow
1. Read the linked docs: [[decisions/resample-to-project-fps-with-proxy]], [[concepts/layer-0-video-intake]].
2. ffprobe the source; ffmpeg `-vf fps=24,scale=-2:480` with a near-lossless intra-friendly encode.
3. Implement a streaming reader (FFmpeg rawvideo pipe) shared by all intake steps.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/normalize.py` + `layered_engine/media.py`; proxy 854×480 @ 24/1 via `fps=24,scale=-2:480`; cached by source hash; `source_frame()` seeks the source at f/fps.
- 2026-12-14: todo → done. pytest: 22 passed (tests/test_cli.py, test_workspace.py, test_synth_and_normalize.py)
