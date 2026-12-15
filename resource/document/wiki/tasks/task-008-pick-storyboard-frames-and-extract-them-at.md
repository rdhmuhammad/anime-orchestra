---
code: TASK-008
title: Pick storyboard frames and extract them at full resolution
status: done
priority: P1
phase: phase-0
depends: [TASK-006]
docs: [patterns/intake/storyboard-frame-picking, decisions/one-storyboard-frame-per-shot]
files: [layered_engine/intake/storyboard.py, tests/test_storyboard.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-008 · Pick storyboard frames and extract them at full resolution

**Summary**: Pick the sharpest frame in each accepted shot's first 0.5 s and save it as a full-resolution PNG plus a small thumbnail for the GUI and the LLM.

## Acceptance Criteria
- [x] Exactly one storyboard frame per accepted shot at `shots/<id>/storyboard/fNNNN.png`, full source resolution
- [x] Chosen frame is the max Laplacian variance among the first 12 frames (ties → earliest)
- [x] A ≤ 320 px thumbnail is written alongside
- [x] No other full-res frames are written to disk

## Flow
1. Read the linked docs: [[patterns/intake/storyboard-frame-picking]], [[decisions/one-storyboard-frame-per-shot]].
2. Score on the proxy; extract via timestamp seek from the source.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/storyboard.py`; synthetic: 4 accepted shots → 4 full-res 960×540 PNGs + ≤320 px JPEG thumbs, sharpest-of-12 verified, full-res matches proxy frame. Tests: tests/test_storyboard.py.
- 2026-12-14: in-progress → done. pytest 43 passed; CLI e2e on synthetic clip
