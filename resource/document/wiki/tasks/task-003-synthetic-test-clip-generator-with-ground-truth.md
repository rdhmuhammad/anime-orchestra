---
code: TASK-003
title: Synthetic test clip generator with ground truth
status: done
priority: P0
phase: phase-0
depends: [TASK-001]
docs: [concepts/mvp-build-order, concepts/layer-0-video-intake, patterns/intake/camera-background-check]
files: [layered_engine/testing/synth.py, tests/conftest.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-003 · Synthetic test clip generator with ground truth

**Summary**: Generate small deterministic test videos with known cuts, holds, pans and moving backgrounds plus a ground-truth JSON, so every intake step has an automated test before real clips arrive.

## Acceptance Criteria
- [x] `lve synth <out.mp4>` writes an MP4 and `<out>.truth.json` (cut frames, per-shot expected status and reason)
- [x] The clip contains: a static shot, a slow ≤10% pan, a fast >10% pan, a moving-background shot, a white impact flash inside a shot, and a shot animated on 2s
- [x] Source fps is 23.976 so resampling is exercised
- [x] Generation is deterministic (seeded) and takes < 30 s on the laptop

## Flow
1. Read the linked docs: [[concepts/mvp-build-order]], [[concepts/layer-0-video-intake]], [[patterns/intake/camera-background-check]].
2. Paint a wide procedural background (gradients + shapes) and a simple 'character' sprite with OpenCV.
3. Crop a moving window for pans; animate noise blobs for the moving background; duplicate frames for on-2s.
4. Pipe frames into FFmpeg (libx264, yuv420p).

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/testing/synth.py`: 6 shots × 60 frames at 24000/1001, 960×540, ~1–2 s to generate; deterministic check in tests.
- 2026-12-14: todo → done. pytest: 22 passed (tests/test_cli.py, test_workspace.py, test_synth_and_normalize.py)
