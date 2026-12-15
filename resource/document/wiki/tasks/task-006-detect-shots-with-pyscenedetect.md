---
code: TASK-006
title: Detect shots with PySceneDetect
status: done
priority: P0
phase: phase-0
depends: [TASK-003, TASK-004]
docs: [patterns/intake/shot-detection, decisions/one-storyboard-frame-per-shot]
files: [layered_engine/intake/shots.py, tests/test_shots.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-006 · Detect shots with PySceneDetect

**Summary**: Find hard cuts on the proxy with AdaptiveDetector (min_scene_len 12) cross-checked by HashDetector, flagging cuts only one detector sees.

## Acceptance Criteria
- [x] Every ground-truth cut in the synthetic clip is found within ±1 frame
- [x] The white impact flash inside a shot does not create a cut
- [x] Shots are contiguous, cover every frame, and use inclusive `end_f`
- [x] Detector name and parameters are recorded for `shots.json`

## Flow
1. Read the linked docs: [[patterns/intake/shot-detection]], [[decisions/one-storyboard-frame-per-shot]].
2. Run scenedetect on the proxy; merge results; enforce min shot length.
3. Return a list of shots with ids `shot_001…`.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/shots.py`; all 5 synthetic cuts exact; flash dropped by the new flash filter (both detectors reported it). Tests: tests/test_shots.py.
- 2026-12-14: in-progress → done. pytest 30 passed; CLI e2e on synthetic clip
