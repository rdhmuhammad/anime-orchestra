---
code: TASK-007
title: Camera and background check
status: done
priority: P1
phase: phase-0
depends: [TASK-006]
docs: [patterns/intake/camera-background-check, decisions/reject-heavy-camera-and-moving-backgrounds]
files: [layered_engine/intake/camera_check.py, tests/test_camera_check.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-007 · Camera and background check

**Summary**: Estimate per-shot camera motion and background residual on the proxy and accept or reject each shot with a readable reason.

## Acceptance Criteria
- [x] Synthetic static and slow-pan shots are accepted; the slow pan is labelled `truck` with pan_pct within 1 point of truth
- [x] The fast pan is rejected with a reason like `pan 23% > 10%`
- [x] The moving-background shot is rejected with a `background moving` reason
- [x] Thresholds come from `project.json` (10% / 2% / 1° / 5%)

## Flow
1. Read the linked docs: [[patterns/intake/camera-background-check]], [[decisions/reject-heavy-camera-and-moving-backgrounds]].
2. phaseCorrelate or ORB + estimateAffinePartial2D between consecutive frames; accumulate.
3. Residual after motion compensation inside the background mask (no mask yet — see the rembg task).

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/camera_check.py`; synthetic: static/slow-pan/flash/on-2s accepted, fast pan (25%) and moving background (18%) rejected with readable reasons; slow pan measured 6.0%. Switched to reference-frame registration after chaining drifted. Tests: tests/test_camera_check.py.
- 2026-12-14: todo → done. pytest 30 passed; CLI e2e on synthetic clip
