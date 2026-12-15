---
code: TASK-024
title: Pose to spline keyframes (motion_keyframes.json)
status: done
priority: P2
phase: phase-2
depends: [TASK-010]
docs: [concepts/layer-3a-motion-extraction, decisions/splines-not-smoothstep, patterns/contracts/motion-json]
files: [layered_engine/motion/pose.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-024 · Pose to spline keyframes (motion_keyframes.json)

**Summary**: Run MediaPipe Pose on the proxy and store joint angles as Catmull-Rom splines with confidence.

## Acceptance Criteria
- [ ] motion_keyframes.json validates
- [ ] No per-segment easing; velocity is continuous across keys

## Flow
1. Read the linked docs: [[concepts/layer-3a-motion-extraction]], [[decisions/splines-not-smoothstep]], [[patterns/contracts/motion-json]].
2. MediaPipe Pose Landmarker VIDEO mode.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. tests/test_pose.py: motion_keyframes.json validates (rejects step, easing, bad keys), velocity jump <1e-3 at every key, fit within tolerance, extraction over the synthetic project's proxy with a fake backend, worker protocol with a stand-in. MediaPipe NOT installed or run (needs its own env, see decision); real-footage landmark quality unverified.
