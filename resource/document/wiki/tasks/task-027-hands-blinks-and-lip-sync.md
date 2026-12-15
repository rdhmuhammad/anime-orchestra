---
code: TASK-027
title: Hands, blinks and lip sync
status: done
priority: P3
phase: phase-2c
depends: [TASK-025]
docs: [concepts/hands-faces-lip-sync, patterns/motion/sprite-swap-hysteresis, patterns/motion/rhubarb-mouth-mapping]
files: [layered_engine/motion/face_hand.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-027 · Hands, blinks and lip sync

**Summary**: Classify hand poses and blinks into sprite swaps with hysteresis and drive mouths from Rhubarb.

## Acceptance Criteria
- [ ] 5 s English line: mouths on 2s, seeded blinks, no hand flicker

## Flow
1. Read the linked docs: [[concepts/hands-faces-lip-sync]], [[patterns/motion/sprite-swap-hysteresis]], [[patterns/motion/rhubarb-mouth-mapping]].
2. MediaPipe Hand/Face; Rhubarb CLI.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. tests/test_face_hand.py 26 passed: 5 s (120 frame) line gives mouths only on even frames held >=2, seeded blinks (same seed same frames, 2-6 s apart, 5 frames), noisy hand closing: plain nearest sprite 12 short runs/10 flips, hysteresis 1 switch and none <3 frames. Synthetic input and a stand-in Rhubarb executable only; real Rhubarb, MediaPipe Hand/Face (worker API-checked against 1.4.0, not run; model files absent) and real footage not run.
