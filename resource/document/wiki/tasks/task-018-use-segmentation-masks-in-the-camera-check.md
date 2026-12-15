---
code: TASK-018
title: Use segmentation masks in the camera check
status: done
priority: P2
phase: phase-1
depends: [TASK-007, TASK-014]
docs: [patterns/intake/camera-background-check]
files: [layered_engine/intake/camera_check.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-018 · Use segmentation masks in the camera check

**Summary**: Mask characters out of the camera/background check with the rembg model so a moving character is not counted as background motion.

## Acceptance Criteria
- [ ] A shot with a walking character on a static background is accepted
- [ ] Masks are computed on the proxy only

## Flow
1. Read the linked docs: [[patterns/intake/camera-background-check]].
2. Reuse the cutout model at proxy resolution, every few frames.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. 202 tests passed; walker clip 3.6% bg residual unmasked -> <0.5% masked (stub masker); masker receives proxy-sized frames every 4th frame (test). Real model not timed.
