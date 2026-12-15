---
code: TASK-034
title: Overlay masks: ignore in camera check, inpaint from plate
status: done
priority: P2
phase: phase-0
depends: [TASK-007]
docs: [decisions/mask-burned-in-overlays, patterns/intake/camera-background-check]
files: [layered_engine/intake/camera_check.py, layered_engine/gui/gate0_app.py, layered_engine/project.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-034 · Overlay masks: ignore in camera check, inpaint from plate

**Summary**: Let the user draw logo/caption rectangles (project.json overlay_masks) at Gate 0; the camera check ignores features inside them. Clean-plate inpainting of the masks comes with TASK-015.

## Acceptance Criteria
- [x] overlay_masks in project.json, edited from Gate 0 and logged to history.jsonl
- [x] Camera check ignores features inside masks; test with a synthetic static logo over a panning shot
- [x] On the real clip the logo no longer contributes matches

## Flow
1. Read the linked docs: [[decisions/mask-burned-in-overlays]], [[patterns/intake/camera-background-check]].

## Log
- 2026-12-14: Created.
- 2026-12-14: Implemented: `layered_engine/overlays.py`, camera check keep-masks, `gate0.add_overlay_mask/remove_overlay_mask`, Gate 0 screen section (click two corners, type numbers, list, remove). Tests: tests/test_overlays.py (static caption over a 6 % pan is rejected without the mask, accepted with it) and 3 in tests/test_gate0.py; 80 tests pass. Real clip: two masks (left logo frames 0-119, right logo 120-199); logo keypoints 15-19 per frame -> 0. Side finding: masking exposed single-frame path spikes (rotation 1.07 deg rejected the clip); path is now median-filtered. Inpainting the masks is still TASK-015.
- 2026-12-14: in-progress → done. pytest 80 passed; masks added via Gate 0 on the real clip
