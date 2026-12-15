---
code: TASK-025
title: Articulated character render and preview (Phase 2 done test)
status: done
priority: P2
phase: phase-2
depends: [TASK-023, TASK-024]
docs: [concepts/layer-3a-motion-extraction, concepts/layer-4-composite-and-encode]
files: [layered_engine/render/, web/preview/]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-025 · Articulated character render and preview (Phase 2 done test)

**Summary**: Drive the parts from the spline keyframes and preview at 24 fps.

## Acceptance Criteria
- [ ] Smooth walk/gesture preview with no stop-and-go and no joint gaps

## Flow
1. Read the linked docs: [[concepts/layer-3a-motion-extraction]], [[concepts/layer-4-composite-and-encode]].
2. PixiJS preview; Python reference renderer for tests.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → done. tests/test_rig_preview.py: 72-frame 24 fps preview.mp4, smoothness (no stalled keys, continuous velocity) and per-frame joint-gap checks pass; browser maths cross-checked against Python under Node at 5 frames (1e-6). Synthetic figure only; page not viewed in a real browser; real walk clip not run.
