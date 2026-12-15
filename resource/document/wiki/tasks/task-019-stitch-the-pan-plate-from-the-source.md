---
code: TASK-019
title: Stitch the pan plate from the source shot
status: done
priority: P2
phase: phase-1b
depends: [TASK-015]
docs: [decisions/stitch-pan-plate-from-source, concepts/multiplane-camera]
files: [layered_engine/layers/pan_plate.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-019 · Stitch the pan plate from the source shot

**Summary**: Align a ≤10% pan shot's frames, mask characters, and take a temporal median into one wide plate; fill never-seen pixels with LaMa.

## Acceptance Criteria
- [ ] Wide plate covers the whole pan
- [ ] No ghosts at 100% zoom
- [ ] Holes filled by LaMa only where no frame saw the pixel

## Flow
1. Read the linked docs: [[decisions/stitch-pan-plate-from-source]], [[concepts/multiplane-camera]].
2. phaseCorrelate alignment, warp into canvas, masked median.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. 211 tests passed (9 new in tests/test_pan_plate.py). Synthetic 8% pan: canvas covers whole pan, median matches ground-truth world with the walking character gone (<0.5% px off), unmasked control scores worse on source match, LaMa stand-in touches only never-seen pixels (interior all filled, nothing outside). Real LaMa/segmentation weights and real footage not run; plate is proxy resolution.
