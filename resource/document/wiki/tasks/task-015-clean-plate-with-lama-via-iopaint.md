---
code: TASK-015
title: Clean plate with LaMa via IOPaint
status: done
priority: P1
phase: phase-1
depends: [TASK-014]
docs: [concepts/layer-2-cutouts-and-clean-plate, patterns/assets/clean-plate-inpainting, decisions/lama-onnx-instead-of-iopaint]
files: [layered_engine/layers/clean_plate.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-015 · Clean plate with LaMa via IOPaint

**Summary**: Inpaint the background behind every cutout with LaMa on CPU to produce `bg_plate.png`.

## Acceptance Criteria
- [x] `bg_plate.png` has no character remnants inside dilated cutout masks
- [x] Runs with `--device=cpu`

## Flow
1. Read the linked docs: [[concepts/layer-2-cutouts-and-clean-plate]].
2. Dilate masks a few px; call IOPaint/LaMa; verify.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: Implemented `lve plate` (layered_engine/layers/clean_plate.py): LaMa ONNX on CPU (decision: lama-onnx-instead-of-iopaint), hole = cutouts + 6 px + overlay masks, only the hole changes. Ground-truth test with the real model: no remnant, outside identical. Real anime frame and the tram clip checked by eye; fixed a mirrored-mask bug that left a removed person's legs. Full suite 133 passed.
- 2026-12-15: in-progress → done. 133 tests passed incl. real-LaMa ground-truth no-remnant test; checked on real anime frame and tram clip
