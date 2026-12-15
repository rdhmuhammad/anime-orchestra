---
code: TASK-017
title: Static shift test (Phase 1 done test)
status: done
priority: P1
phase: phase-1
depends: [TASK-015, TASK-016]
docs: [concepts/mvp-build-order, concepts/layer-2-cutouts-and-clean-plate, patterns/assets/static-shift-test]
files: [layered_engine/render/static_shift.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-017 · Static shift test (Phase 1 done test)

**Summary**: Composite the character shifted ±100 px over the clean plate and check for halos and leftover pixels.

## Acceptance Criteria
- [x] Zero halo and zero leftover pixels at ±100 px (automatic check + 200% visual check)

## Flow
1. Read the linked docs: [[concepts/mvp-build-order]], [[concepts/layer-2-cutouts-and-clean-plate]].
2. Simple numpy compositor using straight alpha.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: Implemented `lve shift-test` (layered_engine/render/static_shift.py). Leftover = looks like the character and unlike the nearby plate; halo = median edge lean toward the old background. 16 tests with ground truth and controls; mutation checks fail the right tests. Real tram shot and the anime film still (full Phase 1 chain by CLI) pass at +-100 px; 200 % crops checked. Plate haze behind a large figure is visible but is not measured by this test (see the pattern page).
- 2026-12-15: in-progress → done. 199 tests passed (16 shift tests with controls, mutation-checked); tram shot and anime film still pass at +-100 px with 200% crops checked
