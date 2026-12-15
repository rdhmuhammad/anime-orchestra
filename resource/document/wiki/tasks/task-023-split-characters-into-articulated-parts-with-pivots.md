---
code: TASK-023
title: Split characters into articulated parts with pivots
status: done
priority: P2
phase: phase-2
depends: [TASK-016]
docs: [concepts/layer-2-cutouts-and-clean-plate, patterns/contracts/layers-manifest, patterns/assets/cutout-alpha-rules]
files: [layered_engine/layers/parts.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-023 · Split characters into articulated parts with pivots

**Summary**: Split a character cutout into torso/head/limb parts with rounded overlap caps, pivots and parent links.

## Acceptance Criteria
- [ ] Rotating any part ±45° shows no gap at the joint
- [ ] Manifest has pivot_xy and parent_id for every part

## Flow
1. Read the linked docs: [[concepts/layer-2-cutouts-and-clean-plate]], [[patterns/contracts/layers-manifest]], [[patterns/assets/cutout-alpha-rules]].
2. Pose landmarks seed the cut lines; manual correction in the GUI later.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. tests/test_parts.py 11 passed: all 10 parts have pivot_xy and parent_id in a validating manifest; joint gap test at +-45 deg = 0 missing px on every joint, and 20+ px missing with caps switched off (control); rest stack reproduces the cutout. Synthetic figure only; no real cutout or MediaPipe landmarks run.
