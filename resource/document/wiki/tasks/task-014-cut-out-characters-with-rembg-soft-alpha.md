---
code: TASK-014
title: Cut out characters with rembg (soft alpha + decontamination)
status: done
priority: P1
phase: phase-1
depends: [TASK-010]
docs: [concepts/layer-2-cutouts-and-clean-plate, patterns/assets/cutout-alpha-rules]
files: [layered_engine/layers/cutout.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-014 · Cut out characters with rembg (soft alpha + decontamination)

**Summary**: Cut each character out of a storyboard frame with rembg `isnet-anime` (or `u2net_human_seg`), keeping soft alpha and removing background colour from edges.

## Acceptance Criteria
- [x] Straight-alpha RGBA PNG per character at full resolution
- [x] Alpha is soft (no binary threshold) with alpha-only 1–2 px blur
- [x] Colour decontamination applied using the clean plate
- [x] Runs on CPU in under a minute per frame

## Flow
1. Read the linked docs: [[concepts/layer-2-cutouts-and-clean-plate]], [[patterns/assets/cutout-alpha-rules]].
2. rembg session per model; models stored in `<workspace>/models`.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented `lve cutout` (layered_engine/layers/cutout.py) and 13 ground-truth tests (soft alpha, decontamination with plate and estimate, no halo over black/white/magenta, ghost-ring regression, versioned output). CPU 2.45 s per 1024x576 frame. NOT yet run on a real drawing: `isnet-anime` returns nothing on the live-action tram clip, as expected. Stays in progress until a real anime frame (or the human model) has been cut and inspected.
- 2026-12-14: Real anime film still supplied by the user: isnet-anime fails on it too (soft painterly style; 0.2 % of the frame detected, crops worse). Needs a general model (birefnet-general-lite or isnet-general-use; each a new download) before this task can close on real evidence.
- 2026-12-14: Done on real evidence. BiRefNet lite (new default) cuts a real anime film still: large figure whole-frame in 16 s, small figure via `--box`; no halo over black/white/magenta or shifted over flat colour. Added `--box`, 16 tests pass.
- 2026-12-15: in-progress → done. 16 cutout tests pass; real anime frame cut with BiRefNet lite (whole frame 16 s, small figure via --box), no halo; full suite 111 passed before the box option
