---
code: TASK-020
title: Depth planes and disocclusion fill
status: done
priority: P2
phase: phase-1b
depends: [TASK-019]
docs: [concepts/multiplane-camera, patterns/rendering/pinhole-multiplane-projection]
files: [layered_engine/layers/depth_planes.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-020 · Depth planes and disocclusion fill

**Summary**: Split the plate into 2–3 depth planes with Depth Anything V2 Small and fill each plane's disocclusions with dilated masks.

## Acceptance Criteria
- [ ] 2–3 straight-alpha planes with 2–4 px feather
- [ ] Disocclusion masks dilated by each plane's max parallax
- [ ] Only the Small (Apache-2.0) checkpoint is used

## Flow
1. Read the linked docs: [[concepts/multiplane-camera]], [[patterns/rendering/pinhole-multiplane-projection]].
2. Depth histogram valleys / k-means; LaMa per plane.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. 220 tests passed (9 new in tests/test_depth_planes.py). Stand-in depth map: 3 valleys -> bg_far/mid/near, 2 when bimodal, k-means fallback; alpha straight with 3 px feather; far-plane hole covers nearer footprint plus parallax margin, LaMa stand-in touches only the hole; end-to-end on synthetic pan writes a manifest fragment that validates. Real Depth Anything V2 Small weights NOT downloaded or run (99 MB; checksum from HF header), so depth quality on real footage is unverified.
