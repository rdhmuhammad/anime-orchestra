---
code: TASK-032
title: Phase 4 end-to-end done test
status: done
priority: P3
phase: phase-4
depends: [TASK-026, TASK-027, TASK-028, TASK-029, TASK-030, TASK-031]
docs: [concepts/mvp-build-order, patterns/rendering/phase4-done-test, patterns/rendering/shot-compositor, patterns/workspace/character-library]
files: [layered_engine/render/compose.py, layered_engine/render/phase4.py, layered_engine/library.py, layered_engine/memwatch.py, tests/test_phase4.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-032 · Phase 4 end-to-end done test

**Summary**: Render a 30 s multi-shot chunk end to end on the E14 and reuse its assets in a second chunk.

## Acceptance Criteria
- [x] No out-of-memory on the E14 (peak 8.6 GB of 15.8 GB over the whole run; the render itself 288 MB)
- [x] Chunk 2 reuses chunk 1's approved character assets (library `lead` v001, sha256 f8ab12e982f3, drawn in shots 9–11)

## Flow
1. Read the linked docs: [[concepts/mvp-build-order]].
2. Build what the test needs and the plan did not list: the z-order compositor ([[patterns/rendering/shot-compositor]]) and the character library ([[patterns/workspace/character-library]]).
3. Measure and record runtime in the wiki: [[patterns/rendering/phase4-done-test]].

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: Built `render/compose.py`, `library.py`, `memwatch.py`, `render/phase4.py` (`lve done-test`, `lve compose-preview`, `lve library`, `lve encode --layered`). Run on a 41 s synthetic clip (11 shots, real BiRefNet + LaMa): first chunk 30.0 s, 619 s total, peak 8.6 GB, chunk 2 reused chunk 1's library character. Found and fixed: too-tight suggested camera intent, hole contract vs library art, plate/camera resolution mismatch. All gates were approved by the script, characters are still cards, no real footage.
- 2026-12-15: todo → in-progress. implementing compositor, library, harness
- 2026-12-15: in-progress → done. lve done-test on a 41 s synthetic clip (11 shots, real BiRefNet+LaMa, from scratch): first chunk 721 frames = 30.0 s, 619 s total, peak 8.57 GB of 15.85 GB (layered chunk encode alone 288 MB), master 991/991 frames, chunk 2 shots 9-11 drew chunk 1's library character (sha256 f8ab12e982f3); 473 tests passed. Synthetic footage, gates approved by the script, characters are still cards.
