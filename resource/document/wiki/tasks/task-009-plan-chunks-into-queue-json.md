---
code: TASK-009
title: Plan chunks into queue.json
status: done
priority: P1
phase: phase-0
depends: [TASK-007]
docs: [patterns/intake/chunk-planner, decisions/chunk-by-shots]
files: [layered_engine/intake/chunks.py, tests/test_chunks.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-009 · Plan chunks into queue.json

**Summary**: Group accepted shots into chunks of whole shots under the frame and shot budget, splitting over-long shots at the lowest-motion frame with a 12-frame overlap.

## Acceptance Criteria
- [x] No chunk exceeds 720 frames or 8 shots (except a split part, which is ≤ budget by construction)
- [x] No shot is cut except an over-long one, split at a motion minimum with a 12-frame overlap and `split_of` set
- [x] Rejected shots are not queued
- [x] Unit tests cover budget edges and the long-shot split

## Flow
1. Read the linked docs: [[patterns/intake/chunk-planner]], [[decisions/chunk-by-shots]].
2. Greedy pass over accepted shots; long-shot split uses the per-frame difference curve.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/chunks.py`; budget edges, 8-shot cap, reject/override, 1,500-frame shot split at its calm moment with 12 shared frames. Tests: tests/test_chunks.py.
- 2026-12-14: in-progress → done. pytest 43 passed; CLI e2e on synthetic clip
