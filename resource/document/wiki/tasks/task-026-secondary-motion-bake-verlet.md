---
code: TASK-026
title: Secondary motion bake (Verlet)
status: done
priority: P2
phase: phase-2b
depends: [TASK-024]
docs: [patterns/motion/offset-from-rest-verlet, concepts/secondary-motion, decisions/own-verlet-solver-instead-of-spine]
files: [layered_engine/motion/secondary.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-026 · Secondary motion bake (Verlet)

**Summary**: Implement the offset-from-rest spring chain solver and bake secondary_motion.json.

## Acceptance Criteria
- [ ] Frame 0 offsets are exactly zero
- [ ] Hair lags and settles after the parent stops
- [ ] Same input_hash ⇒ byte-identical bake

## Flow
1. Read the linked docs: [[patterns/motion/offset-from-rest-verlet]], [[concepts/secondary-motion]], [[decisions/own-verlet-solver-instead-of-spine]].
2. NumPy float64, 120 Hz, fixed iterations, seeded wind.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. tests/test_secondary.py 20 passed: frame 0 offsets exactly 0.0 (also when the parent is moving at frame 0), tip trails 2.9 px / peak 3.6 px at frame 22 then 0.04 px left at frame 95, same inputs byte-identical (and same input_hash reuses the version), no explosion under a step input (stretch <1e-6), bend limit and colliders hold. Synthetic head only; no real hair, no mesh drawing of the bake.
