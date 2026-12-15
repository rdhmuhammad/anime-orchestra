---
code: TASK-016
title: Write and validate layers_manifest.json
status: done
priority: P1
phase: phase-1
depends: [TASK-014]
docs: [patterns/contracts/layers-manifest]
files: [layered_engine/contracts.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-016 · Write and validate layers_manifest.json

**Summary**: Emit the Layer 2 → 3 manifest (ids, types, files, z-order, pivots, parents, bounds) and validate it.

## Acceptance Criteria
- [x] Manifest validates for all documented types
- [x] v1 manifests stay valid

## Flow
1. Read the linked docs: [[patterns/contracts/layers-manifest]].
2. Extend contracts.py.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: Implemented validator (all 8 documented types, v1 stays valid, file checks, hole-coverage hard fail) and the Phase 1 builder `lve manifest`. 50 manifest tests; mutation checks confirm the coverage and relative-path rules can fail. Real tram shot validates with `--only char_01`.
- 2026-12-15: in-progress → done. 183 tests passed (50 manifest tests); real tram shot validates with --only char_01; mutation checks on coverage and path rules
