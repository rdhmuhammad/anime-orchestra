---
code: TASK-035
title: Flag big moving objects at intake (3D prop candidates)
status: done
priority: P2
phase: phase-0
depends: [TASK-007]
docs: [decisions/big-movers-become-3d-props, patterns/intake/camera-background-check]
files: [layered_engine/intake/camera_check.py, layered_engine/intake/shots.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-035 · Flag big moving objects at intake (3D prop candidates)

**Summary**: Detect frames where a large region moves independently of the background (like the tram), store the frame range and coarse path as big_mover in shots.json, show it at Gate 0, and do not reject the shot for it.

## Acceptance Criteria
- [x] shots.json carries big_movers [{start_f, end_f, path}] and the contract validates it
- [x] The real tram clip is flagged for about frames 80-140; a static shot is not flagged
- [x] Gate 0 shows the flag in the shot table

## Flow
1. Read the linked docs: [[decisions/big-movers-become-3d-props]], [[patterns/intake/camera-background-check]].

## Log
- 2026-12-14: Created.
- 2026-12-14: Implemented. Field is `big_movers` (a list: one shot can have several) instead of `big_mover`. Real clip: tram flagged frames 74-145 (peak 30 %, travels 61 %); synthetic shots, a 6 % pan, a person-sized object and a big static object are not flagged. Tests in tests/test_movers.py. Gate 0: table column, info line and green outline on the preview. Intake cannot tell a tram from a travelling close-up character; Gate 0 decides.
- 2026-12-14: in-progress → done. pytest 98 passed; tram flagged at frames 74-145 on the real clip
