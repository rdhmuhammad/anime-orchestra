---
code: TASK-033
title: Gate 0: move and merge cuts
status: done
priority: P2
phase: phase-0
depends: [TASK-011]
docs: [concepts/approval-gates, patterns/intake/shot-detection]
files: [layered_engine/gates/gate0.py, layered_engine/gui/gate0_app.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-033 · Gate 0: move and merge cuts

**Summary**: Let the user move a cut, merge two shots or split one at Gate 0, then re-run the camera check, holds, storyboard and chunks for the shots that changed while keeping overrides and hand-picked frames.

## Acceptance Criteria
- [x] Merge, split and move-cut actions exist in gate0.py and the GUI
- [x] Only the affected shots are re-analysed; overrides and hand-picked frames on other shots survive
- [x] Each edit is logged to history.jsonl and invalidates an existing approval

## Flow
1. Read the linked docs: [[concepts/approval-gates]], [[patterns/intake/shot-detection]].

## Log
- 2026-12-14: Created.
- 2026-12-14: Implemented `gate0.move_cut/merge_shots/split_shot` and the Gate 0 *Cuts* section; camera check, holds and storyboard take `only=`. 9 tests in tests/test_cut_edit.py (incl. a spy proving only the affected frames are decoded). Checked in the browser on the synthetic demo: split shot_002 at 90, merged it back. Shot ids are stable (never renumbered), see [[patterns/intake/shot-detection]].
- 2026-12-14: in-progress → done. pytest 89 passed; split and merge checked in the Gate 0 screen
