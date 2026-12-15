---
code: TASK-002
title: Workspace config and project scaffolding
status: done
priority: P0
phase: phase-0
depends: [TASK-001]
docs: [patterns/workspace/project-layout-and-history, patterns/contracts/intake-json]
files: [layered_engine/workspace.py, layered_engine/project.py, tests/test_workspace.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-002 · Workspace config and project scaffolding

**Summary**: Ask once for a workspace root, save it globally, and create projects inside it with the standard folder layout, `project.json`, an append-only `history.jsonl`, and a read-only copy of the source video with its SHA-256.

## Acceptance Criteria
- [x] `lve workspace init <path>` writes `<path>/config.json` (fps 24, models/libraries paths, GUI port) and a global pointer file
- [x] `lve project new <video> --name <slug>` creates `projects/YYYY-MM-DD_<slug>/` with `source/ intake/ shots/ output/`, `project.json` and `history.jsonl`
- [x] The source is copied into `source/`, marked read-only, and its sha256 is stored in `project.json`
- [x] `history.jsonl` gets one JSON line per event (time, event, inputs hash, note); existing lines are never rewritten
- [x] Unit tests cover all of the above using temp dirs

## Flow
1. Read the linked docs: [[patterns/workspace/project-layout-and-history]], [[patterns/contracts/intake-json]].
2. Global pointer: `~/.layered_engine/workspace.json` (overridable via env `LVE_WORKSPACE`).
3. Project config defaults: fps 24, analysis height 480, chunk budget 720 frames / 8 shots, intake thresholds.
4. History helper `append_event(project, event, **fields)`.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/workspace.py`, `layered_engine/project.py`; 12 tests in `tests/test_workspace.py` (pointer via $LVE_CONFIG_HOME, override via $LVE_WORKSPACE).
- 2026-12-14: todo → done. pytest: 22 passed (tests/test_cli.py, test_workspace.py, test_synth_and_normalize.py)
