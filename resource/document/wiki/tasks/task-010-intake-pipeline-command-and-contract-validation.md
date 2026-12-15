---
code: TASK-010
title: Intake pipeline command and contract validation
status: done
priority: P1
phase: phase-0
depends: [TASK-005, TASK-007, TASK-008, TASK-009]
docs: [concepts/layer-0-video-intake, patterns/contracts/intake-json]
files: [layered_engine/intake/pipeline.py, layered_engine/contracts.py, tests/test_intake_pipeline.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-010 · Intake pipeline command and contract validation

**Summary**: `lve intake <project>` runs 0a–0e end to end and writes `shots.json` and `queue.json` that validate against the documented contract, plus a short summary for the LLM.

## Acceptance Criteria
- [x] On the synthetic clip the command writes valid `intake/shots.json` and `intake/queue.json`
- [x] Expected accept/reject statuses match the truth file
- [x] `history.jsonl` records the intake run with the inputs hash
- [x] A ≤ 40-line text summary is printed (shots, rejects with reasons, chunks)

## Flow
1. Read the linked docs: [[concepts/layer-0-video-intake]], [[patterns/contracts/intake-json]].
2. Lightweight validators in `contracts.py` (no heavy schema dependency).

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/pipeline.py` + `layered_engine/contracts.py`; synthetic statuses match truth, both contracts validate, history logs `intake_run` with per-step seconds, summary 9 lines. 21.8 s on the dev machine. Tests: tests/test_intake_pipeline.py.
- 2026-12-14: in-progress → done. pytest 60 passed; lve intake run e2e 21.8 s
