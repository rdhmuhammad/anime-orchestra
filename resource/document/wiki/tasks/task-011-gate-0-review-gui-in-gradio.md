---
code: TASK-011
title: Gate 0 review GUI in Gradio
status: done
priority: P1
phase: phase-0
depends: [TASK-010]
docs: [concepts/approval-gates, decisions/gradio-gate-gui, concepts/layer-0-video-intake]
files: [layered_engine/gui/gate0.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-011 · Gate 0 review GUI in Gradio

**Summary**: A local Gradio screen to review shots, rejects and storyboard frames, override rejections, change storyboard frames and approve the chunk plan.

## Acceptance Criteria
- [x] `lve gui <project>` serves on localhost
- [x] Shows each shot with thumbnail, frame range, camera numbers and status/reason
- [x] User can override a rejection (with a warning), pick another storyboard frame, and approve
- [x] Every action appends to `history.jsonl`; approval writes `shots/<id>/gates/gate_0.json`

## Flow
1. Read the linked docs: [[concepts/approval-gates]], [[decisions/gradio-gate-gui]], [[concepts/layer-0-video-intake]].
2. Gradio Blocks; read/write only through the contract files.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/gates/gate0.py` + `layered_engine/gui/gate0_app.py`; 10 tests in tests/test_gate0.py; checked in the browser on the synthetic demo (override, approve, hand-picked frame, approval invalidated after change, note cleared). Approval records are versioned (`gate_0_vNNN.json`) instead of one `gate_0.json`. Cut editing split out to TASK-033.
- 2026-12-14: in-progress → done. pytest 70 passed; browser check on synthetic demo
