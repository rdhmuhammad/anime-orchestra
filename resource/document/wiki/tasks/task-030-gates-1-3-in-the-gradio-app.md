---
code: TASK-030
title: Gates 1–3 in the Gradio app
status: done
priority: P3
phase: phase-4
depends: [TASK-011, TASK-025]
docs: [concepts/approval-gates, decisions/gradio-gate-gui, patterns/gates/gates-1-3-checks-and-versions]
files: [layered_engine/gui/]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-030 · Gates 1–3 in the Gradio app

**Summary**: Extend the gate app with first-frame, cutout/plate and motion-preview gates.

## Acceptance Criteria
- [ ] Each gate logs decisions to history.jsonl and never overwrites approved files

## Flow
1. Read the linked docs: [[concepts/approval-gates]], [[decisions/gradio-gate-gui]].
2. Reuse Gate 0 patterns.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. started
- 2026-12-15: in-progress → done. Gates 1-3 are tabs in the Gradio app (gui/gates_app.py) over UI-free gates/gate1-3.py; every decision goes to history.jsonl and approvals/edits/tweaks are exclusive-create versioned files, never overwritten (tests/test_gates_1_3.py, 58 passed; full suite 452 passed, 1 skipped). Checked in the browser on a synthetic project: four tabs render, Gate 2 approve blocked until manifest written then approved. Not driven in browser: proxy video and Gate 3 tweak buttons. Not built: swing test, sheet alignment, brush alpha, SAM clicks, live sliders.
