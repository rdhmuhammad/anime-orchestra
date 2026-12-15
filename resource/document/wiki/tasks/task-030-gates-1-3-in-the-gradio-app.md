---
code: TASK-030
title: Gates 1–3 in the Gradio app
status: todo
priority: P3
phase: phase-4
depends: [TASK-011, TASK-025]
docs: [concepts/approval-gates, decisions/gradio-gate-gui]
files: [layered_engine/gui/]
created: 2026-12-14
updated: 2026-12-14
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
