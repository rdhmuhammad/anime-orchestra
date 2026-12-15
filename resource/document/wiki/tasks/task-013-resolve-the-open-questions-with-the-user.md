---
code: TASK-013
title: Resolve the open questions with the user
status: done
priority: P2
phase: phase-0
depends: []
docs: [concepts/open-questions, concepts/input-paths]
files: []
created: 2026-12-14
updated: 2026-12-14
---

# TASK-013 · Resolve the open questions with the user

**Summary**: Get the user's answers to the four §(g) questions and the hardware question raised during implementation (open question 5) and record each as a decision page.

## Acceptance Criteria
- [x] Each of the 4 questions has an answer recorded as a decision page (or explicitly deferred)
- [x] `project.json` defaults updated where an answer changes them (resolution, rejected-shot policy)

## Flow
1. Read the linked docs: [[concepts/open-questions]], [[concepts/input-paths]].
2. Ask the user; write decisions; update [[concepts/open-questions]].

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Asked the user all seven questions; answers and the decisions they led to are in [[concepts/open-questions]]. Spawned TASK-034 and TASK-035.
- 2026-12-14: todo → done. 7 questions answered with the user; wiki updated; follow-ups TASK-034/035
