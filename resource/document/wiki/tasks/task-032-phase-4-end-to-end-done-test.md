---
code: TASK-032
title: Phase 4 end-to-end done test
status: todo
priority: P3
phase: phase-4
depends: [TASK-026, TASK-027, TASK-028, TASK-029, TASK-030, TASK-031]
docs: [concepts/mvp-build-order]
files: []
created: 2026-12-14
updated: 2026-12-14
---

# TASK-032 · Phase 4 end-to-end done test

**Summary**: Render a 30 s multi-shot chunk end to end on the E14 and reuse its assets in a second chunk.

## Acceptance Criteria
- [ ] No out-of-memory on the E14
- [ ] Chunk 2 reuses chunk 1's approved character assets

## Flow
1. Read the linked docs: [[concepts/mvp-build-order]].
2. Measure and record runtime in the wiki.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
