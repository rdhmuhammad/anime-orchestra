---
code: TASK-031
title: Per-chunk FFmpeg encode and final join
status: todo
priority: P3
phase: phase-4
depends: [TASK-025, TASK-021]
docs: [concepts/layer-4-composite-and-encode, patterns/intake/chunk-planner]
files: [layered_engine/render/encode.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-031 · Per-chunk FFmpeg encode and final join

**Summary**: Pipe composited frames into FFmpeg per chunk and join chunks with cross-faded overlaps.

## Acceptance Criteria
- [ ] No per-layer PNG sequences on disk
- [ ] Split shots join with a 12-frame cross-fade

## Flow
1. Read the linked docs: [[concepts/layer-4-composite-and-encode]], [[patterns/intake/chunk-planner]].
2. FFmpeg rawvideo stdin.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
