---
code: TASK-012
title: Phase 0 done test on a real 2-minute clip
status: in-progress
priority: P1
phase: phase-0
depends: [TASK-011]
docs: [concepts/mvp-build-order, concepts/layer-0-video-intake]
files: [tests/manual/phase0.md]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-012 · Phase 0 done test on a real 2-minute clip

**Summary**: Run intake on a real 2-minute reference clip and confirm the Phase 0 done test; tune thresholds and update the wiki with what was learned.

## Acceptance Criteria
- [ ] Every hard cut found (checked by eye at Gate 0)
- [ ] Big-pan / moving-background shots rejected with a readable reason
- [ ] `queue.json` holds whole shots only
- [ ] Runtime and memory on the E14 recorded in [[concepts/hardware-target]]

## Flow
1. Read the linked docs: [[concepts/mvp-build-order]], [[concepts/layer-0-video-intake]].
2. Needs a clip from the user (anime for private testing or own live-action).

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: First real clip (8.3 s phone video, 1 shot, tram crossing). Intake 7–10 s. Camera check wrongly rejected it (fake zoom/rotation from the tram); fixed, see [[patterns/intake/camera-background-check]]. Still needed: a ~2 min multi-shot clip for cut detection, holds and chunking.
