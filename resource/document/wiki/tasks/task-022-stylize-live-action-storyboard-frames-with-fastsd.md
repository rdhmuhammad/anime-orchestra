---
code: TASK-022
title: Stylize live-action storyboard frames with FastSD CPU
status: done
priority: P2
phase: phase-2
depends: [TASK-010]
docs: [concepts/layer-1-look-lock, concepts/input-paths]
files: [layered_engine/look/stylize.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-022 · Stylize live-action storyboard frames with FastSD CPU

**Summary**: Turn a live-action storyboard frame into an anime-style frame with img2img + ControlNet LineArt on CPU.

## Acceptance Criteria
- [ ] One 768 px frame stylized on the E14 in a few minutes at most
- [ ] Checkpoint license recorded

## Flow
1. Read the linked docs: [[concepts/layer-1-look-lock]], [[concepts/input-paths]].
2. FastSD CPU (OpenVINO, LCM-LoRA).

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implemented; real FastSD CPU run pending
- 2026-12-15: in-progress → done. Real run on the tram clip frame: 768x432 stylized in 117 s on CPU with FastSD CPU (LCM-LoRA + ControlNet LineArt), under the 300 s budget; checkpoints and licences (OpenRAIL family) recorded in stylize.json; 8 plumbing tests pass. Judged by eye on one frame; OpenRAIL vs free-local-only-stack is open for the user.
