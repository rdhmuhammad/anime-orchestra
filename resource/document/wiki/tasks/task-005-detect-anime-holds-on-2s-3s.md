---
code: TASK-005
title: Detect anime holds (on 2s/3s)
status: done
priority: P2
phase: phase-0
depends: [TASK-004]
docs: [patterns/intake/hold-detection]
files: [layered_engine/intake/holds.py, tests/test_holds.py]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-005 · Detect anime holds (on 2s/3s)

**Summary**: Mark each proxy frame that repeats an earlier drawing with `hold_of`, and summarize each shot as on_1s / on_2s / on_3s / mixed.

## Acceptance Criteria
- [x] `intake/holds.json` holds a `hold_of` array with one entry per proxy frame
- [x] On the synthetic on-2s shot ≥ 95% of frames are classified correctly, and the shot is summarized `on_2s`
- [x] Compression noise alone does not count as a new drawing (threshold documented in the wiki page)

## Flow
1. Read the linked docs: [[patterns/intake/hold-detection]].
2. Mean absolute difference to the last distinct frame on downscaled grayscale; threshold tuned on the synthetic clip.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. `layered_engine/intake/holds.py`; synthetic on-2s shot labelled `on_2s`, on-1s shots `on_1s`; added `still` label. Tests: tests/test_holds.py.
- 2026-12-14: in-progress → done. pytest 60 passed
