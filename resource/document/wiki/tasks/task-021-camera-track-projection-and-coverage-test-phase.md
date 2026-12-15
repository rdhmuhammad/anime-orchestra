---
code: TASK-021
title: Camera track, projection and coverage test (Phase 1b done test)
status: done
priority: P2
phase: phase-1b
depends: [TASK-020]
docs: [patterns/rendering/pinhole-multiplane-projection, patterns/contracts/timeline-json]
files: [layered_engine/render/camera.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-021 · Camera track, projection and coverage test (Phase 1b done test)

**Summary**: Implement the pinhole projection and the automatic coverage test, and re-render the pan from the camera track.

## Acceptance Criteria
- [ ] Coverage test returns zero failing frames
- [ ] Re-rendered pan matches the source framing within a few px

## Flow
1. Read the linked docs: [[patterns/rendering/pinhole-multiplane-projection]], [[patterns/contracts/timeline-json]].
2. timeline.json camera keys with Catmull-Rom.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing render/camera.py
- 2026-12-15: in-progress → done. 228 tests passed (8 new in tests/test_camera.py). render/camera.py: measured camera path -> Catmull-Rom keys (<=0.25 px), pinhole projection (ref plane 1:1 with path, others slide cam*z_ref/z), coverage test over all frames (zero failing on synthetic pan with 3 planes and with pan plate alone), flat re-render vs source by phase correlation max 0.9 px; writes shots/<id>/timeline.json; CLI lve camera-test. Only synthetic pan + fake depth ramp run, real footage/real depth planes unverified.
