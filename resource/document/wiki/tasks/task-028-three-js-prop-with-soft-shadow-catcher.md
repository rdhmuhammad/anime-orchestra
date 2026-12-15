---
code: TASK-028
title: Three.js prop with soft shadow catcher (headless)
status: done
priority: P3
phase: phase-3
depends: [TASK-021]
docs: [concepts/layer-3b-3d-props, decisions/threejs-instead-of-blender, patterns/contracts/timeline-json]
files: [web/three-prop/, layered_engine/render/three_runner.py]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-028 · Three.js prop with soft shadow catcher (headless)

**Summary**: Render a rigid prop along a path with the shared camera and a tinted soft shadow, headless via Playwright.

## Acceptance Criteria
- [ ] Prop passes behind foreground with a soft colour-matched shadow and stays locked to the ground during the pan

## Flow
1. Read the linked docs: [[concepts/layer-3b-3d-props]], [[decisions/threejs-instead-of-blender]], [[patterns/contracts/timeline-json]].
2. Playwright + Chromium; SwiftShader flag fallback.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing
- 2026-12-15: in-progress → done. tests/test_three_prop.py 23 passed in real headless Chromium + Three.js: 3D camera equals camera.plane_matrix to 1e-6 px for truck/tilt/dolly/zoom/roll, browser projection within 0.0 px of it, standing prop shifts by cam_x*z_ref/z while camera pans 180 px (base within 3 px, row within 1.5), prop hidden by a nearer plane and drawn over a farther one, shadow soft (5.4 px edge, 1.6 unblurred) and plate-coloured (never black), glb cube loads and sits on the ground, SwiftShader flag works. Intel iGPU, 49 frames with preview in 6.7 s. Only built-in boxes and a hand-built cube; no real model/FX.
