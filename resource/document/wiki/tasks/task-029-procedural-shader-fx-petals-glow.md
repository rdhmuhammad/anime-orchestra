---
code: TASK-029
title: Procedural shader FX (petals, glow)
status: done
priority: P3
phase: phase-4
depends: [TASK-021]
docs: [concepts/layer-3c-procedural-fx]
files: [web/fx/]
created: 2026-12-14
updated: 2026-12-15
---

# TASK-029 · Procedural shader FX (petals, glow)

**Summary**: GLSL petals and light passes with depth_z parallax.

## Acceptance Criteria
- [ ] FX pass renders deterministically from a seed

## Flow
1. Read the linked docs: [[concepts/layer-3c-procedural-fx]].
2. PixiJS/Three.js shaders.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-15: todo → in-progress. implementing web/fx/ + render/fx_runner.py
- 2026-12-15: in-progress → done. tests/test_fx.py 28 passed in real headless Chromium + WebGL2 (full suite 379 passed, 1 skipped): same seed gives identical pixels in fresh browsers and reverse frame order, frame 30 alone equals frame 30 in a run, different seed differs, report digests follow the seed; petals match camera.plane_matrix for truck/tilt/zoom/dolly/roll (mean error <1.2%), pan parallax -cam_x*z_ref/z within 0.6 px at depths 0.8/1/3, glow centre within 0.005 px of the projection. GPU vs SwiftShader not bit-identical (~0.3% pixels differ >8 levels). Synthetic pan and gradient backdrop only; ripples, rim light, additive light and compositor/encode hook-up not built.
