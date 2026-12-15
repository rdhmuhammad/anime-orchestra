# Articulated Render and Preview (Phase 2 done test)

**Summary**: The reference renderer and browser preview that drive character parts from spline keyframes at 24 fps, the checks that stand in for "no stop-and-go and no joint gaps", and where the implementation deviates from the plan (Canvas 2D, not PixiJS).
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(f) Phase 2, §(h.3); implementation notes 2026-12-15 (TASK-025)
**Last updated**: 2026-12-15

---

## Kinematics (`layered_engine/render/articulated.py`)

`A_part = A_parent · Rot(pivot, delta)`; the root also takes the translation. `delta` = the channel's value at the frame minus the part's `rest_angle_deg` (from `parts.json`), wrapped to ±180. The translation is `(root(t) − rest_root) · frame size`. A positive angle turns the way `atan2(dy, dx)` grows. Parts are warped **premultiplied** with bilinear sampling and stacked back to front (`rig.Z_ORDER`) with straight-alpha over; an identity transform skips the warp so rest frames are exact.

## `lve rig-preview <project> <shot>`

Writes `shots/<id>/preview/rig_vNNN/`: `preview.mp4` (24 fps over the newest clean plate; FFmpeg pipe, OpenCV fallback), `report.json`, and the browser preview (`index.html`, `rig.js`, `data.js`, `assets/`). History event `render_rig_preview`. It refuses an invalid motion file or motion for another character, and exits non-zero when a check fails.

## Checks (acceptance: smooth, no stop-and-go, no joint gaps)

- **Smoothness:** per channel, velocity jump at every interior key (< 0.01 per frame) and *stalled keys*: a key the movement passes through (neighbouring segments move the same way, at least 0.15°/frame) whose velocity is under 10 % of its neighbours'. Turning points may stop. Control: a spline with zero tangents at a mid-run key is flagged.
- **Joint gaps per frame:** for every joint, the solid pixels of the inner 70 % of the cap disc, carried by the parent's transform, must still be solid in the rendered frame (the outer rim is blurred by bilinear sampling). Together with the ±45° test of [[patterns/assets/part-split-and-overlap-caps]].
- **Rest:** with a motion whose frame 0 is the rest pose, frame 0 reproduces the cutout over the plate (under 0.2 % of pixels off by more than 30 levels).

## Browser preview (`web/preview/`)

Plain HTML + **Canvas 2D**, no dependency, opens from disk (`data.js` holds the keyframes, images load by relative path). It re-implements the same spline and matrix maths; `tests/test_rig_preview.py` runs `rig.js` under Node and compares every part's matrix with the Python renderer at five frames (tolerance 1e-6). Fixed 24 fps time step (frames are skipped, speed never changes), scrub, pause, 0.5×/0.25×, joint markers.

**Deviation:** the task note said PixiJS. Canvas 2D does what the preview needs (stacked affine-transformed sprites) with no ~0.5 MB library, no download and no licence to record; PixiJS becomes worth it with blend modes, filters or the Layer 3c shaders. The data contract (`data.js`) does not depend on the choice. The template files are found relative to the repository (`web/preview`), so this works from a source checkout, not from an installed wheel.

## Verified and not verified

Synthetic figure, synthetic landmarks and a 72-frame preview video (`tests/test_rig_preview.py`). **Not viewed in a real browser and not run on real footage.** The Phase 2 done test as written (a smooth walk or gesture from a real clip with no visible joint gaps) still needs a person to look at it.

## Related pages

- [[concepts/layer-3a-motion-extraction]]
- [[concepts/layer-4-composite-and-encode]]
- [[patterns/motion/pose-to-spline-keyframes]]
- [[patterns/assets/part-split-and-overlap-caps]]
