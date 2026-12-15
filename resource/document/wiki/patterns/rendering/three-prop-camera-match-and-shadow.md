# Three.js Prop: Camera Match, Ground Lock and Shadow Catcher

**Summary**: How `lve prop` renders a rigid 3D prop headless so that it slides across the picture exactly like a plane at its depth, stands on the ground during a pan, passes behind nearer planes, and casts a soft shadow in the scene's own shadow colour.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(a), §(b) 4, §(e) 6, §(j.1), §(j.2), §(f) Phase 3
**Last updated**: 2026-12-15

---

Code: `layered_engine/render/three_runner.py` (planning, browser session, shadow, composite, CLI `lve prop`), `web/three-prop/` (`index.html`, `prop.js`, vendored Three.js r187 + `GLTFLoader`, MIT, licence file included). 23 tests in `tests/test_three_prop.py`.

## Split of work

Python plans, the page draws. Python turns `timeline.json#camera` and the author's `3d_scene.json` into a **replay table** (per frame: camera position, field of view, roll; per prop: position, yaw, visibility) and hands it to the page; the page builds the scene and returns, per frame, a prop pass (transparent background), a shadow pass (black, alpha = shadow strength) and the browser's own projection of each prop's anchor. Python then tints and softens the shadow, writes `3d_<id>_####.png` and `shadow_<id>_####.png`, and checks the browser against the maths.

## Camera match

The planes of [[patterns/rendering/pinhole-multiplane-projection]] draw `p → s·R·(p − ctr) + ctr − cam·z_ref/z`. The 3D camera is the same pinhole with focal length `f_px` (= frame width), trucked by `cam_x, cam_y`, dollied by `cam_z`, zoomed and rolled about the frame centre; depth `t = z · f_px / z_ref`. A world point therefore moves across the picture exactly as a plane at its depth would: `tests/test_three_prop.py` checks six camera states (truck, tilt, dolly, zoom, roll) against `camera.plane_matrix` to 1e-6 px, and the browser's projection of a prop's anchor against that maths to ≤0.75 px on every rendered frame (measured 0.0000 px).

**Horizon without a lens shift.** The ground is a plane at `camera_height` below the camera; its vanishing line is put on `horizon_y` by *pitching the whole 3D world* by `atan((cy − horizon_y)/f_px)`, not by shifting the lens, so scaling about the frame centre still agrees with the planes under dolly and zoom. `ground_height_for(row, depth_z, …)` finds the camera height that puts a prop's wheels on a chosen image row (checked to 1e-6 px; the starting scene uses it).

**Ground lock** follows: the prop and the ground are the same world, so a prop standing still while `cam_x` runs 0 → 180 shifts by `cam_x · z_ref / z`, measured from the rendered pixels (base centre within 3 px, base row within 1.5 px, shadow centroid within 3–4 px of the same shift). Coordinates in the scene file are world coordinates: prop `x` in px at the reference depth, `z` the depth in plane units; sizes (`height_px`, `scale`) are as the prop looks at its first depth.

## Layering

`composite_frame` renders the planes farther than the prop (`z` greater), then the shadow, then the prop, then the nearer planes (`render_frame(extend_first=False)`, so a foreground set does not repeat its rim). A prop at `z 1.5` is hidden by a fence plane at `0.6` and drawn over a background at `3.0`; test pixels inside the post are the post's colour (within 2 levels).

## Shadow catcher

Three.js `ShadowMaterial` on the ground, one directional light whose shadow window is refitted around the prop each frame (2048 map). The finished shadow is **the scene's own shadow colour** — `sample_shadow_color`: the darkest tenth of the ground band of the clean plate, and if that is almost black, the ground colour pulled towards blue-violet; the scene validator refuses a hand-written colour with every channel under 24 — at `shadow_opacity` (default 0.55), softened by a Gaussian of σ = `blur_radius / 2` px (default 7). Softness is measured as the 10–90 % edge width of the alpha: 1.6 px unblurred, 5.4 px at the default, 10.4 px at 14. The Gaussian is done in Python so Gate 3 can change the softness without re-rendering 3D. Not done: contact hardening (the penumbra is the same width everywhere).

## Browser and GPU

Playwright's bundled Chromium when installed; otherwise any Chromium already on disk (`LVE_CHROMIUM`, the `ms-playwright` cache, system Chrome or Edge). If the page cannot get a WebGL context it relaunches with `--enable-unsafe-swiftshader --use-angle=swiftshader --ignore-gpu-blocklist` (also `lve prop --software`). Pages are served to the browser through request interception (`http://lve.local/…`), so there is no local web server and `.glb` files load from the scene's folder. Measured on this machine's Intel iGPU (ANGLE / Direct3D 11): 49 frames at 480×270, both passes, PNG round trips and the composite preview video, in 6.7 s including the browser start (about 0.14 s a frame); the forced SwiftShader launch also renders and passes its test.

## Not done / unverified

Real `.glb` models (a hand-built cube loads, scaled to `height_px` and set on the ground; no real model, no animation); FX passes (done separately: [[patterns/rendering/shader-fx-petals-glow]], which shares this page's browser session); roll about the frame centre is exact only for the pitched-world camera used here (it is tested); resolutions above the 480p proxy; the Gate 3 sliders; putting the passes into the final compositor and encode.

## Related pages

- [[concepts/layer-3b-3d-props]]
- [[decisions/threejs-instead-of-blender]]
- [[patterns/contracts/timeline-json]]
- [[patterns/rendering/pinhole-multiplane-projection]]
