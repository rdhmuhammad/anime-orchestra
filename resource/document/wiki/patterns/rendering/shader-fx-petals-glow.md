# Shader FX: Seeded Petals and Lamp Glow

**Summary**: How `lve fx` renders falling petals and lamp glow as transparent per-layer passes in headless WebGL2, deterministically from a seed, with every petal and light placed on a `depth_z` plane and projected by the same camera formula as the planes and the 3D props.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(a) 3c, §(d), §(e) 6, §(f) Phase 4
**Last updated**: 2026-12-15

---

Code: `layered_engine/render/fx_runner.py` (planning, measuring, composite, CLI `lve fx`), `web/fx/` (`index.html`, `fx.js`: plain WebGL2, no library, nothing vendored). 28 tests in `tests/test_fx.py`. The browser session is `three_runner.Session` (it now takes a `page`, and its request router serves `/fx/` as well as `/three-prop/`), so the Chromium / SwiftShader fallback behaves as for props ([[patterns/rendering/three-prop-camera-match-and-shadow]]).

## Split of work

Python plans, the page draws, as for props. `fx_scene.json` (a seed and layers, see [[patterns/contracts/timeline-json]]) plus the shot's `timeline.json` become a spec: the camera state per frame, and per layer either the petal parameters (below) or, for glow, a per-frame table of lights already projected to the screen. The page returns one PNG per layer per frame; Python writes `fx_<id>_####.png` (straight alpha, shot frame size) and `report.json`.

## Determinism (the acceptance test)

Nothing in the page reads a clock or `Math.random`. A **petal is stateless**: its place at time `t = frame / fps` is a closed-form function of `(layer seed, petal id, t)`, evaluated in the vertex shader from an integer PCG hash (`uint` maths, so the random numbers cannot differ between GPUs). Hence frame 30 rendered alone is bit-identical to frame 30 in a 0..30 run, and the same seed in a fresh browser, in the opposite frame order, gives identical pixels (`verify_deterministic`, `lve fx --verify`, both tested). Glow has no randomness in the page: the lamp flicker is value noise planned in Python from `numpy.random.default_rng([layer_seed, light])`.

Seeds: one scene `seed`; each layer's seed is `crc32("<seed>/<layer id>")` unless the layer sets its own, so adding a layer never reshuffles another. `lve fx --seed N` overrides the scene's; the rendered copy of `fx_scene.json` records the seed that was used. `report.json` holds a SHA-256 of every layer's pixels (frame order) per run, so two runs are compared by digest.

**Not guaranteed:** the same pixels on a different renderer. On this machine the Intel iGPU (ANGLE / Direct3D 11) and the forced SwiftShader launch agree to within sub-pixel edge placement: 2.2–2.5 % of petal-layer pixels differ at all and about 0.3 % by more than 8 levels (a few edge pixels flip fully), the glow layer differs by at most 51 levels on about 0.01 % of pixels. Pick one renderer per project if bitwise reproducibility across machines matters.

## Petals

Instanced quads (4 vertices each, `gl_InstanceID`); the shader turns the id into a petal:

- **Depth.** Petal *i* of *n* has `z = lerp(farthest, nearest, (i + jitter)/n)`, so drawing in id order is far-to-near and alpha blending (premultiplied over) needs no sort. Apparent size, fall speed, wind and sway scale by `z_ref / z`: a petal twice as deep is half the size and half the speed.
- **Motion.** `y = y0 + fall·t` and `x = x0 + wind·t + sway·sin(2π·f·t + φ)`, both wrapped (`mod`) inside a region, plus a slow spin and a flip (`cos` scales the petal's width, so it is sometimes edge-on, and shades it). `flutter` 0..1 scales the spin and flip; 0 keeps every petal in one pose.
- **Region and count.** The region is where the frame lands on the layer's planes, over every frame of the camera track at both ends of the depth range, plus a margin of one petal and one sway. `count` is petals on screen; the number drawn is `count × region area / frame area`. A pan that would need more than 1600 petals to hold `count` is refused with a readable error; the contract caps `count` at 400 (modest, because the iGPU is for inference: [[concepts/hardware-target]]).
- **Look.** A teardrop with a notch at the tip, anti-aliased with `fwidth`, a small palette (1–6 colours) with ±10 % per-petal brightness, paler towards the tip.

## Camera match (parallax)

The vertex shader carries its own copy of `camera.plane_matrix` with a zero plane offset: `scale = zoom·z/(z − cam_z)`, `shift = cam·zoom·z_ref/(z − cam_z)`, roll about the frame centre. Checked in the browser against the original:

- With `flutter` 0 and no fall, wind or sway a layer is a fixed set of cards on one plane, so any frame must equal frame 0 warped by `M_k · M_0⁻¹`. Mean absolute error inside the overlap stayed under 1.2 % of full scale for **truck+tilt, zoom, dolly, roll and a combination**, and about 3× or more below the error of ignoring the move.
- Phase correlation of two frames of a panning static layer: shift = `−Δcam_x · z_ref / z` within 0.6 px at depths 0.8, 1.0 and 3.0.
- Falling: shift = `fall · z_ref/z · Δt` within 0.6 px at depths 1 and 2.

Glow lights are projected in Python with `plane_matrix` itself (also the radius, times the plane's scale). The drawn glow's alpha-weighted centre was measured against that projection over a truck + tilt + zoom + roll + dolly track: at most **0.005 px** (limit 0.75 px, part of the report's `passed`). A near lamp slides `cam / z` px, tested at depths 0.8 and 3.0.

## Glow

A full-screen fragment pass over up to 16 lights: a soft Gaussian halo (`exp(−2.4 d²)`, `d` in radii) plus a hot core (`exp(−30 d²)`) whose colour goes towards white, strength `intensity × (1 + flicker × noise)`. It is a **light-coloured veil** (colour with alpha = strength), composited with the ordinary "over", not an additive pass: that keeps every FX pass compositable the same way and the PNG self-contained, but it lightens the plate towards the lamp colour instead of adding light on top of it, so very bright plates look slightly washed rather than blown out. Measured: core alpha ≥ 235 and near white, half a radius out ≈ 80/255, one radius out ≈ 13/255, nothing past three radii.

## Layering and preview

`composite_passes(planes, cam, size, z_ref, [(pass, depth_z), …])` lays each pass between the planes: planes farther than its depth below it, nearer ones above it; the farthest plane is the backdrop. A petal layer is placed as **one sheet at its nearest depth** and a glow at its nearest light, so a layer whose petals should be both behind and in front of a plane has to be two layers. `lve fx` writes a `preview.mp4` of the planes with the passes when the shot has planes. Measured on this machine (iGPU, 480×270): 49 frames × 2 layers (70 petals on screen, 192 drawn, plus one lamp), PNG round trips included, in 4.3 s including the browser start.

## Not done / unverified

Rim light and water ripples (named in the concept page, not built: only petals and glow); glow reading the clean plate or a depth mask (it ignores what is in front of the lamp, so a nearer plane covering a lamp is handled only by layering the pass behind that plane); additive light; petals that collide with or land on the ground; resolutions above the 480p proxy; putting the passes into the final compositor and encode ([[concepts/layer-4-composite-and-encode]]) and the Gate 3 controls; real footage. Only the synthetic pan and a gradient/solid backdrop were looked at.

## Related pages

- [[concepts/layer-3c-procedural-fx]]
- [[patterns/contracts/timeline-json]]
- [[patterns/rendering/pinhole-multiplane-projection]]
- [[patterns/rendering/three-prop-camera-match-and-shadow]]
- [[concepts/multiplane-camera]]
