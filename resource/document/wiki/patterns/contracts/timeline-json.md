# Contract: timeline.json, scene_spec.json, 3d_scene.json, fx_scene.json

**Summary**: The master timeline that binds tracks, audio and the single shared camera; the Layer 1 scene spec with camera intent; the 3D scene file and the FX scene file, which read the same camera track.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(b) 4–5, §(h.4)
**Last updated**: 2026-12-15

---

## `scene_spec.json` (Layer 1 → 2)

Resolution, aspect, focal/horizon estimate, and:

```json
{ "camera_intent": { "move": "truck", "max_offset_px": [240, 0], "max_scale": 1.0 } }
```

## `timeline.json`

`width`, `height`, `fps`, `total_frames`, ordered `tracks` (`z_index`, `blend_mode`, `opacity`, `shader_uniforms`), `audio` tracks, `render_range` (partial previews), and one camera:

```json
{ "camera": { "projection": "pinhole", "f": 1.0, "move": "truck", "interpolation": "catmull-rom",
    "keys": [ {"f": 0, "cam_x": 0, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0},
              {"f": 96, "cam_x": 180, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0} ],
    "envelope_ref": "scene_spec.json#camera_intent" } }
```

Gate 3 may retime keys only inside the envelope; leaving it re-runs Layer 2d.

Written by `lve camera-test` (TASK-021) to `shots/<id>/timeline.json`: keys are shot-relative frames, `cam_x/cam_y` in px relative to frame 0, `tracks` = the depth planes far to near (`z_index`, `depth_z`), plus `z_ref` (the plane that follows the camera 1:1). `camera.envelope` is also stored inline (`move`, `max_offset_px` = x range, `max_offset_y_px`, `max_scale`) next to `envelope_ref`. See [[patterns/rendering/pinhole-multiplane-projection]].

## As implemented: `scene_spec.json` (TASK-030, 2026-12-15)

Written by Gate 1 approval to `shots/<id>/look/locked_vNNN/scene_spec.json` (one per approval, never rewritten; `gate1.latest_scene_spec` reads the newest): `version`, `shot`, `width`, `height`, `aspect`, `focal_px` (= width), `horizon_y` (null: no estimator), `camera_intent` and `first_frame` {file, sha256, candidate, source_file}. `camera_intent` is `{"move": "hold"|"truck", "max_offset_px": [x, y], "max_scale": 1.0–1.02}` in pixels of the locked frame, magnitudes (the example above uses 240; the real limit is 10 % of the frame); a hold needs `[0, 0]`. Validators: `contracts.validate_camera_intent`, `validate_scene_spec`. Gate 3 reads it as the camera's envelope, scaled to the timeline's pixels, and falls back to the inline `camera.envelope` only when no scene spec exists. Gate 3 tweaks (z-index, camera retime…) are not written here: [[patterns/gates/gates-1-3-checks-and-versions]].

## `3d_scene.json`

Model ref (`.glb`/`.gltf`), camera match (`fov_deg`, `camera_pos`, `look_at`, `horizon_y`), shadow catcher (ground transform, `shadow_color` sampled from scene shadows, `blur_radius`/PCF softness), and `"camera_track": "timeline.json#camera"`.

## As implemented: `3d_scene.json` (TASK-028, 2026-12-15)

Authored per shot at `shots/<id>/3d_scene.json` (`lve prop <project> <shot> --example` writes a starting file for the shot's frame size and `z_ref`); validator `contracts.validate_3d_scene`. The rendered copy next to the frames (`props/render_vNNN/3d_scene.json`) has the derived camera match and the sampled shadow colour filled in.

```json
{ "version": 1, "camera_track": "timeline.json#camera",
  "camera_match": { "horizon_y": 113.4, "camera_height": 146.82 },
  "ground": { "shadow_color": "auto", "shadow_opacity": 0.55, "blur_radius": 7.0 },
  "light": { "ambient": {"color": [150,160,190], "intensity": 1.1},
             "key": {"color": [255,240,220], "intensity": 1.6, "direction": [-0.55, 1.0, 0.35]} },
  "props": [ { "id": "train", "model": {"kind": "procedural", "name": "train"} /* or {"kind": "glb", "file": "x.glb"} */,
               "height_px": 54.0, "path": { "interpolation": "catmull-rom",
                 "keys": [ {"f": 0, "x": -432, "z": 1.5, "yaw_deg": 0}, {"f": 95, "x": 432, "z": 1.5, "yaw_deg": 0} ] } } ] }
```

`horizon_y` is an image row, `camera_height` is px at the reference depth above the ground (`ground_height_for` computes it from "wheels on row R at depth z"), prop `x` is px at the reference depth, `z` is depth in plane units, `height_px`/`scale` are sizes as the prop looks at its first depth, a prop is invisible outside its first and last key. `shadow_color` is `"auto"` (sampled from the clean plate) or `[r, g, b]` with some channel of 24 or more. The wiki's `fov_deg`, `camera_pos`, `look_at` are derived (`f_px` = frame width, camera at the origin looking down −z) and written to the rendered copy; the camera itself is always read from `timeline.json#camera`, never copied.

## As implemented: `fx_scene.json` (TASK-029, 2026-12-15)

Authored per shot at `shots/<id>/fx_scene.json` (`lve fx <project> <shot> --example` writes a starting file); validator `contracts.validate_fx_scene`. It reads the same camera as everything else, so `camera_track` must be `"timeline.json#camera"`. The rendered copy (`fx/render_vNNN/fx_scene.json`) records the seed that was used (`--seed` overrides it).

```json
{ "version": 1, "seed": 2024, "camera_track": "timeline.json#camera",
  "layers": [
    { "id": "petals", "kind": "petals", "count": 70, "depth_z": [0.7, 2.2],
      "size_px": [11, 20], "fall_px_s": [26, 52], "sway_px": [10, 26], "wind_px_s": -14,
      "opacity": 0.92, "flutter": 1.0, "palette": [[255,208,222], [250,182,204]] },
    { "id": "lamp_glow", "kind": "glow",
      "lights": [ { "x": 345.6, "y": 121.5, "depth_z": 1.5, "radius_px": 37.8,
                    "color": [255, 214, 140], "intensity": 0.85, "flicker": 0.12 } ] } ] }
```

`count` is petals on screen (1–400), `depth_z` a depth or `[nearest, farthest]` in plane units (above 0); `size_px`, `fall_px_s`, `sway_px`, `wind_px_s` are as they look at the reference depth and scale by `z_ref / z`; `flutter` 0..1 (0: petals hold one pose); up to 6 palette colours. Lights (1–16) sit at `x, y` px on their plane (plane = frame-0 pixel coordinates) at `depth_z`; `radius_px` is as seen at rest, `intensity` 0–1.5, `flicker` 0–0.6. A layer may set its own `seed`, otherwise it gets `crc32("<seed>/<id>")`. Output: `fx_<id>_####.png`, straight alpha, plus `report.json` with a pixel digest per layer. See [[patterns/rendering/shader-fx-petals-glow]].

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-021-camera-track-projection-and-coverage-test-phase|TASK-021]] · Camera track, projection and coverage test (Phase 1b done test) · P2
- [x] [[tasks/task-028-three-js-prop-with-soft-shadow-catcher|TASK-028]] · Three.js prop with soft shadow catcher (headless) · P3
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/layer-4-composite-and-encode]]
- [[patterns/rendering/pinhole-multiplane-projection]]
- [[concepts/layer-3b-3d-props]]
- [[concepts/layer-3c-procedural-fx]]
- [[patterns/rendering/shader-fx-petals-glow]]
- [[concepts/layer-1-look-lock]]
- [[patterns/gates/gates-1-3-checks-and-versions]]
