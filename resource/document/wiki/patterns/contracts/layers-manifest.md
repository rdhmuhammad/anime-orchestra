# Contract: layers_manifest.json

**Summary**: Layer 2 → 3 contract listing every layer image with its type, file, z-order, pivot, parent and bounds, plus v2 fields for depth planes, ground cards, secondary chains and sprite-swap variants.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(b) 2, §(h.4)
**Last updated**: 2026-12-14

---

## Common fields

`id`, `type`, `file`, `z_index`, `pivot_xy` (local rotation origin, px), `parent_id` (skeleton hierarchy), `bounds` (`x, y, w, h`), optional `canvas_offset`.

## Types

| `type` | Extra fields |
| :--- | :--- |
| `background` | — |
| `character_part` | `pivot_xy`, `parent_id` |
| `prop_2d`, `fg_overlay` | — |
| `background_plane` | `depth_z`, `canvas_offset`, `valid_alpha` |
| `ground_card` | `depth_z`, `tilt_deg` |
| `secondary` | `mesh: {kind: rope\|grid, segments}`, `chain: {nodes, stiffness, damping, inertia, max_bend_deg, wind_scale, colliders}` |
| `sprite_swap` | `default`, `variants: {name: {file, feature_vec?}}` |

## Example

```json
[
  { "id": "bg_far", "type": "background_plane", "file": "planes/bg_far.png",
    "depth_z": 60.0, "canvas_offset": [-320, -40], "valid_alpha": "planes/bg_far_valid.png" },
  { "id": "char_a_hair_side_l", "type": "secondary", "parent_id": "char_a_head",
    "file": "char_a/hair_side_l.png", "pivot_xy": [412, 188], "z_index": 31,
    "mesh": { "kind": "rope", "segments": 24 },
    "chain": { "nodes": [[412,188],[408,230],[401,272],[396,315],[394,352]],
               "stiffness": 0.35, "damping": 0.12, "inertia": 0.8, "max_bend_deg": 35, "wind_scale": 0.2, "colliders": [] } },
  { "id": "char_a_mouth", "type": "sprite_swap", "parent_id": "char_a_head", "pivot_xy": [402, 262], "default": "closed",
    "variants": { "closed": { "file": "char_a/mouth/closed.png" }, "mid": { "file": "char_a/mouth/mid.png" } } }
]
```

Backward compatible: a v1 manifest is a valid v2 manifest. Images follow [[patterns/assets/cutout-alpha-rules]].

## As implemented (TASK-016, 2026-12-15)

Validator: `contracts.validate_layers_manifest(manifest, base_dir=None)`; writer and checker: `layered_engine/layers/manifest.py`, commands `lve manifest <project> <shot> [--only ...]` and `lve manifest-check <file>`.

- **Shape:** a bare JSON list of layers. Ids are lowercase with digits and underscores, unique. Unknown extra fields are allowed, so newer writers do not break older readers; a v1 manifest (only `background`, `character_part`, `prop_2d`, `fg_overlay`) is valid unchanged.
- **Required per type:** every layer has `id`, `type` and a relative `file` (sprite swaps name files per variant instead). `z_index` (integer) for character parts, props, overlays, secondary chains and sprite swaps; `pivot_xy` for parts, secondaries and sprite swaps; `parent_id` must name a layer and never loop (secondary and sprite swap require one). `background_plane`: `depth_z` above 0 and `canvas_offset`. `ground_card`: `depth_z`, `tilt_deg`. `secondary`: `mesh {kind rope|grid, segments >= 1}` and `chain` (at least two nodes, stiffness, damping and inertia in 0..1, `max_bend_deg` in (0, 180], `wind_scale >= 0`, `colliders` list). `sprite_swap`: `variants` with files, and `default` one of them. `bounds` is `[x, y, w, h]` with positive size. At least one background layer is required.
- **File checks** (when the manifest's folder is given): each file exists, is a PNG and is readable; movable layers are RGBA (straight alpha); `bounds` fit inside the image (allowing for `canvas_offset`); paths are relative (no drive letter, no leading slash).
- **Hard Gate 2 check (failure 5):** if `hole_mask.png` sits next to the background file, every visible pixel (alpha above 5) of every character part and 2D prop must lie inside it, otherwise the character would stay baked into the plate and the check names the layer and the pixel count. A manifest without that mask file skips the check (hand-made v1 manifests), the builder always writes one.
- **Phase 1 builder:** one `background` (newest clean plate, bounds the whole canvas) plus one root `character_part` per cutout, `z_index` 10, 20, ... (room to slot parts in between), `pivot_xy` at the feet (bbox bottom centre), `bounds` the visible bbox. It refuses when the plate was made from other cutouts than the ones used, or when a chosen character was not removed by the plate (`lve plate --only`), and writes nothing in that case. Output: `shots/<id>/layers/manifest_vNNN/layers_manifest.json`, paths relative to that folder (`../v001/char_01.png`, `../plate_v001/bg_plate.png`); a redo writes the next version; history event `layers_manifest`.
- **Real clip:** the tram shot's default manifest is refused because the whole-frame cutout also caught a traffic mirror that the `--only char_01` plate leaves in; with `--only char_01` it validates.

## Articulated parts (TASK-023, 2026-12-15)

`lve parts` writes a manifest where one character becomes up to ten `character_part` entries (`<char>_torso` root with `parent_id: null`, `head`, `upper_arm_l/r`, `forearm_l/r`, `thigh_l/r`, `shin_l/r` each parented to the part above), `pivot_xy` at the joint, `z_index` = the character's z + a rank so parts slot into the 10-step spacing, full-canvas PNGs from `parts_vNNN/`. See [[patterns/assets/part-split-and-overlap-caps]].


## Library characters (TASK-032, 2026-12-15)

A `character_part` may carry `library: {name, version, sha256, placement, source}` (written by `library.reuse`): its image is a published library character, stored next to the manifest. Two rules differ for such a layer: Gate 2's "comes from the newest cutouts" staleness check skips it, and the hard "every visible pixel lies inside the plate's hole" contract does not apply (the art is not this shot's silhouette; the shot's own cutout still has to be removed from the plate, which `build_manifest` enforces). See [[patterns/workspace/character-library]].

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-016-write-and-validate-layers-manifest-json|TASK-016]] · Write and validate layers_manifest.json · P1
- [x] [[tasks/task-023-split-characters-into-articulated-parts-with-pivots|TASK-023]] · Split characters into articulated parts with pivots · P2
<!-- llm-wiki:tasks:end -->

## Related pages

- [[patterns/workspace/character-library]]
- [[concepts/layer-2-cutouts-and-clean-plate]]
- [[concepts/secondary-motion]]
- [[patterns/motion/sprite-swap-hysteresis]]
- [[patterns/contracts/motion-json]]
- [[patterns/assets/part-split-and-overlap-caps]]
