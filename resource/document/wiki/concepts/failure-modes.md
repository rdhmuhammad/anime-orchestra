# Failure Modes & Fixes

**Summary**: Catalogue of 16 failures — six observed in a *5 Centimeters per Second*-style test, ten anticipated by design — each mapped to the structural fix the engine adopts.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(e)
**Last updated**: 2026-12-14

---

## Observed

| # | Failure | Fix | Page |
| :--- | :--- | :--- | :--- |
| 1 | cutouts carry background and hair strands | trimap-free matting (BiRefNet HR-matting / ToonOut) + colour decontamination | [[patterns/assets/cutout-alpha-rules]] |
| 2 | spiky sleeve edge | soft 8-bit alpha, 1–2 px alpha-only blur, inspect at 200% | [[patterns/assets/cutout-alpha-rules]] |
| 3 | rigid whole-sprite rotation looks crude | articulated parts with rounded overlap caps (or weighted mesh) | [[concepts/layer-2-cutouts-and-clean-plate]] |
| 4 | `smoothstep` per key = stop-and-go | C1/C2 splines across the curve | [[decisions/splines-not-smoothstep]] |
| 5 | baked-in body can't move | hard Gate 2 contract: cutout **and** clean plate | [[concepts/layer-2-cutouts-and-clean-plate]] |
| 6 | hard black 3D shadow | soft PCF/VSM catcher tinted to ambient shadow | [[concepts/layer-3b-3d-props]] |

## Anticipated

| # | Failure | Fix | Page |
| :--- | :--- | :--- | :--- |
| 7 | black edge / smeared plate on camera move | camera intent, plate extension, dilated fills, coverage test | [[concepts/multiplane-camera]] |
| 8 | background swims in parallax | 3–5 stepped flat planes + ground card, no displaced mesh | [[patterns/rendering/pinhole-multiplane-projection]] |
| 9 | swinging hair reveals hole | part-level inpaint + swing test | [[concepts/secondary-motion]] |
| 10 | hair jitters / differs between renders | fixed substeps, iterations, float64, seed, `input_hash` | [[patterns/motion/offset-from-rest-verlet]] |
| 11 | hand/eye sprite flicker | hysteresis ≥20% + `min_hold` ≥3 | [[patterns/motion/sprite-swap-hysteresis]] |
| 12 | puppet mouth | 4–6 anime mouths held ≥2 frames | [[patterns/motion/rhubarb-mouth-mapping]] |
| 13 | impact flashes counted as cuts | AdaptiveDetector + `min_scene_len` 12 + HashDetector | [[patterns/intake/shot-detection]] |
| 14 | character drifts between storyboard frames | one storyboard frame per shot + landmark-triggered view keys | [[decisions/one-storyboard-frame-per-shot]] |
| 15 | seam where a long video was split | chunk by whole shots; 12-frame cross-fade | [[decisions/chunk-by-shots]] |
| 16 | out of memory/disk | proxy, piping, ≤720-frame chunks, CPU-class models | [[concepts/hardware-target]] |

## Related pages

- [[concepts/pipeline-overview]]
- [[concepts/approval-gates]]
