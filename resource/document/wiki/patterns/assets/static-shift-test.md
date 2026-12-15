# Static Shift Test (Phase 1 done test)

**Summary**: How "shift the character 100 px over the clean plate with zero halo and zero leftover pixels" is measured on real footage without ground truth: a leftover detector with a local background reference, a halo detector based on edge lean toward the old background, and the controls that prove both can fail.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(f) Phase 1; implementation notes 2026-12-15 (TASK-017)
**Last updated**: 2026-12-15

---

## What runs (`layered_engine/render/static_shift.py`, `lve shift-test <project> <shot>`)

The shot's newest layers manifest is validated first ([[patterns/contracts/layers-manifest]]), then each `character_part` / `prop_2d` is shifted alone (others stay put) by every shift (default -100,0 and +100,0; `--shift DX DY` repeatable) and composited over the plate with plain straight-alpha numpy `over`, in whole pixels so a shift is an exact translation. Output `shots/<id>/layers/shift_test_vNNN/`: `report.json`, the full composite and a 200 % crop per case (left: where the character was, leftovers marked red; right: where it is now, strongly leaning edge pixels marked red). History event `layers_shift_test`. Exit status is a failure when any case fails.

## Leftover

A pixel in the character's old footprint (alpha above 5, plus 5 px beyond) that the shifted character and other layers do not cover and that
1. is within Lab distance 14 of a colour of the character's own solid pixels, and
2. is more than 14 away from every colour of the plate's *nearby* ring (8 to 40 px beyond the footprint), taken per 24 px tile from ring pixels within 64 px.
Connected groups under 8 px are noise. The count must be **0**.

Why local: a global reference around a big footprint holds every colour of the neighbourhood, so a pasted-back remnant looked like "background somewhere" (first version missed a half-figure pasted into the plate). The ring is also not reduced by the covered area: the plate is valid background everywhere, and removing the shifted character's footprint from the reference made the yellow crossing stripe next to a blonde-haired girl look like a remnant (500+ false pixels).

## Halo

For each edge pixel (alpha about 0.05 to 0.95): `lean` = projection of (edge colour minus the nearest solid character colour) onto (plate colour at that spot minus the same character colour), in Lab. Clean decontaminated edges lean about 0.1; a layer cut straight from the photo about 0.6. Only edge pixels where character and background differ by at least 50 Lab count (otherwise no fringe can show). Single pixels are noisy (hair strands overshoot to 1 or more), so the gate is the **median lean at most 0.30** over those pixels (nothing to judge if fewer than 30). Pixels leaning above 0.6 are marked in the crops.

Dead end: a per-pixel "colour foreign to every character colour" test and a per-pixel share limit both failed (hair has shades covering any grey-blond mix; shares of 22 to 38 % in clean layers). The median separates cleanly on the real tram layer: estimated-background cut 0.14, plate-decontaminated 0.10, straight-from-photo 0.64.

## Controls (tests/test_static_shift.py)

Ground-truth figure on a textured background: good assets pass at both shifts; a plate holding half the figure fails (leftover over 300 px); a layer cut straight from the photo fails (median lean above 0.30); a remnant hidden under the shifted figure is not counted (only what shows counts); a clean plate texture merely resembling clothing elsewhere is not a remnant; a figure the colour of its background cannot have a halo. Mutation checks: with the leftover gate blinded four tests fail, with the halo gate blinded one fails. On the real tram shot, a half-girl pasted into the plate gives 584 and 7716 leftover px, the same plate unspoiled gives 0.

## Results (2026-12-15)

- **Tram clip** (char_01 only, plate without it): leftover 0, edge lean 0.14 at -100 and +100.
- **Anime film still** (man and girl, whole Phase 1 chain by CLI): leftover 0, lean 0.08 / 0.09, passed. Shift costs about 0.5 to 1.4 s.
- Looking at the 200 % crops: the old spot shows reconstructed street and railway signal, no ghost of the figure.

## What the test does not measure

- **Plate smoothness.** LaMa smooths large holes: behind the man on the film still there is a pale, hazy block with a faint rectangular edge. It is plausible, not a leftover, and the test passes it. A visible-seam metric would be a separate check (or a plate stitched from other frames, [[decisions/stitch-pan-plate-from-source]]).
- **Stray cutout bits.** A box cutout can include semi-transparent fragments of nearby objects (parts of the crossing signal); they show up as red marks in the halo crop. Gate 2 mask editing cleans these.
- "Zero halo" is operationalised as median lean at most 0.30 plus the 200 % visual check; "zero leftover" as zero connected defects of 8 px or more.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-017-static-shift-test-phase-1-done-test|TASK-017]] · Static shift test (Phase 1 done test) · P1
<!-- llm-wiki:tasks:end -->

## Related pages
- [[concepts/mvp-build-order]]
- [[concepts/layer-2-cutouts-and-clean-plate]]
- [[patterns/assets/clean-plate-inpainting]]
- [[patterns/assets/cutout-alpha-rules]]
