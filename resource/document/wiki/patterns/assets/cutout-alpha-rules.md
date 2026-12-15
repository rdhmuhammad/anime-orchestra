# Cutout Alpha Rules

**Summary**: All layer PNGs are 32-bit RGBA with straight (unpremultiplied) alpha, soft anti-aliased edges, colour decontamination, and stroke-free rounded overlap caps at joints.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(b) 1, §(e) 1–3
**Last updated**: 2026-12-14

---

## Rules

1. **Format:** RGBA PNG, 8 or 16 bit per channel, **straight alpha** (prevents dark fringes on hair/fabric when compositing or scaling). Full scene resolution, or tightly cropped with an explicit `(x, y)` canvas offset in the manifest.
2. **Soft alpha:** keep 8-bit anti-aliased alpha — no hard binary threshold. Apply a 1–2 px edge-preserving blur on the **alpha channel only**. Inspect at 200% at Gate 2.
3. **Matting:** trimap-free matting (BiRefNet HR-matting, anime-tuned ToonOut) on the cropped subject when segmentation leaves hair strands or background bleed.
4. **Colour decontamination:** un-mix the background colour from semi-transparent edge pixels: `F = (C − (1 − α)·B) / α` with `B` from the clean plate, clamped, for `α` above a small floor.
5. **Articulated parts:** overlapping pieces (`torso`, `upper_arm_l`, `forearm_l`, `hand_l`, …) with **stroke-free rounded overlap caps** so rotations never expose gaps.
6. **Never overwrite** an approved PNG; a redo writes a new version ([[patterns/workspace/project-layout-and-history]]).

## As implemented (TASK-014, 2026-12-14)

`layered_engine/layers/cutout.py`, command `lve cutout <project> <shot> [--model anime|human|general] [--frame N]`.

1. **Mask:** rembg returns the model's soft probability (`only_mask`, `post_process_mask=False`): no threshold, no morphology.
2. **One layer per character:** pixels with alpha at least 0.5 are grouped; pieces closer than 1.5 % of the frame width (hair, a raised hand) stay in one character; pieces under 0.5 % of the frame are specks and dropped. Layers are listed left to right.
3. **Colour first, alpha blur last.** Colour is decontaminated from the model's own alpha, and only then is the alpha channel blurred (sigma 1 px, alpha only). Blurring first grows alpha over pure-background pixels; a model with a hard edge then gets a ghost ring of the old background colour at partial alpha (the test `test_the_ghost_ring...` fails against that ordering).
4. **Decontamination:** `F = (C - (1-a) B) / a` for `0.1 <= a < 0.98`, `B` = the clean plate region if `shots/<id>/layers/bg_plate.png` exists (TASK-015), otherwise a blur of the clearly-background pixels around the subject. Below `a = 0.1` the division amplifies noise (noise of 2 levels becomes 20+ at a = 0.1, 100 at 0.02), so those pixels instead take the nearest subject colour, which also keeps fully transparent pixels from being black when a layer is scaled or shifted.
5. **Output:** `shots/<id>/layers/vNNN/char_NN.png` (BGRA written as straight-alpha RGBA PNG, full frame canvas) and `cutout.json` (model, source frame, decontamination source, timing, bbox and area per character, warnings). History event `layers_cutout`. A redo writes the next version.

**Measured:** CPU prediction about 2 s per 1024x576 frame (acceptance: under a minute). Ground-truth tests (known subject, soft edge, textured background) put edge colour error at under 6 levels with a plate and about a third of the raw contamination with only an estimate; composited over black, white and magenta there is no fringe.

**Model-input match:** `isnet-anime` returns a faint smear on a photograph of people (checked on the real tram clip), so the tool reports "no character found" and names the fix rather than writing an empty result silently. Photographs go through stylizing first ([[concepts/input-paths]], TASK-022) or `--model human` (`u2net_human_seg`, a separate download).

**Second real check (2026-12-14, user-supplied film still, private test only):** a soft, painterly anime film frame (two figures, blurred shading, heavy foliage) with `isnet-anime`: the mask is a faint glow on one figure (0.2 % of the frame at alpha 0.5 or more) and nothing on the other; cropping tight around each figure made it worse (0 %). The model is trained on crisp cel-style illustration with one clear subject, so painted film backgrounds and soft figures are outside what it knows. Consequences: do not close the cutout task on `isnet-anime` alone; the general models (`birefnet-general` / `-lite`, `isnet-general-use`) are the next candidates, and box- or click-prompted segmentation (SAM 2) stays in the plan for Gate 2 refinement. No post-processing was added to rescue a weak mask: a mask the model does not believe in should be reported, not inflated.

**Result with BiRefNet lite (2026-12-14, same film still):** the whole-frame pass cuts the large figure cleanly (7.5 % of the frame, 16 s on CPU); the small distant figure is missed until a box is drawn around her (`--box X Y W H`), then she is cut with hair strands and no fringe. Both figures, shifted 60 px over a flat colour, show no halo. Known gap: the model dropped her lower legs below the skirt (dark foliage behind them), a mask the user fixes with a better box or at Gate 2. **Default model is now `birefnet-general-lite`** (MIT code, weights from the rembg release, checksum verified); `isnet-anime` stays available for crisp cel art, where it is 6x faster. A box makes one character each, cut from its own crop, so overlapping figures are separate layers.

**Cost of boxes (2026-12-15):** every box is its own BiRefNet call (16 to 26 s each on this CPU): a whole-frame pass took 16 s, two boxes together 52 s. The one-minute-per-frame criterion therefore holds for about two characters; more should be cut in separate runs or, later, with a lighter model for the easy ones.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-014-cut-out-characters-with-rembg-soft-alpha|TASK-014]] · Cut out characters with rembg (soft alpha + decontamination) · P1
- [x] [[tasks/task-023-split-characters-into-articulated-parts-with-pivots|TASK-023]] · Split characters into articulated parts with pivots · P2
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/layer-2-cutouts-and-clean-plate]]
- [[patterns/contracts/layers-manifest]]
- [[concepts/failure-modes]]
