# Part Split and Overlap Caps

**Summary**: How a character cutout is cut into articulated parts from pose landmarks (nearest-bone assignment), and why copying only the fully opaque pixels of a disc around each pivot into both parent and child closes every joint at ±45° without doubling any soft edge.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(b) 1–2, §(e) 1–3; implementation notes 2026-12-15 (TASK-023)
**Last updated**: 2026-12-15

---

## The rig (`layered_engine/rig.py`)

Ten parts: `torso` (root, pivot at the pelvis), `head` (neck), `upper_arm_l/r` (shoulder), `forearm_l/r` (elbow; includes the hand), `thigh_l/r` (hip), `shin_l/r` (knee; includes the foot). Each is a bone from its pivot to its far end. Landmarks come from MediaPipe Pose (indices in `rig.LANDMARKS`); pelvis, neck and head centre are derived. A joint with visibility under 0.5 is unknown and the parts needing it are left out (a bust shot has no legs; their pixels stay with the torso). Without a torso nothing is split. A part's **local angle** is its bone direction minus its parent's, so a bent elbow is one number.

## Cutting (`layers/parts.py`, `lve parts <project> <shot> [--landmarks f.json]`)

Every pixel with alpha above 0 goes to the nearest bone: the torso is the quad shoulders–hips (distance 0 inside), the head bone is extended 0.9 of its length past the ears and counts at 0.6 weight (hair and face are wider than a bone), limbs are plain segment distance. A 5×5 median over the label map removes speckles. Parts under 20 visible pixels are dropped and their children re-parented.

Limitation: pixels of an arm lying in front of the torso belong to the torso (that is all the cutout holds); rotating the arm then does not uncover torso paint behind it. Manual correction of cut lines is the later GUI step.

## Rounded overlap caps

For every joint with a parent: radius `r = 1.5 ×` the child's half thickness near the pivot (distance transform), at least 4 px, at most 0.6 of the child's bone length. Every pixel inside that disc with **alpha exactly 255** is copied into both parent and child.

- Rotate the child about its pivot: the disc turns into itself and the parent's copy stays put, so everything within `r` of the joint stays covered at any angle.
- At rest only opaque pixels are drawn twice (same colour, alpha 1) and every soft-edge pixel belongs to exactly one part: stacking the parts reproduces the cutout (alpha within 1 level in the test). Copying pixels of alpha 250–254 doubled to ~255 and shifted edges by up to 5 levels, hence the exact-255 rule.
- No stroke is drawn; the cap is the character's own paint.

## Output and manifest

`shots/<id>/layers/parts_vNNN/<char>_<part>.png` (full-canvas straight-alpha RGBA, so bounds and hole-mask checks work unchanged) and `parts.json`: canvas, joints in px, `rest_root` (pelvis as a fraction of the frame), per part `pivot_xy`, `parent_id`, `z_rank`, `bounds`, `cap_radius`, `rest_angle_deg`, and the gap test result. `write_parts_manifest` (also run by `lve parts`) writes a new `manifest_vNNN` where the character's single layer is replaced by its parts: ids `char_01_forearm_l`, z-index `z0 + z_rank` (room is left by the 10-step spacing), pivots and parent ids set. It validates against [[patterns/contracts/layers-manifest]] including the hard Gate 2 hole check; the Phase 1 shift test passes on the split manifest.

## Joint gap test (acceptance: no gap at ±45°)

`render/articulated.joint_gap_test`: rotate each part about its pivot by −45° and +45° (children follow), render with the reference renderer and count solid pixels of the cap disc (eroded 2 px from the silhouette) that are no longer covered. Must be **0** everywhere; `lve parts` exits non-zero otherwise. Control: the same split with caps switched off fails with a gap of tens of pixels (`test_without_the_overlap_caps_the_same_test_fails`).

## Verified and not verified

Tested on a synthetic figure with known joints (`tests/test_parts.py`, 11 tests). **Not run on a real cutout with real MediaPipe landmarks**; real clothing, long hair over the shoulders and arms crossing the body will need the manual cut-line correction.

## Related pages

- [[concepts/layer-2-cutouts-and-clean-plate]]
- [[patterns/contracts/layers-manifest]]
- [[patterns/assets/cutout-alpha-rules]]
- [[patterns/motion/pose-to-spline-keyframes]]
- [[patterns/rendering/articulated-render-and-preview]]
