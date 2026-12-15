# Camera & Background Check (Gate 0 rejection rules)

**Summary**: Per shot, estimate global camera motion of the masked background and the residual background change; accept slow trucks within thresholds and reject anything else with a readable, logged reason.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(i.3), §(h.1) v3 note
**Last updated**: 2026-12-15

---

## Algorithm (OpenCV, on the analysis proxy)

1. **Mask characters** using the Layer 2 segmentation tool (rembg `isnet-anime` or `u2net_human_seg`). Until that exists, run without masks (more conservative).
2. **Frame-to-frame motion:** `cv2.phaseCorrelate` for pure translation, or ORB features + RANSAC similarity (`estimateAffinePartial2D`) giving translation, scale, rotation.
3. **Accumulate** across the shot: cumulative x/y translation as % of frame width/height, scale change %, rotation degrees.
4. **Residual:** warp frame *n* onto *n−1* with the estimated motion; within the background mask, the fraction of pixels whose difference exceeds a noise threshold = `bg_residual_pct`.
5. **Classify camera move:** `hold` if translation ≈ 0, `truck` if translation dominates.

## Thresholds (starting values, inference)

| Check | Accept if |
| :--- | :--- |
| translation | ≤ 10% of frame width / height |
| scale | ≤ 2% |
| rotation | ≤ 1° |
| background residual | ≤ ~5% of background pixels |

## Output

`shots.json` per shot: `camera: {move, pan_pct, scale_pct, rot_deg}`, `bg_residual_pct`, `status`, and for rejects a human-readable `reason` such as `"pan 23% > 10%"` ([[patterns/contracts/intake-json]]). The user can override at Gate 0 with a warning.

Small looping motion (falling petals) is better re-made by [[concepts/layer-3c-procedural-fx]].

## Implementation notes (TASK-007, 2026-12-14)

Code: `layered_engine/intake/camera_check.py` (`lve intake camera <project>`).

- **Measure against a reference frame, don't chain pairs.** Chaining frame-to-frame ORB estimates accumulated sub-pixel error: static shots showed fake 1% pans and 1.3° rotations, and a 6% pan read as 3.8%. Each frame is now registered to frame 0 of the shot, re-keying on the previous frame only when inliers drop below 30. Result: static ≈ 0.0%, 6% pan → 6.0%, 25% pan → 25.0%.
- Analysis runs on the proxy at half size (427×240), gray. ORB (800 features) + RANSAC `estimateAffinePartial2D`; `phaseCorrelate` fallback when < 15 inliers.
- Flat frames (std < 4) and frames whose mean brightness is > 30 levels from the reference (impact flashes) are skipped.
- Residual = pixels whose 5×5-blurred difference > 25 after warping the previous frame onto the current one, inside the warped-valid area; shot value = **median** over pairs (robust to flashes and on-2s holds).
- Camera move label: `hold` when translation extent < 1%, else `truck`.
- Character masks: see "Character masks" below ([[tasks/task-018-use-segmentation-masks-in-the-camera-check|TASK-018]]).

## Real-clip tuning (TASK-012, 2026-12-14)

First real clip: 8.3 s handheld phone shot (1024×576 @ 30 fps), static-ish camera, a tram crossing most of the frame for ~2 s.

- **Bug found:** the old rule re-keyed the reference frame whenever matching got weak. While the tram covered the background, matches were weak, so the reference moved onto tram frames and the tram's motion became fake camera motion: **zoom 4.9 %, rotation 1.1° → wrongly rejected**.
- **Fix:** the reference only moves when the camera has travelled `RE_KEY_SHIFT` = 30 % of a frame from it. Frames with fewer than `RELIABLE_INLIERS` = 30 matches are left out of the camera path and counted as `camera.unreliable_pct`; above `MAX_UNRELIABLE_PCT` = 50 % the shot is rejected as "camera unmeasurable".
- `HOLD_PCT` raised 1 % → 2 %: handheld drift is ~2 % and should still count as a hold. (This clip still reads `truck` at 2.12 % vertical drift; harmless, as the move label only informs Layer 2.)
- Result after the fix: zoom 1.9 %, rotation 0.58°, background moving 1.1 %, unreliable 16 % → **accepted**. Regression test `test_big_moving_object_is_not_camera_motion`.
- Follow-ups from the clip's findings: the logo is handled by [[decisions/mask-burned-in-overlays]], the tram by [[decisions/big-movers-become-3d-props]].
- Timing on this laptop: intake 7–10 s for 200 frames (camera check ~5 s).

## Overlay masks and path filtering (TASK-034, 2026-12-14)

- **Masks:** `project.json` `overlay_masks` (format in [[decisions/mask-burned-in-overlays]]). For every frame the check builds a keep-mask (255 analyse / 0 ignore, each rectangle grown by 16 px because ORB descriptors look ~15 px around a point) and passes it to ORB feature detection and to the residual: ignored pixels of either frame are not "valid" after warping. The phase-correlation fallback fills ignored areas with the image mean.
- **Why it matters:** a static caption bar over a 6 % pan counted as "background moving 5.3 %" and rejected the shot (`test_static_caption_over_a_pan_is_not_a_moving_background`). With the mask the pan reads 6.1 % and the residual 0 %. RANSAC alone already shrugs off a small logo for the *pan* value; the residual and the vertical drift are what a logo corrupts.
- **Real clip:** the TikTok logo sits bottom-left for frames 0–119 and jumps bottom-right for 120–199, so two masks are needed; the logo owned 15–19 of ~740 ORB points per frame, none with the masks.
- **Second finding — path spikes:** with the logo masked the clip flipped from accepted to *rejected* (rotation 1.07° > 1°). A few single frames (e.g. 169: −0.71°) gave outlier similarity fits: with handheld parallax the fit flips between near and far objects. A camera path is smooth, so the path is now **median-filtered** (`PATH_MEDIAN` = 5 frames, ends padded by odd reflection so a steady pan keeps its full extent) before the extent is taken. Result with masks: zoom 0.45 %, rotation 0.53°, residual 1.0 %, accepted. Regression test `test_single_frame_estimate_spike_does_not_decide_the_extent`.
- `shots.json` → `camera_check.overlay_masks` records the masks the analysis used, so approval (`plan_hash`) is invalidated when masks change.
- Not done: inpainting the masked areas out of the clean plate (TASK-015).

## Character masks (TASK-018, 2026-12-15)

- The cutout model (`layers.cutout`, default `anime` = isnet-anime; `intake.camera.character_model` in `project.json` overrides, `null` turns it off) runs on the **proxy frame only**, every `MASK_EVERY` = 4 frames of a shot. Alpha > 0.3 counts as character.
- Frames between two key frames ignore the **union** of the masks on both sides, grown by `MASK_GROW_PX` = 9 px (analysis size), so a character that walked between key frames is still covered. The result is combined with the overlay keep-mask and used the same way (ORB detection + residual).
- **No weights, no masks:** if the model file is not in the workspace `models` folder, nothing is downloaded and the check runs unmasked (as before); `shots.json` → `camera_check.character_masks` records `{model, every}` (`model: null` = unmasked).
- Test (`test_walking_character_is_masked_out_of_the_residual`, stub masker with ground-truth boxes): a textured walker on a static background reads 3.6 % background motion unmasked and < 0.5 % masked → accepted. Not yet timed with the real model on the E14.

## Camera path file (TASK-035, 2026-12-14)

The camera check now saves `intake/camera_path.json`: per shot, per frame, the 2x3 matrix taking that frame into the shot's first frame (null where the background could not be matched), plus the analysis size. It feeds the big-mover detector ([[decisions/big-movers-become-3d-props]]) and is the starting point of the camera track (TASK-021). Cut edits patch only the affected shots' entries; stale ids are dropped. About 0.5 KB per frame.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-003-synthetic-test-clip-generator-with-ground-truth|TASK-003]] · Synthetic test clip generator with ground truth · P0
- [x] [[tasks/task-007-camera-and-background-check|TASK-007]] · Camera and background check · P1
- [x] [[tasks/task-018-use-segmentation-masks-in-the-camera-check|TASK-018]] · Use segmentation masks in the camera check · P2
- [x] [[tasks/task-034-overlay-masks-ignore-in-camera-check-inpaint|TASK-034]] · Overlay masks: ignore in camera check, inpaint from plate · P2
- [x] [[tasks/task-035-flag-big-moving-objects-at-intake-3d|TASK-035]] · Flag big moving objects at intake (3D prop candidates) · P2
<!-- llm-wiki:tasks:end -->

## Related pages

- [[decisions/reject-heavy-camera-and-moving-backgrounds]]
- [[concepts/layer-0-video-intake]]
- [[concepts/multiplane-camera]]
