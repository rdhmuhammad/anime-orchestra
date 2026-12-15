# Phase 4 Done Test (30 s chunk, memory, character reuse)

**Summary**: `lve done-test` drives every accepted shot of a project through the layers and gates, encodes each chunk from the layers with FFmpeg, joins the master, samples memory, and proves that chunk 2 draws chunk 1's published character; measured on a 41 s synthetic clip it passed with a 30.0 s first chunk, a peak of 8.6 GB of 15.8 GB (models) and 288 MB for the render itself.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(f) Phase 4, §(i.6)
**Last updated**: 2026-12-15

---

Code: `layered_engine/render/phase4.py` (`run_done_test`, `prepare_shot`), `layered_engine/memwatch.py`, [[patterns/rendering/shot-compositor]], [[patterns/workspace/character-library]]. Tests: `tests/test_phase4.py` (a 2-chunk synthetic project with stand-in models; the three whole-run tests are marked `slow`). Reports: `output/done_test_vNNN.json`, never overwritten.

## What the test does

For each chunk in the plan, for each accepted shot (parts of a split shot count once):

`Gate 1 → cutout → clean plate → [pan plate if the camera moves] → manifest (own, or the library's character in chunk 2+) → camera test → Gate 2 → composite preview → 12 fps proxy → Gate 3`, skipping any step that already exists. After chunk 1's first shot is approved at Gate 2 its character is published to the library. Then `encode_chunk(..., LayeredFrames)` for the chunk, and at the end `join_master`.

**The gates are approved by the script**, with a note saying so (`AUTO_NOTE`), because nobody reviews 11 synthetic shots. The test therefore proves the machinery, the memory use and the reuse, not the look, and no approval in a real project is made this way.

## The six checks

| Check | Passes when |
| :--- | :--- |
| Chunk | the first chunk holds ≥ `--min-seconds` (30) at project fps and ≥ 2 shots |
| No out-of-memory | the peak resident set of the process and its children (FFmpeg, anything it starts), over prepare and encode, stays within `--memory-budget-mb` (default 75 % of installed RAM) |
| Frames piped, not stored | every encode reports `frame_files_written: 0` and no image file exists under `output/` |
| Frames come from the layers | every chunk report says `layered: true` |
| Exact frames | each chunk video holds exactly its frames and the master holds the clip's |
| Reuse | the later chunks' shots each name the library character with the sha256 that chunk 1's shot published, and that shot is in chunk 1 (`library.read` re-hashes the image first) |

A run over one chunk fails the reuse check ("a second chunk is needed"), and a first chunk under 30 s fails the chunk check; both are tested.

## Measured: synthetic 41 s clip, 2026-12-15

Clip: `lve synth --long 11 --frames-per-shot 90` (static, 6 % slow pan, flash, on-twos shots repeated), 991 frames at 24 fps, 960×540, 11 accepted shots. Chunk budget `max_frames` 750 (the default 720 cannot hold 8 shots of 90–91 frames, and 7 would be 26 s; the budget is a Gate 0 setting). Plan: `chunk_01` = shots 1–8, 721 frames = **30.0 s**; `chunk_02` = shots 9–11, 270 frames. Machine: Core Ultra 7 155U, 15.8 GB, CPU only. Real models: BiRefNet general-lite (cutout, with a box round the stick figure, as a person would draw at Gate 2), LaMa (plates and pan-plate holes). Run from scratch (no earlier output) in one process:

| Stage | Time | Peak RSS |
| :--- | :--- | :--- |
| Prepare 11 shots (gates, cutout, plate, camera test, preview) | 438 s (34–56 s a shot; a panning shot also builds its pan plate) | **6.3–8.6 GB**, the process holds BiRefNet and LaMa sessions throughout |
| Encode `chunk_01` (721 frames, layered) in the same process | 126 s | 6.5 GB (the models are still resident; its own start was 6.4 GB) |
| Encode `chunk_01` in a **fresh process** (`lve encode --layered`) | 96 s (7.5 fps) | **288 MB** |
| Encode `chunk_02` (270 frames) | 49 s | 5.6 GB (same reason) |
| Join master (991 frames) | 5 s | — |
| **Whole run** | **619 s** | **8.57 GB of 15.85 GB (54 %)**, budget 11.9 GB |

Reading the numbers: the render path is cheap, a 30 s layered chunk needs under 300 MB because frames stream shot by shot into FFmpeg. The 8.6 GB is the cutout and inpainting models of the preparation stage, which `lve done-test` keeps loaded in one process; the same models in separate `lve cutout` / `lve plate` commands never overlap with an encode. A 16 GB E14 with no GPU is within the budget but not by a wide margin if something else is open while BiRefNet runs.

Reuse: library `lead` v001 (sha256 `f8ab12e982f3…`) published from `shot_001`; `shot_009`, `shot_010`, `shot_011` each carry it in their Gate 2-approved manifest, with the placement used: scale 0.96 / 0.94 / **1.40** and moves of (−32, −30), (78, −26), (−8, 39) px. The art is warped, not byte-identical, and the 1.40 is a warning sign: the scale is the ratio of the two cutouts' bounding-box heights, and BiRefNet inside a box also kept bits of the painted background in some shots, so the boxes differ by 40 %. Nothing in the manifest contract can tell that the art is now stretched.

## What the first runs found

Building this exposed four things that tests on small inputs had not:

1. **Plate and cutout resolution.** The clean plate and cutouts are at storyboard resolution (960×540 here) while the camera, planes and timeline are in proxy pixels (854×480); the camera's flat-plate fallback drew a plate in the top-left corner. The compositor now scales both to the timeline size ([[patterns/rendering/shot-compositor]]).
2. **The suggested camera intent was too tight.** Gate 1's default intent for a panning shot came from the rounded measured pan (0.1 % in y = 0.5 px), but the keyed camera path is relative to frame 0 and reached −1.1 px, so Gate 3 refused `shot_010` ("camera leaves its envelope on cam_y"). Gate 1's suggestion now adds 0.3 % of the frame as jitter room ([[patterns/gates/gates-1-3-checks-and-versions]]); an intent a person typed is unchanged.
3. **The hole contract refused library art.** Art with another silhouette than the shot's own cutout cannot sit inside the plate's hole; for a layer with a `library` field the contract now skips that check and relies on the shot's own cutout being removed from the plate ([[patterns/contracts/layers-manifest]]).
4. **Reuse inside chunk 1** was my harness applying the library to chunk 1's second shot; reuse starts at chunk 2.

The first three are fixed with tests; the project's `history.jsonl` still shows the refused attempts.

## Not shown by this test

- **Real footage.** The clip is synthetic: flat-colour stick figure on painted noise, one character, cards that do not move. The tram clip is one shot and under 30 s.
- **Moving characters.** A reused or own character is a still card; articulated motion is not drawn by the compositor ([[patterns/rendering/shot-compositor]]).
- **FX and props in the render.** The compositor can read their passes (tested with a hand-written pass), but the 41 s run had none.
- **Parts, hand and expression sheets** are not published to the library, only the character image.
- **Audio.** The master has none.
- **A person's review.** All gates were approved by the script.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-032-phase-4-end-to-end-done-test|TASK-032]] · Phase 4 end-to-end done test · P3
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/mvp-build-order]]
- [[concepts/layer-4-composite-and-encode]]
- [[concepts/hardware-target]]
- [[patterns/rendering/chunk-encode-and-join]]
- [[patterns/rendering/shot-compositor]]
- [[patterns/workspace/character-library]]
- [[patterns/intake/chunk-planner]]
