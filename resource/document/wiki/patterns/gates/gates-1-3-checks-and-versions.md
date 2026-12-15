# Gates 1–3: Checks, Versions and Tweaks

**Summary**: How Gates 1 (first frame + camera intent), 2 (cutouts, clean plate, manifest) and 3 (motion preview + tweaks) are implemented as UI-free modules plus Gradio tabs: what each one checks and what blocks it, the edits each allows, the versioned records that make "never overwrite an approved file" true, and what is not built.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(c), §(h.1)–(h.3), §(i.3)
**Last updated**: 2026-12-15

---

Code: `layered_engine/gates/common.py`, `gate1.py`, `gate2.py`, `gate3.py` (no UI, tested in `tests/test_gates_1_3.py`, 58 tests); screens in `layered_engine/gui/gates_app.py`, added as three tabs next to Gate 0 by `gui/gate0_app.build_app`. The contract additions are `contracts.validate_camera_intent` and `validate_scene_spec`. Gate 0 is described in [[concepts/approval-gates]].

## The shared rules

- **Order.** Gate 1 needs Gate 0 approved; Gate 2 needs Gate 1 approved *and unchanged* for the shot; Gate 3 needs Gate 2. Gates 1–3 work per shot (a selected shot: accepted, or rejected with an override).
- **A decision is two things:** a line in `history.jsonl` (`gate_N_approved`, plus one `gate_N_<edit>` line per edit, each with the user's note) and, for an approval, a new `shots/<id>/gates/gate_N_vNNN.json`. Records are created with `open(..., "x")`, so an earlier record can't be opened for writing; the next number is the highest existing + 1.
- **"Approved" means the files are still these files.** A record holds `{relative path: sha256}` for everything it covers. `status()` is `approved` while all hashes match and the version names (newest cutout, plate, manifest, proxy, tweaks…) are the same as at approval; otherwise `changed` ("changed since the last approval — approve again"); never approved is `not approved`.
- **Edits write new versions** (`stylized_v002`, `plate_v003`, `gate_3_tweaks_v004`…) and never touch an older one. The tests snapshot every file under `gates/`, `look/` and `layers/` before an edit/re-approval and assert none changed or vanished.
- **Checks have four results** — pass, fail, missing, n/a — plus `manual` for things nothing measures. A `fail`, or a `missing` marked required, blocks approval and the refusal lists each blocker; advisory checks only warn. Every blocker message names the command that fixes it.

## Gate 1 — first frame and camera intent

Candidates: the storyboard frame (anime: the frame *is* the look) and every version made by the allowed edits, under `shots/<id>/look/`:

| Edit | Result | Logged as |
| :--- | :--- | :--- |
| text re-roll (`stylize.stylize_shot`, FastSD CPU or the stand-in) | `stylized_vNNN/` | `gate_1_reroll` |
| manual paint-over (upload a repainted copy, same size, not identical) | `painted_vNNN/` | `gate_1_paint_over` |
| region inpaint (rectangle → `clean_plate.inpaint`, LaMa) | `inpainted_vNNN/` | `gate_1_inpaint` |

Approving copies the chosen candidate to `look/locked_vNNN/first_frame.png` beside a `scene_spec.json`:

```json
{ "version": 1, "shot": "shot_001", "width": 960, "height": 540, "aspect": 1.777778, "focal_px": 960.0, "horizon_y": null,
  "camera_intent": { "move": "truck", "max_offset_px": [96.0, 0.0], "max_scale": 1.0 },
  "first_frame": { "file": "first_frame.png", "sha256": "…", "candidate": "storyboard", "source_file": "shots/…/storyboard/f0009.png" } }
```

`focal_px` is the frame width (the convention of [[patterns/contracts/timeline-json]]); `horizon_y` stays `null`: there is no estimator. The scene spec is a versioned file inside the locked folder, **not** an overwritten `scene_spec.json` at the shot root, so approving again never rewrites an approved file; `gate1.latest_scene_spec()` reads the newest.

**Camera intent** is `hold` or `truck` only ([[decisions/reject-heavy-camera-and-moving-backgrounds]]: slow ≤10 % truck): `max_offset_px` are two numbers ≥ 0 in **pixels of the locked frame**, at most `max_pan_pct` % (10) of its width/height, `[0, 0]` for a hold; `max_scale` between 1.0 and 1.02. The report's dolly example (1.25) is refused. The default is the intake's measurement (`camera.move`, `pan_pct × frame size`). A later change of the shot's storyboard frame at Gate 0 turns Gate 1 into `changed`.

## Gate 2 — cutouts, clean plate, manifest

| Check | Passes when | Blocks |
| :--- | :--- | :--- |
| cutouts | the newest `vNNN/cutout.json` found ≥ 1 character | fail or missing |
| clean plate (the hard contract, [[concepts/failure-modes]] 5) | newest plate was made from the *newest* cutouts and `removed` lists every character | fail or missing |
| manifest | valid, background is the newest plate, characters come from the newest cutouts (or the newest parts of them) | fail or missing |
| coverage | newest `camera_test_vNNN/report.json` has no failing frame | fail; missing unless the camera is a hold (then n/a) |
| shift test | newest `shift_test_vNNN` passed | fail only (never run just warns) |
| joint gaps | `parts.json` `gap_test.passed` | fail only |
| swing, sheets | `manual` when the manifest has secondary / sprite-swap layers, else n/a | never (the tests are not built) |

Edits: `recut` (box refinement through `cutout.cut_shot(boxes=…)`), `replate` (`clean_plate.make_plate`), `make_manifest` (parts manifest when a split of the newest cutouts exists). After a recut the old plate and manifest read `fail` until they are made again, and `status()` shows `changed`. Not built from the allowed edits: brush alpha, click prompts (SAM), dragging chain nodes, repainting plane masks, re-rolling a sheet variant.

## Gate 3 — motion preview and tweaks

Checks (from the reports the earlier steps wrote): rig smoothness + joint gaps (required when the shot has parts), camera inside its envelope, unique track z-index, props, FX, secondary-bake freshness, sprite-swap flicker (short runs / flips), lip sync (manual), and the **12 fps proxy** (required once any preview video exists; `make_proxy` cuts `preview/proxy_vNNN/proxy.mp4`, ≤ 240 px high, every 2nd frame of the rig/props/FX preview; older than its source preview counts as missing).

**Tweaks** are never written into base files. Each change writes a whole new `gates/gate_3_tweaks_vNNN.json`; dict-valued tweaks merge key by key and `None` removes one:

| Tweak | Range | Applied by |
| :--- | :--- | :--- |
| `z_index` {track: int ≥ 0} | known track ids | `apply_timeline` |
| `shadow_blur_radius` | 0–60 px | `apply_3d_scene` |
| `fx_intensity` {layer: 0–2} | multiplies glow intensity (cap 1.5) / petal opacity (cap 1) | `apply_fx_scene` |
| `camera_keys` | first/last key stay on frames 0 and N−1, strictly increasing, inside the envelope | `apply_timeline` |
| `secondary` {chain: stiffness, damping, inertia 0–1} | | `rebake_secondary` (new `secondary_vNNN` only when the input hash changes) |
| `lipsync_offset_frames` | ±24 | `effective_face_hand` (re-times the mouth from the raw Rhubarb file; refuses when the mouth did not come from audio) |

`three_runner.run_shot` and `fx_runner.run_shot` lay the newest tweaks over the timeline and scene they load; with none the result is unchanged.

**The envelope** is the Gate 1 camera intent scaled from the locked frame's pixels to the timeline's (`timeline.width / scene_spec.width`, because the camera track is measured on the 480p proxy while the locked frame can be full-res or 768 px stylized), else the timeline's own inline envelope. Retiming may overshoot it by 0.5 px of spline; leaving it means making the plates again (Layer 2d), so it is refused.

## The screen

`lve gui <project>` now opens four tabs. Gates 1–3: a shot picker over the selected shots, a status line, the checks table (✅/❌/⛔/—/👁), a "blocks approval" list, the images (candidate; cutouts over grey then the plate; the proxy video) and the edits in an accordion. A refused action shows its reason and keeps the note. Checked by hand in the browser pane on a synthetic project: Gate 2 listed the missing manifest as a blocker, *Write the layers manifest* cleared it, *Approve Gate 2* was accepted and logged. The video and the Gate 3 tweak buttons were not driven there (the project had no preview video). The server now allows the project folder in `allowed_paths` so the proxy video can be served.

## Not built

- Live composite in the browser: the composite preview exists (`lve compose-preview`, listed first among Gate 3's preview sources, [[patterns/rendering/shot-compositor]]) but is a video, not a PixiJS view.
- PixiJS live sliders: tweaks are numbers in the form, applied on the next render; only the secondary bake is redone from the screen.
- Swing test, sheet alignment, plane-mask repainting, brush alpha, chain-node dragging (see above).
- Real-footage runs: tested on the synthetic project, a synthetic figure and stand-in models.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-030-gates-1-3-in-the-gradio-app|TASK-030]] · Gates 1–3 in the Gradio app · P3
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/approval-gates]]
- [[decisions/gradio-gate-gui]]
- [[concepts/layer-1-look-lock]]
- [[concepts/layer-2-cutouts-and-clean-plate]]
- [[patterns/contracts/timeline-json]]
- [[patterns/workspace/project-layout-and-history]]
- [[patterns/rendering/shot-compositor]]
- [[patterns/workspace/character-library]]
