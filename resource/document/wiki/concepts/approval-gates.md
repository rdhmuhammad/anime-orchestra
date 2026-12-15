# Approval Gates (0–3)

**Summary**: Four cheap human checkpoints — intake, first frame, cutouts/plates, motion preview — stop errors before they compound into a full render; all live in one local Gradio app with a PixiJS preview, and every decision is appended to `history.jsonl`.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(c), §(h.1)–(h.3) gate checks, §(i.3)
**Last updated**: 2026-12-15

---

| Gate | Stage | User checks | Allowed edits |
| :--- | :--- | :--- | :--- |
| **0** | Intake | cut positions, rejected shots + reasons, one storyboard frame per shot (+ view keys), chunk plan | move/merge cuts, override a rejection (warning), pick another frame, change chunk budget |
| **1** | First frame (per storyboard frame) | style, composition, lighting, proportions, camera angle; declares `camera_intent` | text re-roll, region inpaint, manual paint-over |
| **2** | Cutouts & plates | clean alpha edges, separated limbs/pivots, seamless clean plate; **coverage test (hard fail)**, stitch seams, plane split, **swing test**, hand & expression sheet alignment | mask refinement (click/box/brush), re-inpaint, repaint plane masks, drag chain nodes, re-roll a sheet variant |
| **3** | Motion & composite preview | joint smoothness, z-order, 3D perspective & shadow softness, shader intensity, swap flicker, lip sync | tweak tangents, z-index, shadow blur; retime camera inside its envelope; stiffness/damping sliders; `lipsync_offset_frames` |

Gate 3 uses a low-res / 12 fps proxy before the full FFmpeg encode.

## Implementation notes

- One Gradio app on `localhost` ([[decisions/gradio-gate-gui]]); Gate 0 ships first (Phase 0), Gates 1–3 in Phase 4 ([[concepts/mvp-build-order]]).
- Each decision is a line in `history.jsonl` and a folder under `shots/<id>/gates/`; approved files are never overwritten ([[patterns/workspace/project-layout-and-history]]).

## Gate 0 as implemented (TASK-011, 2026-12-14)

`lve gui <project>` serves the review screen on `127.0.0.1` (port from the workspace config, default 7860). Logic lives in `layered_engine/gates/gate0.py` (no UI, fully tested); the screen in `layered_engine/gui/gate0_app.py`.

- **Screen:** plan summary + approval state, a table of all shots (frames, status, camera, pan %, background-moving %, holds, storyboard frame, reason/note), per-shot detail with the full-res storyboard frame and a proxy preview with a frame slider, buttons for *use this frame*, *override rejection* / *undo override*, chunk budget + re-plan, and *Approve Gate 0*. A note box travels with the next action and is then cleared.
- **Override:** the shot keeps `status: rejected` and gains `override: true` + `override_note`; it gets a storyboard frame and joins the queue. The user sees a warning naming the rejection reason.
- **Hand-picked storyboard frames** carry `chosen_by: "user"` and survive later automatic re-picks.
- **Approval** re-validates both contracts, sets the first chunk `in_progress`, and writes **versioned, never-overwritten** records: `shots/<id>/gates/gate_0_vNNN.json` per shot going on and `intake/gate_0_vNNN.json` for the plan (chunks, rejects, overrides). Each record carries `plan_hash` = sha256 of `shots.json` + `queue.json`; any later change shows "changed since the last approval — approve again".
- Every action appends to `history.jsonl`: `gate_0_override`, `gate_0_undo_override`, `gate_0_storyboard`, `gate_0_budget`, `gate_0_approved`.
- **Not yet:** moving/merging cuts at Gate 0 ([[tasks/task-033-gate-0-move-and-merge-cuts|TASK-033]]).
- Gradio usage analytics are switched off (`GRADIO_ANALYTICS_ENABLED=False`): it's a local tool.
- On Windows, open `http://127.0.0.1:7860` rather than `localhost` (the server binds IPv4 only).

## Gates 1–3 as implemented (TASK-030, 2026-12-15)

`lve gui <project>` shows Gates 1–3 as three more tabs next to Gate 0, one shot at a time. Each gate is a UI-free module (`gates/gate1.py`–`gate3.py`) that reads the reports the earlier steps wrote, lists its checks (pass / fail / missing / n/a / manual), blocks approval on a fail or a required missing check, and writes new versions for every edit; approvals are `shots/<id>/gates/gate_N_vNNN.json` with the sha256 of everything they cover, created exclusively so an earlier record cannot be rewritten. They run in order and each needs the one before to be approved *and unchanged*.

- **Gate 1:** candidates = storyboard frame + re-rolls, paint-overs, region inpaints; approval locks the frame and writes `scene_spec.json` with the declared `camera_intent` (hold or slow truck, ≤10 % of the frame).
- **Gate 2:** cutouts, clean plate (hard contract), manifest, coverage test (hard fail for a moving camera), shift test, joint gaps; edits are box re-cut, re-inpaint, write manifest.
- **Gate 3:** rig smoothness/gaps, camera inside its envelope, z-order, props, FX, swap flicker, secondary freshness, and the 12 fps proxy; tweaks (z-index, shadow blur, FX intensity, camera retime inside the envelope, chain stiffness/damping, lip-sync offset) are versioned and laid over the base files by the renderers.

Details, ranges and what is not built (swing test, sheet alignment, brush alpha, SAM clicks, plane-mask repaint, live sliders, a true composite preview): [[patterns/gates/gates-1-3-checks-and-versions]].

## Overlay masks at Gate 0 (TASK-034)

Gate 0 also edits `project.json` `overlay_masks` ([[decisions/mask-burned-in-overlays]]): `gate0.add_overlay_mask` / `remove_overlay_mask` re-run the camera check and rebuild storyboards and queue, log `gate_0_overlay_mask`, and so invalidate an existing approval. A shot whose status flips is reported (`shot_001: rejected -> accepted`).

## Cut editing at Gate 0 (TASK-033)

Gate 0 can move, merge and split cuts ([[patterns/intake/shot-detection]]); every edit re-analyses only the shots it touches, is logged as `gate_0_cut_edit`, and clears the approval.

<!-- llm-wiki:tasks:start -->
## Tasks

_Generated by `backlog.py sync` from tasks that link this page._

- [x] [[tasks/task-011-gate-0-review-gui-in-gradio|TASK-011]] · Gate 0 review GUI in Gradio · P1
- [x] [[tasks/task-030-gates-1-3-in-the-gradio-app|TASK-030]] · Gates 1–3 in the Gradio app · P3
- [x] [[tasks/task-033-gate-0-move-and-merge-cuts|TASK-033]] · Gate 0: move and merge cuts · P2
<!-- llm-wiki:tasks:end -->

## Related pages

- [[concepts/pipeline-overview]]
- [[concepts/layer-0-video-intake]]
- [[concepts/multiplane-camera]]
- [[concepts/secondary-motion]]
- [[patterns/gates/gates-1-3-checks-and-versions]]
