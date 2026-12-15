# Layered AI Video & Animation Engine — Architecture & Logic Report

**Date:** 2026-12-14  
**Prepared by:** Research Desk (hayasaka)  
**Revision:** v3 (2026-12-14) — the **reference video** now drives the MVP; everything is **free, local** and sized for a **ThinkPad E14 (i7 10th gen, 16 GB RAM, no dedicated GPU)**. Adds (0) decisions, (i) Layer 0 video intake, (j) answers to your follow-up questions; rewrites (d), (f), (g); updates (h). v2 edits are marked *[v2]*, v3 edits *[v3]*.  
**Previous revision:** v2 (2026-12-14) — added section (h) Gaps and Fixes (camera moves, secondary motion, hands & faces).  
**Question:** How should a layered AI video/animation engine be structured—from a reference video *[v3]* and first-frame approval to cutout assets, hybrid 2D/3D/shader frame synthesis, and FFmpeg encoding—and what tooling, failure modes, and MVP build order apply on a free, local, CPU-only laptop *[v3]*?

**Takeaway:** Separating **look lock** (Layer 1), **asset extraction + clean-plate inpainting** (Layer 2), and **deterministic hybrid rendering** (Layer 3) eliminates frame-to-frame AI drift while keeping per-frame API costs near zero after Layer 2. **Confidence:** High for open-source tooling/licensing and architectural patterns (verified against primary repos/docs); Medium for cloud per-unit pricing ranges (reported via secondary summaries; exact per-model rates vary on fal.ai's live pricing page). *[v2]* Section (h) tool licenses are verified against primary pages; the fixes themselves are design proposals not yet built or tested. *[v3]* All v3 tools are free and permissively licensed (verified); CPU feasibility on the E14 comes from vendor requirement pages and the tools' own benchmarks on other CPUs, so per-frame speeds on the E14 are estimates until Phase 0–1 are built. fal.ai pricing in v1/v2 is kept only for history: v3 uses no paid service.

---

## (0) What Changed in v3 — Your Goal, Constraints & Answers *[v3]*

**Goal (from you):** the user supplies a **reference video** — an anime clip, live-action footage, or key animation. The video now drives the MVP: it supplies the storyboard frames (the look) **and** the motion. Layer 1 no longer starts from a text prompt alone.

**Hard constraints for v3:**

| Constraint | What it changes in the engine |
| :--- | :--- |
| **Free and local only** — no paid tools or APIs | fal.ai (Layers 1, 2, 2d) and Spine are removed. Every layer now has a free local tool (section (d)). The only "AI" outside your machine is the agentic LLM you already use, as the orchestrator. |
| **Runs on a ThinkPad E14 (Intel i7 10th gen, 16 GB RAM, no dedicated GPU)** | Every tool is checked for CPU / Intel integrated-graphics use. FLUX, SDXL at full steps, Blender Cycles for long renders and video diffusion models are ruled out or flagged (section (d) and (j)). |
| **GUI for the gates** | A local web GUI (Gradio, Apache-2.0) with an embedded PixiJS preview; see (c). |
| **24 fps default** (configurable) | Intake resamples every video to the project fps before anything else (section (i)). |
| **English only for now** | Rhubarb's default English recognizer is enough; no phonetic fallback needed yet. |
| **Reject heavy camera movement and non-static backgrounds** | A new **Gate 0 intake check** rejects any shot whose camera moves more than a slow ~10% pan, zooms, rotates, or whose background itself moves (section (i)). |
| **Commercial use: yes, and everything must be free** | Only permissively licensed tools (MIT, BSD, Apache-2.0) are used. Non-commercial models (FLUX.1 [dev] family, Depth Anything V2 Base/Large) and per-seat licenses (Spine) are out. See the copyright note on source footage in (i.5). |

**Your answers to the v2 open questions:**

| # | Question | Your answer | Decision in v3 |
| :--- | :--- | :--- | :--- |
| 1 | Runtime target | Local engine or the LLM you already use, no extra paid tooling | Fully local pipeline; the LLM orchestrates and reviews, local tools make pixels |
| 2 | Rig style | Both | Articulated cutouts for bodies + mesh deformation for secondary parts (h.2); optional mesh torso later |
| 3 | Reference video source | Anime, live-action, key animation | Three intake paths in (i.4) |
| 4 | Output spec | 24 fps default | `fps: 24` in `project.json`; resolution follows the source (capped at 1080p on this laptop) |
| 5 | Approval interface | GUI | Gradio gate app + PixiJS preview |
| 6 | Camera range | Slow ~10% pan; reject heavy movement / moving backgrounds | Gate 0 rejection rules; camera model reduced to `truck` + `hold` |
| 7 | Dialogue language | English | Rhubarb `pocketSphinx` (default) |
| 8 | Commercial use | Yes, and completely free (Spine is paid) | Spine dropped; own Verlet solver (h.2) is the only secondary-motion path |

---

## (a) Pipeline Architecture, Layers & Dependencies

The engine works as a **strictly staged pipeline**. Downstream layers never guess or regenerate pixels that belong to an upstream asset—they transform, deform, or composite locked assets.

```mermaid
flowchart TD
    V0["Reference Video (anime / live-action / key animation) [v3]"] --> L0["Layer 0: Intake — 24 fps, shots, storyboard frames, chunk queue [v3]"]
    L0 --> G0{"Gate 0: Approve shots, rejects & chunk plan [v3]"}
    G0 -- "Next chunk's storyboard frames" --> L1["Layer 1: Look Lock per Storyboard Frame (clean / stylize) [v3]"]
    U1["User Prompt / Style / Look"] --> L1
    L1 --> G1{"Gate 1: User Approves First Frame?"}
    G1 -- "Adjust / Inpaint" --> L1
    G1 -- "Approved (Locked)" --> L2A["Layer 2a: Foreground & Character Cutouts (Alpha PNGs)"]
    G1 -- "Approved (Locked)" --> L2B["Layer 2b: Clean-Plate Inpainting (Background Plate)"]
    L2A --> L2C["Layer 2c: Articulated Part Splitting & Pivot Rigging + Secondary Parts + Hand/Expression Sheets [v2]"]
    L2B --> L2D["Layer 2d: Pan Plate (stitched from source) + Depth Planes [v2/v3]"]
    L2D --> G2{"Gate 2: User Approves Cutouts & Clean Plate?"}
    L2C --> G2
    G2 -- "Fix Mask / Edges / Inpaint" --> L2A
    G2 -- "Approved" --> L3A["Layer 3a: Pose + Hand + Face Extraction, Lip Sync -> Spline / Step JSON [v2]"]
    G2 -- "Approved" --> L3B["Layer 3b: 3D Solid Objects (Three.js / Blender + Shadow Catcher)"]
    G2 -- "Approved" --> L3C["Layer 3c: Procedural / Shader FX (Petals, Waves, Lamps, Light)"]
    L3A --> L3E["Layer 3e: Secondary Motion Bake (Spring Chains) [v2]"]
    L3A --> L3D["Layer 3d: 2D Articulated Character Render"]
    L3E --> L3D
    CAM["Camera Track in timeline.json [v2]"] --> L3B
    CAM --> COMP
    L3B --> COMP["Layer 4: Per-Frame Compositor"]
    L3C --> COMP
    L3D --> COMP
    L2D --> COMP
    COMP --> G3{"Gate 3: User Approves Motion Preview?"}
    G3 -- "Tweak Splines / Z-Order / Shadows" --> L3A
    G3 -- "Approved" --> ENC["FFmpeg Final Video Encode (MP4 / WebM)"]
    ENC -- "queue.json has more chunks [v3]" --> L1
    V0 -- "Motion source [v3]" --> L3A
```

### Layer Inputs, Outputs & Dependencies

| Layer | Purpose | Inputs | Outputs | Depends On |
| :--- | :--- | :--- | :--- | :--- |
| **0. Video Intake** *[v3]* | Normalize fps, find shots, reject heavy camera/moving backgrounds, pick storyboard frames, plan chunks | Reference video, `project.json` (fps, budget) | `shots.json`, `queue.json`, analysis proxy, full-res storyboard PNGs | User's video |
| **1. First Frame** | Lock composition, palette, lighting, and character design; *[v3]* per storyboard frame: clean (anime) or stylize (live-action, key animation) | *[v3]* Storyboard frame; text prompt, optional style/pose ref, edit instructions | Locked `first_frame.png` (full scene) + `scene_spec.json` (resolution, aspect, camera focal/horizon estimate, *[v2]* `camera_intent`) | *[v3]* Layer 0 (Gate 0) |
| **2. Cutouts & Clean Plate** | Separate movable elements and fill hidden background | `first_frame.png`, rough user/auto boxes or clicks | Clean RGBA PNGs (`bg_plate.png`, `fg_*.png`, `char_*_part.png`) + `layers_manifest.json` | Layer 1 approved |
| **2d. Plate Extension & Depth Planes** *[v2]* | Support pans, push-ins and parallax (*[v3]* slow ≤10% pans only) | `bg_plate.png`, `camera_intent`, *[v3]* source frames of the shot | Wide depth planes (`planes/*.png` + valid-alpha masks), ground card | Layer 2b clean plate |
| **3a. Motion Extraction** | Read joint motion from reference video without stop-and-go | Reference video (`.mp4`), character skeleton map, *[v2]* dialogue audio | `motion_keyframes.json` (joint positions/angles + spline tangents); *[v2]* `face_hand_tracks.json` (hand-pose IDs, blinks, gaze, mouth shapes) | Layer 2c rig structure |
| **3e. Secondary Motion** *[v2]* | Hair, sleeves, skirts, scarves lag, overshoot and settle | `motion_keyframes.json`, chain params from manifest | Baked `secondary_motion.json` (per-frame node offsets) | Layer 3a |
| **3b. 3D Objects** | Render rigid moving solids (train, car, props) in matching perspective | 3D models (`.glb`/`.blend`), camera params from Layer 1, timeline | Per-frame RGBA renders (`3d_<id>_####.png`) + separate soft shadow pass (`shadow_<id>_####.png`) | Layer 1 camera/horizon |
| **3c. Procedural / Shaders** | Add atmospheric life (petals, water ripples, lamp glow, rim light) | `bg_plate.png`, depth/mask maps, shader uniforms | Per-frame FX passes (`fx_<id>_####.png`) or live WebGL/GLSL shader pass | Layer 2 clean plate |
| **4. Composite & Encode** | Stack all passes in z-order, match color/shadows, encode video | `bg_plate.png` / depth planes, 2D/3D/FX frame sequences, `timeline.json` (incl. *[v2]* camera track), audio | Final rendered frames + `output.mp4` via FFmpeg | Layers 2, 3a, 3b, 3c, 3e |

---

## (b) Data Formats Between Layers

Keeping clean, human-readable contracts between layers lets you swap tools (e.g., Three.js vs. Blender, or SAM 2 vs. BiRefNet) without rewriting the whole engine.

1. **Layer Cutout PNGs (`assets/layers/*.png`)**
   - **Format:** 32-bit RGBA PNG (8-bit or 16-bit per channel), **straight (unpremultiplied) alpha** at full scene resolution or tightly cropped with explicit `(x, y)` canvas offset.
   - **Why straight alpha:** Prevents dark fringes when compositing or scaling semi-transparent edges (hair, fabric).
   - **Articulated parts:** Each character is split into overlapping pieces (`torso.png`, `upper_arm_l.png`, `forearm_l.png`, `hand_l.png`, etc.) with **stroke-free rounded overlap caps** at joints so rotations never expose gaps.

2. **Layer Manifest (`layers_manifest.json`)**
   - Stores each layer's `id`, `type` (`background`, `character_part`, `prop_2d`, `fg_overlay`; *[v2]* `background_plane`, `ground_card`, `secondary`, `sprite_swap`), `file`, `z_index`, `pivot_xy` (local rotation origin in pixels), `parent_id` (for skeleton hierarchy), and `bounds` (`x, y, w, h`). *[v2]* Planes add `depth_z`; secondary parts add `mesh` + `chain`; sprite swaps add `variants` (see h.4).

3. **Joint Keyframes (`motion_keyframes.json`)**
   - **Timebase:** Fixed `fps` (e.g., `24` or `12`) and `duration_frames`.
   - **Pose data:** Per-frame or keyframed joint coordinates/angles (e.g., 33 normalized `[0.0, 1.0]` landmarks from MediaPipe Pose Landmarker `[3]`), plus `visibility` and `confidence` scores.
   - **Interpolation metadata:** `interpolation: "catmull-rom"` or `"cubic-bezier"` with explicit tangent handles—never per-segment `smoothstep`—plus optional `hold_frames` for deliberate pauses.

4. **3D Asset & Camera Refs (`3d_scene.json`)**
   - **Model ref:** Path to `.glb`/`.gltf` (Three.js) or `.blend` (Blender).
   - **Camera match:** `fov_deg`, `camera_pos`, `look_at`, `horizon_y` matched to Layer 1's first frame.
   - **Shadow catcher:** Ground-plane transform, `shadow_color` (sampled from Layer 1 ambient shadows, not pure black), and `blur_radius` / PCF softness.

5. **Master Timeline (`timeline.json`)**
   - Binds everything together: `width`, `height`, `fps`, `total_frames`, ordered `tracks` (with `z_index`, `blend_mode`, `opacity`, `shader_uniforms`), `audio` tracks, and `render_range` (for partial preview renders).
   - *[v2]* Adds one `camera` track (pinhole projection, `move` type, Catmull-Rom keys) shared by the compositor, `3d_scene.json` and FX.

6. **Hand/Face Tracks & Secondary Bake (`face_hand_tracks.json`, `secondary_motion.json`)** *[v2]*
   - Step-interpolated sprite-swap channels (hand pose, eyes, mouth) with `min_hold`, continuous spline channels (wrist, gaze, brows), and baked per-frame chain offsets with `seed` + `input_hash`. Full schemas in h.4.

7. **Intake & Workspace (`shots.json`, `queue.json`, `project.json`, `history.jsonl`)** *[v3]*
   - Shot list with accept/reject reasons and storyboard frames, the chunk queue, project settings and an append-only decision log. Schemas in i.7; folder layout in j.4.

---

## (c) Where the User Approves or Edits

Human review happens at **three cheap checkpoints** *[v3: four, with Gate 0]* so errors never compound into a full render. *[v3]* All gates live in one local **Gradio** web app (Apache-2.0) [31] on `localhost`, with a PixiJS preview panel for motion; every decision is appended to `history.jsonl` (j.4).

| Gate | Stage | What the User Checks | Allowed Edits |
| :--- | :--- | :--- | :--- |
| **Gate 0** *[v3]* | **Intake** | Shot cuts in the right places, rejected shots and their reasons, one storyboard frame per shot (+ view keys), chunk plan | Move/merge cuts, override a rejection (with warning), pick a different storyboard frame, change the chunk budget |
| **Gate 1** | **First Frame** *[v3: per storyboard frame]* | Art style, composition, lighting, character proportions, camera angle | Text-guided re-roll, region inpainting, or manual paint-over |
| **Gate 2** | **Cutouts & Clean Plate** | Clean alpha edges (no halo/strands), separated limbs/pivots, seamless inpainted background; *[v2]* camera coverage test (hard fail), outpaint seam, depth-plane split, secondary-part swing test, hand & expression sheet alignment | Click/box mask refinement, manual alpha brush, re-inpaint background holes; *[v2]* repaint plane masks, drag chain nodes, re-roll a sheet variant |
| **Gate 3** | **Motion & Composite Preview** | Joint smoothness (no stiff pauses), limb z-order, 3D perspective & shadow softness, shader intensity | Low-res / 12 fps proxy preview; tweak spline tangents, z-index, or shadow blur before full FFmpeg encode; *[v2]* retime the camera inside its envelope, tune stiffness/damping, fix swap flicker, set `lipsync_offset_frames` |

---

## (d) Tooling per Layer — Free & Local on the ThinkPad E14 *[v3]*

*v3 replaces the v1/v2 cloud-vs-local table. Licenses checked against primary repos/docs on 2026-12-14. "Runs on E14" is judged for an i7-10510U (4 cores / 8 threads), Intel UHD graphics, 16 GB RAM [26]; speed notes marked (inference) were not benchmarked on that laptop.*

| Layer | Free local tool (license) | Runs on E14? | Notes |
| :--- | :--- | :--- | :--- |
| **0. Intake** | **FFmpeg**; **PySceneDetect** (BSD-3-Clause) [25]; **OpenCV** (Apache-2.0) [32] | ✅ Yes | Work on a 480p analysis proxy; minutes per minute of video at most (inference). |
| **1. Look lock** | Anime source: the frame itself. Live-action / key animation: **FastSD CPU** (MIT) [27] img2img + ControlNet LineArt; or **stable-diffusion.cpp** (MIT) [35] | ⚠️ Slow but OK | Only storyboard frames and sheets go through it. Use SD 1.5 LCM / SD Turbo class models; FLUX and full-step SDXL are out (j.3). |
| **2a. Cutout & matting** | **rembg** (MIT) [28] with `isnet-anime` (from SkyTNT `anime-segmentation`, Apache-2.0 [29]) or `u2net_human_seg`; `birefnet-general` for finer edges [2], [28] | ✅ Yes (BiRefNet slower) | Runs once per storyboard frame. SAM 2 (Apache-2.0) [1] for click-refinement in the GUI; keep it to single images on this laptop. |
| **2b. Clean plate** | **LaMa** (Apache-2.0) [10] via **IOPaint** (Apache-2.0), `--device=cpu` [30] | ✅ Yes | One pass per removed object. |
| **2d. Plate & depth planes** | Pan plate **stitched from the source video** with OpenCV [32]; **Depth Anything V2 Small** (Apache-2.0, 24.8M params) [11] | ✅ Yes | No outpainting needed in v3 (h.1). |
| **3a. Pose / hands / face / lips** | **MediaPipe** Pose, Hand, Face, Holistic [3], [19]–[21]; **anime-face-detector** (MIT) [22]; **Rhubarb Lip Sync** (MIT) [23] | ✅ Yes | MediaPipe is built for real people; on anime/key animation, expect manual keys (i.4). |
| **3b. 3D props** | **Three.js** (MIT) [13] rendered headless with **Playwright** (Apache-2.0) [33]; Blender optional for modeling only | ✅ Yes (Three.js) / ⚠️ Blender slow | See j.1. |
| **3c. Procedural FX** | GLSL in Three.js/PixiJS, or Python/OpenCV | ✅ Yes | Keep particle counts modest on the iGPU (inference). |
| **3e. Secondary motion** | Own Verlet solver (NumPy, BSD-3) [16] + **PixiJS v8** meshes (MIT) [15] | ✅ Yes | Spine removed (paid per user [18]). |
| **4. Composite & encode** | **FFmpeg** + PixiJS/Three.js compositor | ✅ Yes | Pipe frames straight into FFmpeg; don't store every layer's PNG sequence (disk). |
| **Gates GUI** | **Gradio** (Apache-2.0) [31] local web app + embedded PixiJS preview | ✅ Yes | Runs in the browser on `localhost`. |
| **Orchestrator** | The agentic LLM you already use | — | Reads JSON summaries and thumbnails, never every frame (i.6). Cannot create raster images (j.3). |

---

## (e) Known Failure Modes & Fixes (from *5 Centimeters per Second* Test)

Every failure below was observed in a real *5 Centimeters per Second* style test and maps to a concrete structural fix:

| Observed Failure | Root Cause | Concrete Engineering Fix |
| :--- | :--- | :--- |
| **1. Cutouts carried leftover background and hair strands** | Binary segmentation masks (e.g., raw SAM box without matting) leave hard edges and background color bleed around fine hair. | Run **trimap-free alpha matting** (e.g., `BiRefNet_HR-matting` or anime-tuned `ToonOut` [2]) on the cropped subject, followed by **color decontamination** (un-mixing background color from semi-transparent edge pixels). |
| **2. A sleeve cutout looked spiky** | Coarse mask thresholding or jagged polygon contour simplification created sharp spikes along curved fabric folds. | Keep **soft 8-bit anti-aliased alpha** (no hard binary threshold), apply a 1–2 px edge-preserving blur on the alpha channel only, and inspect at 200% zoom at Gate 2. |
| **3. Rigid whole-sprite rotation looked crude** | Rotating a single flat character cutout around one pivot bends knees/elbows unnaturally and stretches proportions. | Split characters into **articulated hierarchical parts** (torso, head, upper/lower limbs, hands) with **stroke-free rounded overlap caps** at joints, or drive a 2D weighted mesh (e.g., Spine/OpenBone style). |
| **4. `smoothstep` per keyframe made motion stiff** | `smoothstep(t)` forces velocity = 0 at both `t=0` and `t=1` of every keyframe segment, creating robotic stop-and-go motion. | Replace per-segment `smoothstep` with **C1/C2 continuous splines** (Catmull-Rom or cubic Bezier with matched incoming/outgoing tangents) across the full motion curve; use ease-in/out only on deliberate holds. |
| **5. Baked-in character body could not be shifted without re-cutting** | The character was never cleanly removed from the background plate, leaving a "hole" or duplicate pixels when the character moved. | Enforce a **hard Gate 2 contract**: Layer 2 is not complete until every movable character/prop has both an RGBA cutout **and** a verified inpainted clean plate (`bg_plate.png`) behind its bounding box. |
| **6. 3D train shadow showed a hard edge against a cutout** | A 3D shadow-catcher used hard shadow maps or pure `#000000` black, clashing with soft painted 2D lighting. | Use a **3D shadow-catcher plane** aligned to Layer 1's ground plane with **soft PCF/VSM shadow filtering**, tinted to the scene's ambient shadow hue (e.g., cool blue-violet in dusk/cherry-blossom scenes) and composited at matching opacity. |

*Anticipated by design (not yet observed in a test)* *[v2]*:

| Anticipated Failure | Root Cause | Concrete Engineering Fix |
| :--- | :--- | :--- |
| **7. Camera move shows a black edge or a smeared, repeated plate** | The plate only covers the original frame; the move goes past it or reveals pixels behind a nearer plane. | Declare `camera_intent` at Gate 1, outpaint the clean plate to the envelope, dilate disocclusion fills by each plane's max parallax, and make the **coverage test** a hard Gate 2 fail (h.1). |
| **8. Background "swims" or stretches during parallax** | A per-pixel depth displacement mesh tears and stretches at depth edges. | Use **3–5 stepped flat planes** + one tilted ground card instead of a displaced mesh (h.1). |
| **9. Swinging hair reveals a hole in the shoulder/torso** | The secondary part was cut, but the parent part underneath was never filled. | Part-level LaMa inpaint of the parent + Gate 2 **swing test** (h.2). |
| **10. Hair or skirt jitters, explodes, or differs between renders** | Variable timestep, too few solver iterations, or unseeded wind. | Fixed substeps, fixed iterations, float64, seeded wind, offset-from-rest formulation, `input_hash` on the bake (h.2). |
| **11. Hands or eyes flicker between sprites** | Nearest-match chosen independently every frame. | Hysteresis (≥20% closer) + `min_hold` ≥3 frames; step interpolation only on swap channels (h.3). |
| **12. Mouth flaps like a puppet** | One mouth per phoneme per frame at 24 fps. | Map Rhubarb's A–F/G/H/X to 4–6 anime mouths and hold each ≥2 frames (h.3). |
| **13. Anime impact flashes or color pops counted as cuts** *[v3]* | A fixed frame-difference threshold reacts to white-outs and color flashes. | `AdaptiveDetector` + `min_scene_len` 12 frames, `HashDetector` as cross-check, cuts editable at Gate 0 (i.2). |
| **14. Character drifts between storyboard frames of one shot** *[v3]* | A new storyboard image was made every time the pixel difference spiked. | One storyboard frame per shot; extra "view keys" only when landmarks show a pose the rig can't reach, generated with the shot's first frame as reference (i.2). |
| **15. Visible seam where a long video was split** *[v3]* | Fixed 60 s chunks cut through a shot. | Chunk by whole shots; split an over-long shot at its lowest-motion frame with a 12-frame cross-faded overlap (i.6). |
| **16. Laptop runs out of memory or disk mid-render** *[v3]* | Full-res PNG sequences for every layer, or a heavy model (FLUX, full-step SDXL) on 16 GB. | 480p analysis proxy, full-res only for storyboard frames, frames piped into FFmpeg, ≤720-frame chunks, CPU-class models only (d), (j.3). |

---

## (f) Suggested MVP Scope & Build Order *[v3 — reordered for video input and the E14]*

Build bottom-up around the data contracts. Every phase runs on the ThinkPad E14 and produces something you can watch.

1. **Phase 0 — Workspace, Intake & Gate 0 GUI:**
   - Create the workspace layout (j.4), resample to 24 fps, detect shots with PySceneDetect, run the camera/background check, pick storyboard frames, plan chunks, and show it all in a first Gradio screen.
   - **Done test:** On a 2-minute test clip, every hard cut is found, shots with big pans or moving backgrounds are rejected with a readable reason, and `queue.json` holds whole shots only.
2. **Phase 1 — Asset & Clean-Plate Contract (Static Proof):**
   - From one accepted shot's storyboard frame (an anime clip first, since it needs no image generation): rembg `isnet-anime` cutout + LaMa clean plate via IOPaint, output `layers_manifest.json`.
   - **Done test:** Shift the character 100 px left/right over `bg_plate.png` with zero halo and zero leftover pixels.
   - **Phase 1b — Pan plate + depth planes:** stitch the background across a ≤10% pan shot, split into 2–3 planes with Depth Anything V2 Small, add the camera track.
      - **Done test:** The re-rendered pan matches the source pan's framing, with zero coverage-test failures.
3. **Phase 2 — 2D Articulated Motion from Live-Action Reference:**
   - Use a live-action clip (MediaPipe's strong case): stylize its storyboard frame with FastSD CPU, cut parts, drive them from Pose landmarks with Catmull-Rom splines.
   - **Done test:** Smooth 24 fps walk/gesture preview with no stop-and-go stiffness and no joint gaps.
   - **Phase 2b — Secondary motion** (h.2). **Done test:** frame 0 pixel-identical to the approved frame; hair lags and settles; identical `input_hash` gives identical bakes.
   - **Phase 2c — Hands, blinks & lip sync** (h.3), English dialogue only. **Done test:** 5 s line with on-model mouths on 2s, seeded blinks, no hand flicker.
4. **Phase 3 — Three.js Prop + Shadow Catcher:**
   - One rigid prop (e.g. a passing train) rendered headless in Three.js with the shared camera track and a soft tinted shadow catcher.
   - **Done test:** The train passes behind foreground elements with a soft, color-matched shadow, and stays locked to the ground during the pan.
5. **Phase 4 — Procedural FX, Full Gate GUI & FFmpeg Master:**
   - GLSL petals/light, Gates 1–3 in the Gradio app, per-chunk encode and a final join of all chunks.
   - **Done test:** A 30 s, multi-shot chunk renders end-to-end on the E14 without running out of memory, and a second chunk reuses the first chunk's approved character assets.

---

## (g) Open Questions for the User *[v3]*

Your answers to the v2 questions are recorded in section (0). New questions raised by the video-first design:

1. **Key animation input:** What should the engine produce from key animation (genga) — colored versions of the same drawings, or new in-between frames? In-betweening is not solved by this architecture yet.
2. **Anime clips as input:** Is the anime-clip path for private testing only (copyright, i.5), with commercial work coming from live-action you shot or your own drawings?
3. **Output resolution:** Is 1280×720 acceptable as the default on the E14 (faster previews and less disk), with 1080p as an optional final render?
4. **Rejected shots:** Should rejected shots be skipped silently in the output, or kept as plain cuts from the source so the edit still has the same length?

---

## (h) Gaps and Fixes *[v2]*

The v1 pipeline locks the look and animates without drift, but three things in a real *5 Centimeters per Second* style shot still fall outside it: **camera moves**, **secondary motion** (hair, sleeves, skirts, scarves), and **hands and faces** (fingers, blinks, mouth shapes). Each fix below follows the same rule as the rest of the engine: AI runs **once, on one frame, before Gate 2**; everything after Gate 2 is deterministic replay of locked assets.

### h.1 Camera Moves — Wide Plates + Depth Planes (2.5D Multiplane Camera)

**Why v1 breaks:** `bg_plate.png` is only valid *inside the frame* and *behind each cutout's bounding box*. A pan or pull-out shows pixels that were never painted (off-frame), and any parallax shows pixels hidden behind nearer background elements (disocclusion). A push-in with a single flat plate is just a 2D zoom: it has no depth and reads as "scaling a photo".

**Fix:** Treat the background like an anime multiplane stand: a few flat painted planes at different depths, each wider than the frame, moved by one shared camera track.

> **v3 update — video input, slow pans only.** Gate 0 now rejects anything beyond a slow ≤10% pan, so only `truck` (and `hold`) are in scope; `zoom`, `dolly` and `rotate_pan` stay documented for later. The wide plate no longer needs outpainting: it is **stitched from the shot's own frames**. Align every frame of the shot to frame 0 (OpenCV `phaseCorrelate` for pure translation, or ORB + RANSAC similarity) [32], mask out the characters with the Layer 2 segmentation, warp the rest into a canvas that spans the whole pan, and take a per-pixel **temporal median** of the valid samples. Pixels that were behind a character in every frame are filled with LaMa [10], [30]. For live-action input, stylize the stitched plate once, at full plate size, with the same FastSD CPU settings as the storyboard frame [27]. For a ≤10% pan, **2–3 depth planes** are enough. No paid tool is used.

1. **Declare camera intent before Layer 2.** Add `camera_intent` to `scene_spec.json` at Gate 1 (move type and max magnitude, e.g. `{"move": "truck", "max_offset_px": 240}` or `{"move": "dolly", "max_scale": 1.25}`). Layer 2 needs this to know how far to extend plates. Gate 3 can retime and reshape the move, but only inside this envelope; going outside it re-runs Layer 2d.
2. **Extend the clean plate (outpaint), not the original frame.** *[v3: replaced by stitching from the source video — see the update above; outpaint only as a fallback for a few missing pixels, with LaMa.]* Outpaint `bg_plate.png` *after* cutouts are removed, so characters are never duplicated into the extension. Required canvas = the union of the frame's footprint on each plane across every frame of the camera envelope, plus a 64 px safety margin. Run once.
3. **Split the extended plate into depth planes.** Run a monocular depth model on the extended plate, then cut it into **3–5 planes** (e.g. sky/far, mid buildings, near ground, foreground overlay) at valleys of the depth histogram (k-means on depth, thresholds editable at Gate 2). Each plane is a straight-alpha RGBA with a soft 2–4 px feathered edge.
4. **Fill disocclusions per plane.** For every plane, the area hidden behind nearer planes is inpainted with LaMa, using the occluder mask **dilated by that plane's maximum parallax shift in pixels** (computed from the camera envelope), so the reveal never runs past the filled area.
5. **Ground as a tilted card.** Far and mid planes stay flat cards. The ground plane is a single textured quad tilted to Layer 1's horizon/focal estimate and rendered with the same camera as Layer 3b, so 3D shadow catchers, 2D characters' foot contacts and the painted ground all slide together.
6. **One camera for everything.** The camera track lives in `timeline.json` and is read by the compositor (2D planes), Three.js/Blender (3D props) and the FX pass (particles get a `depth_z`). 2D characters are cards at the depth of their ground contact point.

**Projection rule (pinhole, per plane at depth `z`, camera at `cam_z`):** `screen_xy = (plane_xy − cam_xy) · f / (z − cam_z)`; `scale = f / (z − cam_z)`. Use explicit move types so nobody confuses them:

| `move` | What changes | Parallax? | Plate need |
| :--- | :--- | :--- | :--- |
| `truck` (anime "pan" on the camera sheet) | `cam_x` / `cam_y` | Yes — near planes slide faster | Horizontal/vertical extension + disocclusion fill |
| `zoom` | focal `f` only | No — all planes scale equally | Extension only for zoom-out |
| `dolly` (true push-in / pull-out) | `cam_z` | Yes — near planes grow faster | Extension for pull-out; fill for push-in edge reveals |
| `rotate_pan` | camera yaw (small angles) | No (approx. a `truck` on a far plane) | Extension only |

**Tools** *[v3 — free & local]*:

- **Plate:** OpenCV (Apache-2.0) [32] for alignment, warping and the temporal median; **LaMa** (Apache-2.0) [10] via IOPaint on CPU [30] for leftover holes and disocclusion fills.
- **Depth:** **Depth Anything V2 — Small** (Apache-2.0, 24.8M params); the Base/Large/Giant checkpoints are **CC-BY-NC-4.0**, so use only Small [11]. *Unverified risk:* monocular depth on flat cel shading and painted skies may be noisy; Gate 2 lets the user repaint plane masks.
- **Rendering:** Three.js (MIT) [13] or the PixiJS compositor [15]; no new dependency.
- **Removed in v3:** fal.ai outpaint and Bria Expand (paid) [7], [8]; FLUX.1 Fill [dev] (non-commercial model license, and far too heavy for the E14) [9], [27].

**Gate 2 additions (automatic + visual):**

- **Coverage test (automatic, hard fail):** for every frame of the camera envelope, every plane's on-screen footprint must lie inside that plane's valid alpha. Output a list of failing frames; the gate cannot pass while it is non-empty.
- **Extreme-frame stills:** render first, last and max-offset frames at full resolution and check the outpaint seam (*[v3]* stitch seams and median ghosts) at 100% and the disocclusion fills at 200%.
- *[v3]* **Source match:** the re-rendered pan's framing must match the source shot's camera path (from `shots.json`) within a few pixels.
- **Style match of the extension:** palette/lighting of the outpainted band versus the original frame (a LAB histogram match is applied before review — *inference*, not a tool feature).

### h.2 Secondary Motion — Spring Chains on Deformable Meshes

**Why v1 breaks:** Hair, sleeve ends, skirts, scarves and ribbons are baked into rigid parts (head, forearm, torso), so they move as if starched. Smooth splines on the parent joints don't help: nothing lags, overshoots or settles.

**Fix:** Cut each secondary element into its **own part**, drive it with a **damped spring (Verlet) chain** anchored to its parent joint, and deform its pixels with a **mesh** following the chain. The simulation runs **offline once** after the motion is approved and is **baked** to JSON, so rendering is pure replay.

1. **Layer 2c — cut secondary parts.** Split back hair, side locks, bangs, skirt, sleeve cuffs, scarf tails and ribbons into separate RGBA parts with `type: "secondary"` and a `parent_id`. **Inpaint the parent underneath** (part-level LaMa pass on the torso/head part) so a swinging lock never reveals a hole in the shoulder — the same contract as the clean plate, one level down.
2. **Auto-build the chain.** Skeletonize each part's alpha (scikit-image `skeletonize`, BSD-3-Clause [14]) to get the medial axis from the attachment pivot to the tip; resample it into **4–8 nodes**. The user can drag nodes at Gate 2.
3. **Mesh binding.** Strand-like parts (locks, scarf tails, ribbons) use a **rope mesh** (texture bent along the node polyline). Wide parts (skirt, back hair, sleeves) use a **grid mesh** whose vertices are skinned to the nearest 1–2 chain nodes by distance along the axis. PixiJS v8 provides `MeshRope`, `MeshPlane` and editable `MeshGeometry` buffers (MIT) [15]; Three.js (MIT) [13] works equally well with a custom `BufferGeometry`.
4. **Simulate offsets, not absolute positions (keeps frame 0 locked).** The drawn shape is the rest pose and already "contains" gravity. The solver only computes an **offset from rest** caused by the parent joint's acceleration (inertia), seeded wind and a spring pulling back to rest. At frame 0 the parent is at rest, so offset = 0 and the render matches the Gate 1 frame exactly.
5. **Constraints per step:** inextensible segment lengths (position-based distance constraints), a per-joint `max_bend_deg`, stiffness toward rest, velocity damping, and optional capsule colliders on thighs/torso so a skirt can't pass through legs. In 2D most interpenetration is solved by z-order; colliders are optional.
6. **Determinism contract:** fixed simulation rate (e.g. 120 Hz = 5 substeps per 24 fps frame), fixed solver iteration count, float64 (NumPy, BSD-3-Clause [16]), a fixed `seed` for wind noise, and **no** wall-clock or frame-time inputs. Store `input_hash` (motion keyframes + chain params + seed); identical hash ⇒ identical bake. Optional `override_keys` let an animator add a hand-keyed offset curve on top (classic anime follow-through on a hair flick).

*[v3]* **Spine is dropped** — you want everything free, and it is paid per user. The own solver above is the only path. For reference only: Spine physics constraints give the same controls (inertia, strength, damping, mass, wind, gravity, fixed physics FPS) [17]. However, the Spine Runtimes License requires **each user of a product built on the runtimes to hold their own Spine Editor license** [18], which suits a single creator's pipeline but not an engine you ship to others. Pricing not checked.

**Gate checks:** Gate 2 — every secondary part is cut, has a chain, and passes a **swing test** (rotate the part ±25° around its pivot and look for holes in the parent). Gate 3 — preview with live `stiffness` / `damping` / `inertia` sliders; any change re-bakes (seconds, local).

### h.3 Hands and Faces — Landmarks Drive Sprite Swaps; Audio Drives the Mouth

**Why v1 breaks:** MediaPipe Pose's 33 points include the wrist and three coarse hand points (thumb, index, pinky) but **no finger joints, eyelids or lip shapes** [3]. Deforming a drawn hand or mouth with a mesh also looks wrong in anime: drawn style changes *shapes*, not stretches.

**Fix:** Extract hand and face signals with dedicated landmarkers, classify them into a **small library of pre-drawn sprites**, and swap sprites on 2s/3s like a cel animator. Mouth shapes come from **audio** when there is dialogue.

**Capture (Layer 3a):**

> **v3 note — which reference you feed in matters.** Live-action footage is MediaPipe's home ground and the strongest path. On **anime clips** and **key animation**, MediaPipe hand/face (and likely pose) tracking is untested and expected to be weak, so the GUI must let you key hand-pose IDs, blinks and mouth shapes by hand; Rhubarb lip sync works the same for every source because it only reads the audio. Everything here runs on the E14's CPU [19]–[21], [23].

- **MediaPipe Holistic Landmarker** — one pass gives 33 pose + 21 landmarks per hand + 478 face landmarks (incl. 10 iris points) + optional 52 blendshapes; Android, iOS, Python and Web [19]. Or run the separate **Hand Landmarker** (21 landmarks, image + world coordinates, handedness, VIDEO mode) [20] and **Face Landmarker** (478 landmarks, 52 blendshape scores 0–1, optional 4×4 face transform, VIDEO mode that never drops frames) [21] alongside Pose. Hand and Face pages carry the same Google AI Edge terms as Pose (code samples Apache-2.0, docs CC-BY-4.0) [20], [21]; the Holistic page's terms were not re-checked.
- **Anime reference clips:** MediaPipe models are built for real people; expect poor hand/face tracking on drawn characters (*inference, untested*). For anime faces, **`hysts/anime-face-detector`** (MIT; Faster R-CNN/YOLOv3 detector + 28-point HRNetV2 landmarks, near-frontal faces only) [22] can give head position and eye openness. No verified tool was found for **anime hand** landmarks — key hand-pose IDs manually for those clips.

**Hands — sprite library + classifier:**

1. **Hand sheet (Layer 2c).** Per hand: ~8–12 canonical shapes (relaxed, fist, open, point, pinch/hold, strap grip, wave, peace…) × 2–3 views (back, palm, side). Generate them with the same image-edit model used at Layer 1, using the **locked character crop as the style reference**, then cut with BiRefNet. The hand visible in the first frame is always entry 0. Each sprite has its pivot at the wrist and overlaps the forearm cap.
2. **Classifier.** From the 21 landmarks compute per-finger curl (MCP–PIP–DIP angles) and the palm normal (cross product of wrist→index-MCP and wrist→pinky-MCP). Each library entry stores its own reference feature vector; pick the nearest.
3. **Anti-flicker.** Switch only if the new entry is **≥20% closer** than the current one **and** the current one has been held **≥3 frames** (at 24 fps). Wrist rotation stays continuous (Catmull-Rom spline like other joints).

**Face — feature parts + state machines:**

- **Split the head** into: face base (eyes/mouth/brows removed and inpainted), eye L/R sprite sets (`open`, `half`, `closed`, `smile_closed`), iris/pupil parts clipped by the eye-white mask, brow parts, and a mouth sprite set. Generated and cut the same way as hands — together they form the **expression sheet**.
- **Blinks:** threshold `eyeBlinkLeft` / `eyeBlinkRight` blendshapes with hysteresis → `open/half/closed` (the docs show `eyeBlinkRight`; `eyeBlinkLeft` is assumed by symmetry — *verify in the model's blendshape list*) [21]. With no face reference, a **seeded procedural blink**: interval 2–6 s, 5-frame blink (open→half→closed→half→open). Same seed ⇒ same blinks.
- **Gaze:** iris landmarks → pupil offset, clamped inside the eye-white mask. **Brows:** `browDown*` / `browInnerUp` → small translate/rotate.
- **Head turn:** the face transform's yaw shifts eyes/mouth a few pixels for a "2.5D head" (*inference*). Real 3/4 or profile turns need extra head-angle sprites — out of MVP scope.

**Mouth — lip sync from audio:**

- **Rhubarb Lip Sync** (`DanielSWolf/rhubarb-lip-sync`, **MIT**; the license also states the generated lip-sync data belongs to the user) [23]. It outputs six basic mouth shapes **A–F** plus optional **G, H, X** as TSV/XML/JSON/DAT. Its default `pocketSphinx` recognizer is **English only**; the `phonetic` recognizer is language-independent but less precise. Passing the script with `-d/--dialogFile` improves results [23]. *Latest release version/date not confirmed* (release API returned nothing).
- **Map to anime mouths** and hold each **≥2 frames**, because a phoneme-per-frame mouth looks like a puppet in anime:

| Rhubarb | Meaning (per docs) | Anime mouth sprite |
| :--- | :--- | :--- |
| A | closed (P, B, M) | `closed` |
| B | slightly open, teeth (most consonants) | `small` |
| C | open (EH, AE) | `mid` |
| D | wide open (AA) | `wide` |
| E | slightly rounded (AO, ER) | `mid_round` |
| F | puckered (UW, OW, W) | `o_small` |
| G | upper teeth on lower lip (F, V) | `small` |
| H | tongue up (long L) | `mid` |
| X | idle / rest | `closed` |

- **No audio?** Drive the mouth from Face Landmarker `jawOpen` (+ `mouthFunnel`/`mouthPucker`, names *not re-verified*) quantized to the same sprite set. **Audio wins** when both exist. A global `lipsync_offset_frames` corrects audio latency at Gate 3.

**Interpolation exception:** sprite swaps use `interpolation: "step"` with holds. This is the one deliberate exception to "never per-segment easing" in (b)/(e): swaps are discrete by design, while wrist, gaze and brow channels stay on Catmull-Rom splines.

**Gate checks:** Gate 2 — **expression & hand sheet approval**: every variant onion-skinned over the frame-0 sprite (pivot alignment, line weight, palette). Gate 3 — no swap flicker, mouth sync on dialogue, blinks feel natural.

### h.4 Data-Format Changes to the Layer Contracts

All additions are backward compatible: a v1 manifest is a valid v2 manifest with no secondary parts, no sprite sets and a static camera.

**`scene_spec.json` (Layer 1 → 2):**
```json
{ "camera_intent": { "move": "truck", "max_offset_px": [240, 0], "max_scale": 1.0 } }
```

**`layers_manifest.json` (Layer 2 → 3) — new `type` values and fields:**
```json
[
  { "id": "bg_far", "type": "background_plane", "file": "planes/bg_far.png",
    "depth_z": 60.0, "canvas_offset": [-320, -40], "valid_alpha": "planes/bg_far_valid.png" },
  { "id": "ground", "type": "ground_card", "file": "planes/ground.png",
    "depth_z": 8.0, "tilt_deg": 72.5 },
  { "id": "char_a_hair_side_l", "type": "secondary", "parent_id": "char_a_head",
    "file": "char_a/hair_side_l.png", "pivot_xy": [412, 188], "z_index": 31,
    "mesh": { "kind": "rope", "segments": 24 },
    "chain": { "nodes": [[412,188],[408,230],[401,272],[396,315],[394,352]],
               "stiffness": 0.35, "damping": 0.12, "inertia": 0.8,
               "max_bend_deg": 35, "wind_scale": 0.2, "colliders": [] } },
  { "id": "char_a_hand_r", "type": "sprite_swap", "parent_id": "char_a_forearm_r",
    "pivot_xy": [530, 610], "default": "relaxed_back",
    "variants": { "relaxed_back": { "file": "char_a/hand_r/relaxed_back.png", "feature_vec": [0.2,0.2,0.3,0.3,0.3,0.0,0.0,1.0] },
                  "fist_back":    { "file": "char_a/hand_r/fist_back.png",    "feature_vec": [0.9,0.9,0.9,0.9,0.9,0.0,0.0,1.0] } } },
  { "id": "char_a_mouth", "type": "sprite_swap", "parent_id": "char_a_head",
    "pivot_xy": [402, 262], "default": "closed",
    "variants": { "closed": { "file": "char_a/mouth/closed.png" }, "small": { "file": "char_a/mouth/small.png" },
                  "mid": { "file": "char_a/mouth/mid.png" }, "wide": { "file": "char_a/mouth/wide.png" },
                  "mid_round": { "file": "char_a/mouth/mid_round.png" }, "o_small": { "file": "char_a/mouth/o_small.png" } } }
]
```
(`feature_vec` = 5 finger curls + palm normal xyz; values above are illustrative.)

**`face_hand_tracks.json` (new, Layer 3a → 3d):**
```json
{ "fps": 24, "characters": { "char_a": {
    "hand_r": { "pose_id": { "interpolation": "step", "min_hold": 3,
                             "keys": [ {"f": 0, "v": "relaxed_back"}, {"f": 41, "v": "fist_back"} ] },
                "wrist_rot": { "interpolation": "catmull-rom", "keys": [ {"f": 0, "v": -12.0}, {"f": 30, "v": 4.5} ] } },
    "eye_l":  { "interpolation": "step", "source": "blendshape", "keys": [ {"f": 0, "v": "open"}, {"f": 52, "v": "half"} ] },
    "gaze":   { "interpolation": "catmull-rom", "keys": [ {"f": 0, "v": [0.0, 0.0]} ] },
    "mouth":  { "interpolation": "step", "source": "rhubarb", "min_hold": 2, "offset_frames": 0,
                "keys": [ {"f": 0, "v": "closed"}, {"f": 12, "v": "mid"} ] },
    "blink_seed": 1729 } },
  "lipsync_raw": "audio/char_a_line01.rhubarb.json" }
```

**`secondary_motion.json` (new, Layer 3e bake → 3d):**
```json
{ "fps": 24, "substeps": 5, "iterations": 8, "precision": "float64", "seed": 1729,
  "input_hash": "sha256:…", "chains": { "char_a_hair_side_l": { "offsets": [ [[0,0],[0,0],[0,0],[0,0],[0,0]], "…" ] } } }
```
(`offsets` = per frame, per node, offset from the rest node position in parent-local pixels.)

**`timeline.json` — new `camera` track:**
```json
{ "camera": { "projection": "pinhole", "f": 1.0, "move": "truck",
    "interpolation": "catmull-rom",
    "keys": [ {"f": 0, "cam_x": 0, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0},
              {"f": 96, "cam_x": 180, "cam_y": 0, "cam_z": 0, "zoom": 1.0, "roll_deg": 0} ],
    "envelope_ref": "scene_spec.json#camera_intent" } }
```
`3d_scene.json` gains `"camera_track": "timeline.json#camera"` so Three.js/Blender reads the same keys instead of a fixed camera.

### h.5 Summary of Chosen Fixes

| Gap | Chosen fix | AI runs | New contract | Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Camera moves** | *[v3]* Wide plate **stitched from the source shot** (temporal median, LaMa for holes) → Depth Anything V2 Small → 2–3 depth planes + tilted ground card, one shared pinhole camera track; slow ≤10% `truck` only | Once (depth on 1 still; stylize once for live-action) | `camera_intent`, `background_plane`/`ground_card`, `timeline.camera` | Gate 2 coverage test (hard fail) |
| **Secondary motion** | Separate secondary parts on rope/grid meshes, driven by an offset-from-rest Verlet spring chain, baked offline with fixed substeps + seed | None | `type: "secondary"` + `chain`, `secondary_motion.json` | Gate 2 swing test; Gate 3 sliders |
| **Hands & faces** | Holistic/Hand/Face Landmarker → classifier → pre-drawn sprite swaps with hysteresis; Rhubarb lip sync → anime mouth set on 2s | Once (hand & expression sheet generation) | `sprite_swap` parts, `face_hand_tracks.json` | Gate 2 sheet approval; Gate 3 sync |

---

## (i) Layer 0 — Video Intake: 24 fps, Storyboard Frames & Chunking *[v3]*

Layer 0 runs before Layer 1. It turns one reference video into a list of **accepted shots**, each with **storyboard frames**, grouped into **chunks** that are processed one at a time. It is fully local and deterministic.

```mermaid
flowchart LR
    V["Reference video"] --> N["0a. Normalize to project fps (24)"]
    N --> S["0b. Shot detection (PySceneDetect)"]
    S --> C["0c. Camera & background check per shot"]
    C -- "fails" --> R["Rejected shot (reason logged)"]
    C -- "passes" --> K["0d. Storyboard frame picking"]
    K --> Q["0e. Chunk planner -> queue.json"]
    Q --> G0{"Gate 0: Approve shot list, storyboards, chunk plan"}
    G0 --> L1["Layer 1 (one chunk at a time)"]
```

### i.1 Suggestion 1 — Resample to 24 fps (configurable): **Agree, with two changes**

- **Do it:** resample once with FFmpeg's `fps` filter to `project.fps` (default 24) so every frame number in every JSON means the same moment. Anime is often 23.976 fps; resampling to exactly 24 keeps the timeline integer-based (*FFmpeg filter docs not re-fetched in this pass*).
- **Change 1 — don't write every frame as a full-size PNG.** One minute of 1080p at 24 fps is 1,440 frames; as PNGs that is several GB (*estimate*). Decode a **low-res analysis proxy** (e.g. 480p) for detection and landmarks, and extract **full-resolution PNGs only for storyboard frames**.
- **Change 2 — detect anime "on 2s/3s" holds.** Anime often repeats each drawing for 2–3 frames. Record a per-frame `hold_of` index (frame is a duplicate of an earlier one) so motion extraction doesn't read held frames as stops and the output can keep the same timing.

### i.2 Suggestion 2 — "If frame-to-frame difference > x, mark n+1 as a storyboard frame": **Agree for cuts, disagree inside a shot**

**For hard cuts, yes.** Use **PySceneDetect** (BSD-3-Clause) [25]:

- **`AdaptiveDetector`** (default `adaptive_threshold = 3.0`) compares each frame's change score to a rolling average of nearby frames, which cuts false cuts during fast motion [25]. This is the recommended default.
- **`ContentDetector`** (default `threshold = 27.0`, HSV difference) is the simpler fixed-threshold version of your idea [25]. Use it as a cross-check.
- **`HashDetector`** (default `0.35`) ignores color-only changes and helps with anime color flashes [25].
- Set a **minimum shot length of 12 frames (0.5 s at 24 fps)** so anime impact flashes and white-out frames aren't counted as cuts (*starting value, tune on your clips*). Thresholds are editable at Gate 0.

**Inside a shot, a big pixel difference should *not* create a new storyboard frame.** Inside a shot, big differences come from the character moving, and moving the character is the rig's job. If every big move triggers a new Layer 1 image, each new image is a fresh drawing, and the character drifts between them — exactly the problem this engine exists to prevent. So inside a shot, add a storyboard frame only when **the rig cannot reach the pose from the assets it already has**, detected from landmarks, not pixels:

| Trigger (inside a shot) | Signal | Result |
| :--- | :--- | :--- |
| Character turns past ~60° yaw, or shows their back | Face Landmarker transform yaw, or the face is lost while the pose is still tracked | Add a "view key": a new head/torso variant, generated with the shot's first storyboard frame as the style reference |
| A new character or prop enters | The foreground segmentation mask gains a new separate region, or its area jumps | Add a key to cut the newcomer's parts |
| Something hidden is revealed (e.g. a door opens) | Background residual after removing the characters changes | Usually means a non-static background → reject the shot (i.3) |

Everything else — arm swings, walking, head tilts — stays on the same storyboard frame and is animated by the rig. **Default: one storyboard frame per shot** (frame 0, or the sharpest frame in the first 0.5 s, so motion blur doesn't get locked in), plus view keys only when needed.

### i.3 Camera & Background Check (Gate 0 Rejection Rules)

Run per shot on the analysis proxy with OpenCV (Apache-2.0) [32]:

1. **Global camera motion:** estimate frame-to-frame motion of the background (ORB features + RANSAC similarity transform, or `phaseCorrelate` for pure translation), with character pixels masked out by the anime/person segmentation from Layer 2's tool (rembg `isnet-anime` or `u2net_human_seg`) [28].
2. **Accept** if, across the whole shot: cumulative horizontal or vertical translation ≤ **10% of frame width/height**, scale change ≤ **2%**, rotation ≤ **1°** (*starting values, inference*).
3. **Reject as "non-static background"** if, after removing camera motion and the character masks, more than **~5% of background pixels** still change between frames (trees in wind, traffic, water, crowds) (*starting value*). Small looping motion like falling petals is better re-made with Layer 3c shaders anyway.
4. **Log the reason** in `shots.json` (`"rejected": "pan 23% > 10%"`), so the GUI can show why and let the user override with a warning.

### i.4 Three Input Paths

| Source | Layer 1 (look lock) | Layer 3a (motion) | Notes |
| :--- | :--- | :--- | :--- |
| **Anime clip** | The storyboard frame **is** the look. Clean it (denoise compression, optional upscale) — no image generation needed | MediaPipe Pose on drawn characters is **untested** and likely weak; `anime-face-detector` for faces [22]; hands keyed by hand in the GUI | Copyright: see i.5 |
| **Live-action video** | Stylize the storyboard frame to anime with local **img2img + ControlNet LineArt** (FastSD CPU, LCM-LoRA mode) [27] | MediaPipe Holistic works as designed (real people) [19] | Best-supported path |
| **Key animation (genga / line art)** | Color the key drawing with img2img + ControlNet LineArt, or flat-fill + manual color in the GUI | Each key drawing is a pose target; motion between keys is **in-betweening**, which this architecture does not solve yet | Needs a decision from you (open question 1 in (g)) |

### i.5 Copyright on Source Footage

If the reference is someone else's anime, the storyboard frame **is their artwork**, and the cutouts and output are derived from it. That is fine for private tests but not for selling. For commercial output, use footage you shot or own, or your own key animation, and take only **motion** (not the look) from third-party clips. This is not legal advice.

### i.6 Suggestion 3 — Split Long Videos into 1-Minute Chunks: **Agree on chunking, but chunk by shots, not by the minute**

Your concern is right: the longer the job, the more the laptop has to hold and the more the LLM has to read. Two refinements:

- **Never cut inside a shot.** A fixed 60 s boundary usually lands mid-shot, so the two halves get separate storyboard frames and drift apart at the seam. Chunk = **consecutive whole shots**.
- **Budget by frames and storyboard frames, not seconds.** On this laptop a good starting budget is **≤ 720 frames (30 s at 24 fps) or ≤ 8 shots per chunk**, whichever comes first (*inference*: one chunk should finish Layers 2–4 in a sitting, and its proxies fit comfortably in 16 GB RAM). A single shot longer than the budget is split at its lowest-motion frame with a **12-frame overlap** that is cross-faded at the join.
- **Keep the LLM's context small by design.** The LLM never reads frames one by one. It reads `shots.json`, small storyboard thumbnails and the JSON summaries each layer writes. Its context grows with the number of **shots**, not frames, so a chunk of 8 shots costs about the same whether the shots are 2 s or 10 s long.
- **Queue:** the first chunk goes to Layer 1; the rest are written to `queue.json` with status `queued`. Assets approved in earlier chunks (character parts, hand and expression sheets) are **reused** by later chunks with the same character, which keeps them consistent across the whole video.

### i.7 Intake Data Formats

**`shots.json`:**
```json
{ "source": "source/ref.mp4", "source_sha256": "…", "fps": 24, "analysis_res": [854, 480],
  "detector": { "name": "AdaptiveDetector", "adaptive_threshold": 3.0, "min_scene_len": 12 },
  "shots": [
    { "id": "shot_001", "start_f": 0, "end_f": 143, "status": "accepted",
      "camera": { "move": "truck", "pan_pct": [6.2, 0.0], "scale_pct": 0.4, "rot_deg": 0.1 },
      "bg_residual_pct": 1.8, "holds": "on_2s",
      "storyboard": [ { "f": 0, "file": "shots/shot_001/storyboard/f0000.png", "kind": "shot_start" } ] },
    { "id": "shot_002", "start_f": 144, "end_f": 301, "status": "rejected",
      "reason": "pan 23% > 10%" } ] }
```

**`queue.json`:**
```json
{ "budget": { "max_frames": 720, "max_shots": 8 },
  "chunks": [ { "id": "chunk_01", "shots": ["shot_001", "shot_003"], "frames": 312, "status": "in_progress" },
              { "id": "chunk_02", "shots": ["shot_004", "shot_005"], "frames": 655, "status": "queued" } ] }
```

---

## (j) Answers to Your Follow-Up Questions *[v3]*

### j.1 Blender's minimum on a laptop with no GPU — and can Three.js replace it?

Blender's published minimum for Windows/Linux is a **4-core CPU with SSE4.2, 8 GB RAM, and a GPU with 2 GB VRAM and OpenGL 4.3**, with Intel integrated graphics supported from **Broadwell onward** [24]. The ThinkPad E14's i7-10510U is 4 cores / 8 threads with Intel UHD integrated graphics (Comet Lake, newer than Broadwell), and the E14 holds up to 16 GB DDR4 [26], so **Blender will open and run**. It has no dedicated VRAM; the integrated GPU borrows system RAM, so whether it counts as "2 GB VRAM" depends on the driver (*not verified*). In practice the viewport and Eevee will be slow and Cycles CPU renders will take a long time per frame (*inference*). **Yes, Three.js (MIT) [13] can replace Blender for this MVP:** the 3D work is a few rigid props on a keyframed path, a matched camera and a soft shadow catcher, which Three.js does well. Render it headless with Playwright (Apache-2.0) [33] driving Chromium, which uses the Intel GPU through WebGL. On a machine with no working GPU at all, Chrome 141+ no longer falls back to software WebGL automatically; it needs the `--enable-unsafe-swiftshader` switch, meant for exactly this headless case [34]. Keep Blender only as an optional free tool to **model** props and export `.glb`.

### j.2 Do we need 3D physics like Blender's for the current usage?

**No.** In this MVP the 3D layer only carries rigid props (a train, a car) whose motion is a keyframed path, and the backgrounds are static by rule. The only physical-looking motion is hair and cloth, and that is handled by the 2D spring-chain solver in h.2, which is free, deterministic and fast on CPU. Blender's rigid-body and cloth simulations work on 3D meshes that this pipeline doesn't have. Add a small JavaScript physics library later only if you need things like objects falling or colliding; no library was evaluated for this report.

### j.3 Can image generation go through the LLM instead of fal.ai — and which local engines won't run on the E14?

**Claude, the LLM you're using here, can't create raster images**, so it can't replace an image model; it can plan, review frames, write the JSON and drive the local tools. With a reference video as input, most images now come **from the video itself**: an anime clip's storyboard frame is already the look (i.4). Image generation is only needed to **stylize live-action** frames, **color key animation**, and draw **extra sheets** (hands, expressions, view keys). For those, use **FastSD CPU** (MIT) [27], which runs Stable Diffusion LCM / Turbo models on CPU with OpenVINO and supports img2img and ControlNet (Canny, LineArt, Pose, Depth…) in LCM-LoRA mode [27]. Its maintainer reports **1.7 s for a 512×512 SD Turbo image** and **6.3 s for a 768×768 Hyper-SD SDXL image** on an i7-12700 [27]; the E14's 4-core 15 W i7-10510U will be several times slower (*inference*), which is fine for a handful of frames per shot. Check the license of whichever anime checkpoint you load (*not verified per checkpoint*).

**Will not run well on the E14 (16 GB, no dedicated GPU):**

| Engine / model | Why | Use instead |
| :--- | :--- | :--- |
| **FLUX.1 (any variant)** | FastSD CPU reports ~4.5 min per 512×512 FLUX.1-schnell image and **~30 GB system RAM** [27]; the [dev] variants are also non-commercial [9] | SD 1.5 LCM / SD Turbo via FastSD CPU |
| **SDXL at full step counts** | Very slow on CPU and tight on 16 GB (*inference*) | SDXL Turbo / Hyper-SD 1–2 steps, or SD 1.5 LCM |
| **Video diffusion models** | Far beyond a CPU laptop (*inference*) | Not used; the engine renders motion deterministically |
| **Blender Cycles for many frames** | CPU path tracing is slow (*inference*) | Three.js (j.1) |
| **SAM 2 video propagation on long clips** | Heavy on CPU (*inference*) | rembg `isnet-anime` / `u2net_human_seg` on storyboard frames only [28] |
| **Depth Anything V2 Base/Large, Video Depth Anything Base/Large** | Non-commercial license [11], [12], and heavier | Depth Anything V2 **Small** (24.8M params) [11] |

**Runs fine on the E14 (CPU):** FFmpeg, PySceneDetect [25], OpenCV [32], MediaPipe Pose/Hand/Face/Holistic [19]–[21], rembg (ONNX) [28], LaMa through IOPaint (`--device=cpu`) [30], Depth Anything V2 Small [11], Rhubarb [23], PixiJS/Three.js preview on the Intel GPU [13], [15]. BiRefNet via rembg also runs on CPU but is slower; it's fine for a few storyboard frames (*inference*).

### j.4 Where the project files and history should live

Agree — the agent should never scatter files. Ask **once** for a **workspace root** (e.g. `~/AnimeEngine/`), save it in a global config, and from then on create every project inside it automatically. Keep **shared things global** and **each creation's files per project**:

```text
~/AnimeEngine/
├── config.json                 # workspace root, default fps (24), model paths, GUI port
├── models/                     # downloaded weights, shared by all projects (never per project)
├── libraries/                  # reusable assets: approved character parts, hand & expression sheets
└── projects/
    └── 2026-12-14_station-goodbye/
        ├── project.json        # fps, resolution, source hash, tool versions, budget
        ├── history.jsonl       # append-only log: every gate decision, re-roll and parameter change
        ├── source/             # original reference video (read-only) + audio
        ├── intake/             # shots.json, queue.json, analysis proxy
        ├── shots/
        │   └── shot_001/
        │       ├── storyboard/ # full-res storyboard frames (+ stylized versions)
        │       ├── layers/     # cutouts, planes, layers_manifest.json
        │       ├── motion/     # motion_keyframes.json, face_hand_tracks.json, secondary_motion.json
        │       ├── renders/    # proxy previews; final frames go straight to FFmpeg
        │       └── gates/      # gate_0..3 decisions with thumbnails
        └── output/             # encoded videos, one per chunk + the joined master
```

- **History:** every gate approval, re-roll and slider change appends one line to `history.jsonl` (time, gate, inputs hash, files approved, user note). Approved files are **never overwritten**; a redo writes a new version (`v002/`) and the log points at the current one.
- **Versioning:** put the project folder under **Git** for the JSON and text files, and keep large binaries (video, PNGs) out of Git, referenced by their hash (*recommendation; Git's license not re-verified here*).
- **Reuse:** when a character is approved, copy its parts and sheets into `libraries/` so the next project or chunk with the same character starts from them.

---

## Evidence & Sources

| # | Claim | Label | Sources |
| :--- | :--- | :--- | :--- |
| 1 | Meta's SAM 2 (`facebookresearch/sam2`) provides promptable image and video segmentation under the Apache-2.0 license. | Verified | [1] |
| 2 | `ZhengPeng7/BiRefNet` provides high-resolution segmentation and matting models (including `BiRefNet_HR-matting` and `ToonOut` anime extension) under the MIT license, while derivative `briaai/RMBG-2.0` is non-commercial. | Verified | [2] |
| 3 | Google AI Edge MediaPipe Pose Landmarker outputs 33 normalized image and 3D world landmarks for images and video under Apache-2.0 (code) / CC-BY-4.0 (docs). | Verified | [3] |
| 4 | fal.ai bills image models per image or megapixel (normalized to 1MP) and video/3D/compute models by output unit or GPU usage. | Verified | [4] |
| 5 | Reported fal.ai per-unit estimates range from ~$0.003/MP (budget) to ~$0.04–$0.135/image (pro) and ~$0.0011–$0.003 for utility segmentation/inpainting. | Reported | [5], [6] (secondary pricing summaries; live rates vary by model) |
| 6 | Separating Layer 1 (image gen), Layer 2 (matting + clean plate), and Layer 3 (local 2D/3D/shader render) keeps per-frame API costs near zero and prevents temporal drift. | Inference | from 1–4 and the 6 observed *5 Centimeters per Second* test lessons |
| 7 | fal.ai `image-apps-v2/outpaint` expands 0–700 px per side at $0.035/MP; `bria/expand` takes a target canvas under 5000×5000 at $0.04/generation. | Verified | [7], [8] |
| 8 | Bria Expand is trained only on licensed data. | Reported (vendor claim) | [8] |
| 9 | FLUX.1 Fill [dev] is under the FLUX [dev] Non-Commercial License; commercial use of the model needs a BFL license; outputs are stated usable commercially (§2(d)) but §4(a) conflicts. | Verified (conflict unresolved) | [9] |
| 10 | LaMa (`advimman/lama`) is Apache-2.0. | Verified | [10] |
| 11 | Depth Anything V2 Small is Apache-2.0; Base/Large/Giant are CC-BY-NC-4.0. Video Depth Anything Small is Apache-2.0; Base/Large CC-BY-NC-4.0. | Verified | [11], [12] |
| 12 | Three.js and PixiJS are MIT; PixiJS v8 has `MeshRope`, `MeshPlane`, `PerspectiveMesh`, editable `MeshGeometry`. | Verified | [13], [15] |
| 13 | scikit-image is BSD-3-Clause; NumPy uses a BSD-3-style license. | Verified | [14], [16] |
| 14 | Spine physics constraints expose inertia, strength, damping, mass, wind, gravity and a fixed physics FPS; the Spine Runtimes License requires each product user to hold a Spine Editor license. | Verified | [17], [18] |
| 15 | MediaPipe Holistic gives 33 pose + 2×21 hand + 478 face landmarks (+ optional 52 blendshapes); Hand Landmarker gives 21 landmarks with handedness; Face Landmarker gives 478 landmarks, 52 blendshapes and a face transform, all with VIDEO mode. | Verified | [19], [20], [21] |
| 16 | `hysts/anime-face-detector` is MIT and predicts 28 landmarks on near-frontal anime faces. | Verified | [22] |
| 17 | Rhubarb Lip Sync is MIT, outputs mouth shapes A–F (+ G, H, X) as TSV/XML/JSON/DAT; pocketSphinx is English-only, phonetic is language-independent. | Verified | [23] |
| 18 | MediaPipe hand/face models track poorly on drawn anime characters; LaMa is weak at inventing large new scenery; monocular depth is noisy on cel shading. | Inference (untested) | — |
| 19 | Offset-from-rest spring chains with fixed substeps and seeded wind reproduce identical bakes and keep frame 0 equal to the approved first frame. | Inference (design) | from 14 and standard position-based dynamics practice |
| 20 | Blender's minimum (Windows/Linux): 4-core CPU with SSE4.2, 8 GB RAM, GPU with 2 GB VRAM and OpenGL 4.3; Intel integrated graphics from Broadwell. | Verified | [24] |
| 21 | ThinkPad E14 (Intel): i7-10510U 4C/8T (or i7-10710U 6C/12T), Intel UHD graphics, optional AMD Radeon 625 / RX 640, up to 16 GB DDR4-2666. | Verified | [26] |
| 22 | PySceneDetect is BSD-3-Clause; defaults: ContentDetector 27.0, AdaptiveDetector 3.0, HashDetector 0.35, HistogramDetector 0.20, ThresholdDetector 12.0. | Verified | [25] |
| 23 | FastSD CPU is MIT; runs LCM/Turbo SD models on CPU with OpenVINO, img2img and ControlNet (LCM-LoRA mode); 1.7 s SD Turbo 512², 6.3 s Hyper-SD SDXL 768² on an i7-12700; FLUX.1-schnell ~4.5 min and ~30 GB RAM. | Verified (maintainer benchmarks on a different CPU) | [27] |
| 24 | rembg (MIT) ships `isnet-anime`, `u2net_human_seg`, `birefnet-general`; SkyTNT anime-segmentation is Apache-2.0; IOPaint (Apache-2.0) runs LaMa on CPU. | Verified | [28], [29], [30] |
| 25 | Gradio, OpenCV and Playwright are Apache-2.0; stable-diffusion.cpp is MIT. | Verified | [31], [32], [33], [35] |
| 26 | Chrome 141+ removed the automatic SwiftShader software-WebGL fallback; `--enable-unsafe-swiftshader` re-enables it for headless/no-GPU testing. | Verified | [34] |
| 27 | Claude cannot generate raster images. | Verified (first-hand: the model writing this report) | — |
| 28 | Per-frame speeds on the E14, intake thresholds (10% pan, 2% scale, 1° rotation, 5% background residual, 12-frame min shot, 720-frame chunks) and the disk estimate are starting values. | Inference | to be tuned in Phases 0–1 |

### Sources

*[v3] Sources [4]–[8] (fal.ai and Bria) are kept for the history of v1/v2; v3 uses no paid service.*

[1] *facebookresearch/sam2: Segment Anything in Images and Videos*. Meta AI (FAIR) / GitHub. Published 2024 (updated Dec 2024). Accessed 2026-12-14. https://github.com/facebookresearch/sam2  
[2] *ZhengPeng7/BiRefNet: Bilateral Reference for High-Resolution Dichotomous Image Segmentation*. ZhengPeng7 / GitHub. Published 2024 (updated 2025). Accessed 2026-12-14. https://github.com/ZhengPeng7/BiRefNet  
[3] *Pose Landmarker | Google AI Edge*. Google for Developers. Updated 2026-12-03. Accessed 2026-12-14. https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker  
[4] *Pricing — fal, Creative infrastructure for Generative Media*. fal.ai. Published 2026. Accessed 2026-12-14. https://fal.ai/pricing  
[5] *Activepieces / LiteLLM fal.ai pricing summaries* (via web search). Accessed 2026-12-14. (Secondary summaries; live per-model prices should be checked at https://fal.ai/pricing)  
[6] *SAM 2 & LaMa API pricing summaries* (via web search). Accessed 2026-12-14. (Secondary summaries; live per-model prices should be checked at https://fal.ai/pricing)  
[7] *Image Outpaint (`fal-ai/image-apps-v2/outpaint`)*. fal.ai. Accessed 2026-12-14. https://fal.ai/models/fal-ai/image-apps-v2/outpaint  
[8] *Bria Expand Image (`fal-ai/bria/expand`)*. fal.ai. Accessed 2026-12-14. https://fal.ai/models/fal-ai/bria/expand  
[9] *FLUX.1 Fill [dev]* model card. Black Forest Labs / Hugging Face. Accessed 2026-12-14. https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev ; *FLUX [dev] Non-Commercial License v2.0*. Black Forest Labs. Accessed 2026-12-14. https://bfl.ai/legal/non-commercial-license-terms  
[10] *advimman/lama: Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LICENSE: Apache-2.0). GitHub. Accessed 2026-12-14. https://github.com/advimman/lama  
[11] *DepthAnything/Depth-Anything-V2* (README, License section). GitHub. Accessed 2026-12-14. https://github.com/DepthAnything/Depth-Anything-V2  
[12] *DepthAnything/Video-Depth-Anything* (README, LICENSE section) and *depth-anything/Video-Depth-Anything-Small* model card. GitHub / Hugging Face. Accessed 2026-12-14. https://github.com/DepthAnything/Video-Depth-Anything ; https://huggingface.co/depth-anything/Video-Depth-Anything-Small  
[13] *mrdoob/three.js* (LICENSE: MIT). GitHub. Accessed 2026-12-14. https://github.com/mrdoob/three.js  
[14] *scikit-image/scikit-image* (LICENSE.txt: BSD-3-Clause). GitHub. Accessed 2026-12-14. https://github.com/scikit-image/scikit-image  
[15] *Mesh — PixiJS v8 guide*. PixiJS. Accessed 2026-12-14. https://pixijs.com/8.x/guides/components/scene-objects/mesh ; *pixijs/pixijs* (LICENSE: MIT). GitHub. https://github.com/pixijs/pixijs  
[16] *numpy/numpy* (LICENSE.txt, BSD-3-style). GitHub. Accessed 2026-12-14. https://github.com/numpy/numpy  
[17] *Physics constraints — Spine User Guide*. Esoteric Software. Accessed 2026-12-14. https://esotericsoftware.com/spine-physics-constraints  
[18] *Spine Runtimes License Agreement* (last updated 2025-04-05). Esoteric Software / GitHub. Accessed 2026-12-14. https://github.com/EsotericSoftware/spine-runtimes  
[19] *Holistic landmark detection guide | Google AI Edge*. Google for Developers. Updated 2026-10-01. Accessed 2026-12-14. https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker  
[20] *Hand landmarks detection guide | Google AI Edge*. Google for Developers. Updated 2026-12-03. Accessed 2026-12-14. https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker  
[21] *Face landmark detection guide | Google AI Edge*. Google for Developers. Updated 2026-12-03. Accessed 2026-12-14. https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker  
[22] *hysts/anime-face-detector* (README + LICENSE: MIT). GitHub. Accessed 2026-12-14. https://github.com/hysts/anime-face-detector  
[23] *DanielSWolf/rhubarb-lip-sync* (README + LICENSE.md: MIT). GitHub. Accessed 2026-12-14. https://github.com/DanielSWolf/rhubarb-lip-sync  
[24] *Requirements — Blender*. Blender Foundation. Accessed 2026-12-14. https://www.blender.org/download/requirements/ (current requirements; page names no version)  
[25] *PySceneDetect API reference* and *Breakthrough/PySceneDetect* (LICENSE: BSD-3-Clause). Accessed 2026-12-14. https://scenedetect.com/api ; https://github.com/Breakthrough/PySceneDetect  
[26] *ThinkPad E14 — PSREF specifications*. Lenovo. Last modified 2022-08-31. Accessed 2026-12-14. https://psref.lenovo.com/syspool/Sys/PDF/ThinkPad/ThinkPad_E14/ThinkPad_E14_Spec.html  
[27] *rupeshs/fastsdcpu: Fast stable diffusion on CPU and AI PC* (README; LICENSE: MIT). GitHub. Accessed 2026-12-14. https://github.com/rupeshs/fastsdcpu  
[28] *danielgatis/rembg* (README models list; LICENSE.txt: MIT). GitHub. Accessed 2026-12-14. https://github.com/danielgatis/rembg  
[29] *SkyTNT/anime-segmentation* (LICENSE: Apache-2.0). GitHub. Accessed 2026-12-14. https://github.com/SkyTNT/anime-segmentation  
[30] *Sanster/IOPaint* (README: CPU support, `--device=cpu`; LICENSE: Apache-2.0). GitHub. Accessed 2026-12-14. https://github.com/Sanster/IOPaint  
[31] *gradio-app/gradio* (LICENSE: Apache-2.0). GitHub. Accessed 2026-12-14. https://github.com/gradio-app/gradio  
[32] *opencv/opencv* (LICENSE: Apache-2.0, 4.x branch). GitHub. Accessed 2026-12-14. https://github.com/opencv/opencv  
[33] *microsoft/playwright* (LICENSE: Apache-2.0). GitHub. Accessed 2026-12-14. https://github.com/microsoft/playwright  
[34] *Intent to Remove: SwiftShader Fallback* (blink-dev, 2025-02-13, with follow-ups on Chrome 141 rollout) and *Using Chromium with SwiftShader* (Chromium docs). Accessed 2026-12-14. https://groups.google.com/a/chromium.org/g/blink-dev/c/yhFguWS_3pM ; https://chromium.googlesource.com/chromium/src.git/+/lkgr-ios-internal/docs/gpu/swiftshader.md  
[35] *leejet/stable-diffusion.cpp* (LICENSE: MIT). GitHub. Accessed 2026-12-14. https://github.com/leejet/stable-diffusion.cpp  
