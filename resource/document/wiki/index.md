# Wiki Index

Grouped table of contents for the Layered AI Video & Animation Engine. One line per page. Start at [[concepts/pipeline-overview]]; the build plan is [[concepts/mvp-build-order]] and the work is on [[tasks/backlog]].

## Sources

- [[sources/layered-ai-video-engine-report-v3]] — Summary and section map of the v3 architecture report (2026-12-14).

## Concepts

### Architecture
- [[concepts/pipeline-overview]] — Staged pipeline, layer table, the "AI once, then replay" rule.
- [[concepts/approval-gates]] — Gates 0–3: what the user checks and may edit at each (all four built).
- [[concepts/mvp-build-order]] — Phases 0–4 with their done tests.
- [[concepts/open-questions]] — Unanswered user decisions and working assumptions.

### Layers
- [[concepts/layer-0-video-intake]] — fps, shots, rejects, storyboard frames, chunks; Gate 0.
- [[concepts/layer-1-look-lock]] — Clean or stylize the storyboard frame; camera intent.
- [[concepts/layer-2-cutouts-and-clean-plate]] — Cutouts, clean plate, part split, hard Gate 2 contract.
- [[concepts/multiplane-camera]] — Layer 2d stitched pan plate + depth planes (built: `lve depthplanes`), one camera.
- [[concepts/layer-3a-motion-extraction]] — MediaPipe pose → spline keyframes.
- [[concepts/secondary-motion]] — Layer 3e hair/cloth spring chains, baked.
- [[concepts/hands-faces-lip-sync]] — Sprite swaps for hands/eyes/mouth; Rhubarb lip sync.
- [[concepts/layer-3b-3d-props]] — Three.js rigid props + soft tinted shadow catcher.
- [[concepts/layer-3c-procedural-fx]] — GLSL petals, ripples, glow (petals and glow built: `lve fx`).
- [[concepts/layer-4-composite-and-encode]] — Z-order compositor piping into FFmpeg; per-chunk encode and join and the compositor (built; characters are still cards).

### Constraints & references
- [[concepts/input-paths]] — Anime vs live-action vs key animation routes; copyright.
- [[concepts/hardware-target]] — ThinkPad E14 limits; what won't run and what does.
- [[concepts/tool-stack]] — Free tool and license per layer.
- [[concepts/failure-modes]] — 16 failures and the fix adopted for each.

## Decisions

- [[decisions/free-local-only-stack]] — MIT/BSD/Apache tools only, all local.
- [[decisions/reference-video-drives-mvp]] — The video supplies look and motion.
- [[decisions/resample-to-project-fps-with-proxy]] — 24 fps once; 480p proxy; full-res only for storyboards.
- [[decisions/one-storyboard-frame-per-shot]] — No pixel-diff keys inside a shot.
- [[decisions/keep-rejected-shots-as-source-cuts]] — Rejected shots stay in the edit as plain source footage.
- [[decisions/mask-burned-in-overlays]] — Logos/captions declared as mask rectangles, inpainted from the plate.
- [[decisions/big-movers-become-3d-props]] — Large rigid movers (tram, box) flagged at intake, rendered as 3D props.
- [[decisions/lama-onnx-instead-of-iopaint]] — LaMa as ONNX on onnxruntime; IOPaint would break the GUI's packages.
- [[decisions/mediapipe-in-its-own-environment]] — MediaPipe's OpenCV build clashes with the engine's: run it as a worker in a separate Python.
- [[decisions/reject-heavy-camera-and-moving-backgrounds]] — ≤10% pan, ≤2% zoom, ≤1° rotation, ≤5% residual.
- [[decisions/chunk-by-shots]] — Whole-shot chunks ≤720 frames / ≤8 shots.
- [[decisions/splines-not-smoothstep]] — Catmull-Rom for joints; step only for sprite swaps.
- [[decisions/stitch-pan-plate-from-source]] — Temporal-median stitching from the camera-check path; LaMa only for never-seen pixels.
- [[decisions/threejs-instead-of-blender]] — Headless Three.js via Playwright.
- [[decisions/own-verlet-solver-instead-of-spine]] — In-house deterministic solver.
- [[decisions/gradio-gate-gui]] — One local Gradio app for all gates (four tabs, built).
- [[decisions/llm-as-orchestrator-only]] — LLM reads JSON/thumbnails; local tools make pixels.

## Patterns

### Intake
- [[patterns/intake/shot-detection]] — AdaptiveDetector + HashDetector, min shot 12 frames.
- [[patterns/intake/hold-detection]] — `hold_of` for anime on 2s/3s.
- [[patterns/intake/camera-background-check]] — Masked global motion + residual → accept/reject.
- [[patterns/intake/storyboard-frame-picking]] — Sharpest frame in first 0.5 s; view-key triggers.
- [[patterns/intake/chunk-planner]] — Budgeted whole-shot chunks, long-shot split with overlap.

### Look
- [[patterns/look/stylize-live-action-frame]] — FastSD CPU command backend, OpenCV LineArt control, recorded checkpoint licence, time budget.

### Assets & rendering
- [[patterns/assets/part-split-and-overlap-caps]] — Nearest-bone cuts from pose landmarks, rounded overlap caps, ±45° joint gap test.
- [[patterns/rendering/articulated-render-and-preview]] — Forward-kinematics renderer, smoothness and joint checks, Canvas 2D preview.
- [[patterns/assets/cutout-alpha-rules]] — Straight alpha, soft edges, decontamination, overlap caps.
- [[patterns/assets/static-shift-test]] — Phase 1 done test: leftover and halo measures, controls, results.
- [[patterns/assets/clean-plate-inpainting]] — Hole definition, LaMa crops, only-the-hole-changes, mirrored-mask bug.
- [[patterns/rendering/pinhole-multiplane-projection]] — Projection math, move types, coverage test.
- [[patterns/rendering/three-prop-camera-match-and-shadow]] — Headless Three.js prop: same pinhole as the planes, ground lock, plate-coloured soft shadow, layering.
- [[patterns/rendering/chunk-encode-and-join]] — `lve encode` / `lve join`: frames piped into FFmpeg per chunk, 12-frame cross-fade of split shots, rejected shots as source, exact frame count, peak memory in every report (`--layered` renders from the layers).
- [[patterns/rendering/shot-compositor]] — Planes, character cards, prop and FX passes far to near under one camera; `LayeredFrames` for the encode; the composite preview Gate 3 reviews (built: `lve compose-preview`).
- [[patterns/rendering/phase4-done-test]] — `lve done-test`: 30 s chunk end to end, peak memory, character reuse in chunk 2; measured on a 41 s synthetic clip (passed).
- [[patterns/rendering/shader-fx-petals-glow]] — Seeded petals + lamp glow in headless WebGL2: stateless hash, deterministic, depth_z parallax (built: `lve fx`).

### Motion
- [[patterns/motion/pose-to-spline-keyframes]] — Landmarks → local joint angles → Catmull-Rom keys; MediaPipe worker.
- [[patterns/motion/offset-from-rest-verlet]] — Deterministic offset-from-rest spring chain (built: `lve secondary`).
- [[patterns/motion/sprite-swap-hysteresis]] — Nearest-sprite classifier with 20% / 3-frame hysteresis (built, with seeded blinks).
- [[patterns/motion/rhubarb-mouth-mapping]] — Rhubarb A–X → anime mouths on 2s (built: `lve facehand`).

### Gates
- [[patterns/gates/gates-1-3-checks-and-versions]] — Gates 1–3: checks that block approval, versioned records, the camera intent/scene spec, Gate 3 tweaks (built).

### Contracts
- [[patterns/contracts/intake-json]] — project.json, shots.json, queue.json, history.jsonl.
- [[patterns/contracts/layers-manifest]] — layers_manifest.json types and fields.
- [[patterns/contracts/motion-json]] — motion_keyframes, face_hand_tracks, secondary_motion (all three built and validated).
- [[patterns/contracts/timeline-json]] — timeline.json camera track, scene_spec, 3d_scene, fx_scene (built).

### Workspace
- [[patterns/workspace/project-layout-and-history]] — Workspace/project folders, history log, versioning.
- [[patterns/workspace/character-library]] — Publish a Gate 2-approved character once, reuse it in later shots and chunks (built: `lve library`).

## Tasks

- [[tasks/backlog]] — Task board (generated); every task links to the pages it implements.
- [[log]] — Append-only change log.
