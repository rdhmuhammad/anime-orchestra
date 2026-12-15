# Source: Layered AI Video & Animation Engine Report v3

**Summary**: Summary of the v3 architecture report (2026-12-14) that defines the whole engine: a reference video drives a staged, gated pipeline that locks the look once and then renders motion deterministically, all free, local and CPU-only on a ThinkPad E14.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md`
**Last updated**: 2026-12-14

---

## What the report says

- **Core idea:** separate *look lock* (Layer 1), *asset extraction + clean plate* (Layer 2) and *deterministic hybrid rendering* (Layers 3–4). AI touches one frame per shot before Gate 2; everything after is replay of locked assets, so there is no frame-to-frame drift. See [[concepts/pipeline-overview]].
- **v3 changes:** the reference video now supplies both the storyboard frames and the motion ([[decisions/reference-video-drives-mvp]]); every tool must be free, permissively licensed and run on a 4-core laptop with no GPU ([[decisions/free-local-only-stack]], [[concepts/hardware-target]]); a new Layer 0 intake with Gate 0 ([[concepts/layer-0-video-intake]]).
- **Confidence:** tool licenses are verified against primary sources; the fixes in §(h) and all thresholds are design proposals and starting values, to be tuned in Phases 0–1. Speeds on the E14 are estimates.

## Section map

| Report section | Wiki pages |
| :--- | :--- |
| (0) Goal, constraints, answers | [[decisions/free-local-only-stack]], [[decisions/reference-video-drives-mvp]], [[decisions/gradio-gate-gui]] |
| (a) Architecture & layers | [[concepts/pipeline-overview]] and one page per layer |
| (b) Data formats | [[patterns/contracts/intake-json]], [[patterns/contracts/layers-manifest]], [[patterns/contracts/motion-json]], [[patterns/contracts/timeline-json]], [[patterns/assets/cutout-alpha-rules]] |
| (c) Gates | [[concepts/approval-gates]] |
| (d) Tooling | [[concepts/tool-stack]] |
| (e) Failure modes | [[concepts/failure-modes]] |
| (f) MVP build order | [[concepts/mvp-build-order]] (tasks in [[tasks/backlog]]) |
| (g) Open questions | [[concepts/open-questions]] |
| (h.1) Camera moves | [[concepts/multiplane-camera]], [[patterns/rendering/pinhole-multiplane-projection]], [[decisions/stitch-pan-plate-from-source]] |
| (h.2) Secondary motion | [[concepts/secondary-motion]], [[patterns/motion/offset-from-rest-verlet]], [[decisions/own-verlet-solver-instead-of-spine]] |
| (h.3) Hands & faces | [[concepts/hands-faces-lip-sync]], [[patterns/motion/sprite-swap-hysteresis]], [[patterns/motion/rhubarb-mouth-mapping]] |
| (i) Layer 0 intake | [[concepts/layer-0-video-intake]], [[patterns/intake/shot-detection]], [[patterns/intake/hold-detection]], [[patterns/intake/camera-background-check]], [[patterns/intake/storyboard-frame-picking]], [[patterns/intake/chunk-planner]], [[concepts/input-paths]] |
| (j) Follow-up answers | [[decisions/threejs-instead-of-blender]], [[decisions/llm-as-orchestrator-only]], [[concepts/hardware-target]], [[patterns/workspace/project-layout-and-history]] |

## Open questions carried forward

Four questions in §(g) still need the user's answer; see [[concepts/open-questions]].

## Related pages

- [[concepts/pipeline-overview]]
- [[concepts/mvp-build-order]]
- [[index]]
