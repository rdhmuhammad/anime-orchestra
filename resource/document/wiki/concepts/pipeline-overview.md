# Pipeline Overview

**Summary**: The engine is a strictly staged pipeline — intake, look lock, asset extraction, deterministic rendering, composite and encode — where downstream layers only transform, deform or composite locked upstream assets and never regenerate their pixels.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(a), §(h) intro
**Last updated**: 2026-12-14

---

## The rule that drives everything

AI runs **once, on one frame per shot, before Gate 2**. Everything after Gate 2 is **deterministic replay** of locked assets. This kills the frame-to-frame drift that video diffusion produces and keeps per-frame cost near zero.

## Flow

```mermaid
flowchart TD
    V0["Reference video"] --> L0["Layer 0: Intake"] --> G0{"Gate 0"}
    G0 -- "next chunk" --> L1["Layer 1: Look lock per storyboard frame"] --> G1{"Gate 1"}
    G1 --> L2A["2a Cutouts"] & L2B["2b Clean plate"]
    L2A --> L2C["2c Part split, pivots, secondary parts, hand/expression sheets"]
    L2B --> L2D["2d Pan plate + depth planes"]
    L2C & L2D --> G2{"Gate 2"}
    G2 --> L3A["3a Pose/hand/face + lip sync"] & L3B["3b 3D props"] & L3C["3c Shader FX"]
    L3A --> L3E["3e Secondary motion bake"] --> L3D["3d 2D character render"]
    L3A --> L3D
    L3B & L3C & L3D & L2D --> COMP["Layer 4 compositor"] --> G3{"Gate 3"} --> ENC["FFmpeg encode"]
    ENC -- "more chunks in queue.json" --> L1
```

## Layers

| Layer | Purpose | Key output | Page |
| :--- | :--- | :--- | :--- |
| 0 Intake | fps, shots, rejects, storyboard frames, chunks | `shots.json`, `queue.json` | [[concepts/layer-0-video-intake]] |
| 1 Look lock | lock composition, palette, design per storyboard frame | `first_frame.png`, `scene_spec.json` | [[concepts/layer-1-look-lock]] |
| 2a–2c Cutouts & clean plate | separate movable parts, fill the hidden background | RGBA parts, `bg_plate.png`, `layers_manifest.json` | [[concepts/layer-2-cutouts-and-clean-plate]] |
| 2d Plates & depth | wide pan plate + 2–3 depth planes | `planes/*.png` | [[concepts/multiplane-camera]] |
| 3a Motion | joint motion, hand/face signals, lip sync | `motion_keyframes.json`, `face_hand_tracks.json` | [[concepts/layer-3a-motion-extraction]], [[concepts/hands-faces-lip-sync]] |
| 3e Secondary | hair/cloth spring chains, baked | `secondary_motion.json` | [[concepts/secondary-motion]] |
| 3b 3D props | rigid solids + soft shadow catcher | `3d_<id>_####.png`, shadow pass | [[concepts/layer-3b-3d-props]] |
| 3c FX | petals, ripples, glow | `fx_<id>_####.png` or live shader | [[concepts/layer-3c-procedural-fx]] |
| 4 Composite & encode | z-order stack, colour match, FFmpeg | `output.mp4` | [[concepts/layer-4-composite-and-encode]] |

Contracts between layers are human-readable JSON + straight-alpha PNGs so any tool can be swapped (see [[patterns/contracts/layers-manifest]], [[patterns/contracts/timeline-json]]). Humans approve at four gates ([[concepts/approval-gates]]).

## Related pages

- [[sources/layered-ai-video-engine-report-v3]]
- [[concepts/approval-gates]]
- [[concepts/tool-stack]]
- [[concepts/mvp-build-order]]
- [[decisions/llm-as-orchestrator-only]]
