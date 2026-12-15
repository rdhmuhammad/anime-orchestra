# Stylize a Live-Action Frame (FastSD CPU)

**Summary**: How a live-action storyboard frame becomes an anime-style `first_frame.png` on CPU: size rules, the OpenCV LineArt control, the pluggable generator command, the recorded checkpoint licence and the time budget — and what was and was not verified.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(a), §(d), §(i.4); implementation notes 2026-12-15 (TASK-022)
**Last updated**: 2026-12-15

---

## What runs (`layered_engine/look/stylize.py`, `lve stylize <project> <shot>`)

1. The shot's storyboard frame is scaled down to at most **768 px** on the long side, both sides a multiple of 8 (never scaled up).
2. The **LineArt control** is made here, not by the model: bilateral blur, adaptive threshold, 2 px opening, white lines on black. The structure of the shot is fixed by the real frame.
3. A **backend** turns frame + control + prompt into the stylized image:
   - `fastsd`: FastSD CPU (MIT; OpenVINO, LCM-LoRA, img2img + ControlNet LineArt) is a separate program, so it is driven as a **command template** (`--command` or `LVE_FASTSD_CMD`) with `{input} {control} {output} {prompt} {strength} {steps} {width} {height}`. The engine does not hard-code another program's command line, which changes between releases. Use forward slashes in the template.
   - `cartoon`: no model, flat colour + ink lines. A stand-in so the rest of the pipeline can be exercised; its record says "not the anime look".
4. Output `shots/<id>/look/stylized_vNNN/`: `first_frame.png`, `control_lineart.png`, `stylize.json`; history event `look_stylize`. A redo writes the next version.

## Licence rule (acceptance: checkpoint licence recorded)

A generator run is **refused** unless `--checkpoint` and `--license` are given; both go into `stylize.json` (+ optional `--license-url`). The licence is read by a person on the model's page: the engine holds no table of licences it cannot verify offline. Rule from [[decisions/free-local-only-stack]]: unknown means do not use.

## Time budget (acceptance: 768 px in a few minutes at most)

`stylize.json` stores `seconds` of the generator call, the `budget_seconds` (300) and `within_budget`. Defaults: strength 0.6 (lower keeps more of the photograph), 4 LCM steps.

## Real run (2026-12-15)

FastSD CPU cloned to `D:/personal/fastsdcpu` (MIT, outside the repo), its own Python 3.11 env (torch 2.15 CPU, diffusers, openvino). Checkpoints, all downloaded on first use: base `Lykon/AnyLoRA` (anime SD 1.5; HF card licence `creativeml-openrail-m`), `latent-consistency/lcm-lora-sdv1-5` (`openrail++`), ControlNet v1.1 LineArt fp16 from `comfyanonymous/ControlNet-v1-1_fp16_safetensors` (723 MB; the original `lllyasviel/ControlNet-v1-1` card says `openrail`). About 7 GB in the Hugging Face cache.

Findings that shaped the adapter (`layered_engine/look/fastsd_run.py`, run with FastSD's own Python):
- **ControlNet does not work in FastSD's OpenVINO mode**, only in LCM-LoRA (PyTorch) mode, so "OpenVINO + LineArt" from the plan is not available; the adapter runs LCM-LoRA + LineArt.
- **`src/app.py --img2img` generates but never saves** (the CLI branch never calls `save_images`) and has no output option, so the adapter calls FastSD's Python API and saves the image itself.
- Template used: `<fastsd>/env/Scripts/python.exe <repo>/layered_engine/look/fastsd_run.py --fastsd <fastsd> --controlnet control_v11p_sd15_lineart_fp16.safetensors {input} {control} {output} {prompt} {strength} {steps} {width} {height}` in `LVE_FASTSD_CMD`.

Result on the real tram clip's storyboard frame: 768x432, strength 0.6, 4 steps (2 actually run), **117 s including model load** on this CPU (about 22 s per step; within the 300 s budget). The frame keeps the scene's structure (crossing, sign, sea, the woman's hair) and takes an anime look (flat colours, ink lines); small background figures become rough, and the TikTok watermark is redrawn (a Gate 0 overlay mask should remove it before stylizing). `stylize.json` holds the three licences. Visual quality has been judged by eye on one frame only. Whether a 12 GB-class machine such as the target E14 matches this time was not measured separately; this machine is the dev box.

**Licence note:** all three checkpoints are OpenRAIL-family licences (free, local, with use restrictions), not MIT/BSD/Apache. [[decisions/free-local-only-stack]] says tools; models under OpenRAIL are a decision for the user to accept or replace.

## Verified

Unit tests (`tests/test_stylize.py`) for the plumbing, plus the real run above.

## Related pages

- [[concepts/layer-1-look-lock]]
- [[concepts/input-paths]]
- [[concepts/hardware-target]]
- [[patterns/assets/cutout-alpha-rules]]
