"""Adapter: the engine's stylize command contract -> FastSD CPU's own Python API (task TASK-022).

Run it with FastSD CPU's own interpreter (it imports FastSD's modules):

    <fastsd>/env/Scripts/python.exe fastsd_run.py --fastsd <fastsd> --controlnet control_v11p_sd15_lineart_fp16.safetensors
            INPUT CONTROL OUTPUT PROMPT STRENGTH STEPS WIDTH HEIGHT

Why not `src/app.py --img2img`: its CLI branch generates the image but never saves it (checked against the cloned
version: `context.save_images` is not called outside the GUI/web paths), and it has no output option. So this does what
that branch does and writes the first image to OUTPUT itself. ControlNet works only in FastSD's LCM-LoRA mode (PyTorch),
not in its OpenVINO mode, so this always runs LCM-LoRA: base checkpoint + LCM-LoRA + ControlNet LineArt.
"""

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fastsd", required=True, help="FastSD CPU folder (with src/app.py)")
    ap.add_argument("--base-model", default="Lykon/AnyLoRA")
    ap.add_argument("--lcm-lora", default="latent-consistency/lcm-lora-sdv1-5")
    ap.add_argument("--controlnet", default=None, help="file name inside <fastsd>/controlnet_models")
    ap.add_argument("--conditioning", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("input")
    ap.add_argument("control")
    ap.add_argument("output")
    ap.add_argument("prompt")
    ap.add_argument("strength", type=float)
    ap.add_argument("steps", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("height", type=int)
    a = ap.parse_args()
    root = Path(a.fastsd).resolve()
    os.chdir(root / "src")
    sys.path.insert(0, str(root / "src"))

    from PIL import Image

    from backend.controlnet import controlnet_settings_from_dict
    from backend.models.lcmdiffusion_setting import DiffusionTask
    from models.interface_types import InterfaceType
    from state import get_context, get_settings

    context = get_context(InterfaceType.CLI)
    config = get_settings().settings
    s = config.lcm_diffusion_setting
    s.use_openvino = False
    s.use_lcm_lora = True
    s.lcm_lora.base_model_id = a.base_model
    s.lcm_lora.lcm_lora_id = a.lcm_lora
    s.prompt = a.prompt
    s.negative_prompt = ""
    s.image_width, s.image_height = a.width, a.height
    s.guidance_scale = 1.0
    s.inference_steps = a.steps
    s.strength = a.strength
    s.number_of_images = 1
    s.use_seed, s.seed = True, a.seed
    s.lora.enabled = False
    s.use_safety_checker = False
    s.init_image = Image.open(a.input).convert("RGB")
    s.diffusion_task = DiffusionTask.image_to_image.value
    s.controlnet = None
    if a.controlnet:
        controlnet_settings_from_dict(s, {"controlnet": [{
            "enabled": True, "conditioning_scale": a.conditioning,
            "adapter_path": str(root / "controlnet_models" / a.controlnet), "control_image": a.control}]})
    images = context.generate_text_to_image(settings=config, device="cpu", save_config=False)
    if not images:
        sys.stderr.write(f"FastSD CPU produced no image: {context.error or 'unknown error'}\n")
        return 3
    images[0].save(a.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
