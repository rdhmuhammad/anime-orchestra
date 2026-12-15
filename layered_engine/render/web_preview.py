"""Writes the browser preview folder for an articulated character (task TASK-025).

The viewer itself is web/preview/ (plain HTML + Canvas 2D, no dependency); this module only gathers the images and the
keyframes next to it as a `data.js`, so the page opens straight from disk (no server, no fetch).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[2] / "web" / "preview"


def write(out_dir: Path, rig_data: dict, motion: dict, char_id: str, parts_folder: Path, plate_file: Path | None,
          fps: float) -> dict:
    out_dir = Path(out_dir)
    assets = out_dir / "assets"
    assets.mkdir(exist_ok=True)
    for name in ("index.html", "rig.js"):
        shutil.copy2(WEB_DIR / name, out_dir / name)
    bg = None
    if plate_file and Path(plate_file).is_file():
        shutil.copy2(plate_file, assets / "bg_plate.png")
        bg = "assets/bg_plate.png"
    parts = {}
    for p, info in rig_data["parts"].items():
        shutil.copy2(Path(parts_folder) / info["file"], assets / info["file"])
        parts[p] = {"file": f"assets/{info['file']}", "pivot_xy": info["pivot_xy"], "parent": info["parent"],
                    "rest_angle_deg": info["rest_angle_deg"], "cap_radius": info["cap_radius"]}
    data = {"fps": fps, "size": list(rig_data["size"]), "background": bg, "restRoot": rig_data["doc"]["rest_root"],
            "zOrder": [p for p in ("thigh_r", "shin_r", "upper_arm_r", "forearm_r", "torso", "thigh_l", "shin_l", "head",
                                   "upper_arm_l", "forearm_l") if p in parts],
            "parts": parts, "durationFrames": motion["duration_frames"],
            "channels": motion["characters"][char_id]["channels"]}
    (out_dir / "data.js").write_text("window.RIG = " + json.dumps(data) + ";\n", encoding="utf-8")
    return {"entry": "index.html", "files": ["index.html", "rig.js", "data.js"]}
