"""0a — resample once to project fps and build the low-res analysis proxy (task TASK-004).

Spec: wiki decisions/resample-to-project-fps-with-proxy. Full-resolution frames are only ever pulled one at a
time with `source_frame()` (for storyboard frames); no frame sequences are written to disk.
"""

from __future__ import annotations

import platform
from pathlib import Path

import numpy as np

from layered_engine import media
from layered_engine.project import append_event, load_project, resolve_project, save_project

PROXY_NAME = "intake/proxy.mp4"


def tool_versions() -> dict:
    import cv2
    import scenedetect

    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "scenedetect": scenedetect.__version__, "ffmpeg": media.ffmpeg_version()}


def make_proxy(project_dir: Path, force: bool = False) -> dict:
    """Write intake/proxy.mp4 at project fps, height <= analysis_height. Returns the proxy info."""
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    source = project_dir / proj["source"]["file"]
    proxy = project_dir / PROXY_NAME
    fps = int(proj["fps"])
    height = int(proj["analysis_height"])
    if proxy.is_file() and not force and proj.get("proxy", {}).get("source_sha256") == proj["source"]["sha256"]:
        return proj["proxy"]

    src_info = media.probe(source)
    target_h = min(height, src_info["height"])
    media.run_ffmpeg([
        "-i", str(source), "-an",
        "-vf", f"fps={fps},scale=-2:{target_h}:flags=area",
        # all-intra-ish GOP keeps random access cheap for later per-shot reads
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-g", str(fps), "-pix_fmt", "yuv420p",
        str(proxy),
    ])
    p_info = media.probe(proxy)
    proxy_info = {"file": PROXY_NAME, "fps": fps, "width": p_info["width"], "height": p_info["height"],
                  "frames": p_info["frames"], "source_sha256": proj["source"]["sha256"]}
    proj["source_info"] = src_info
    proj["proxy"] = proxy_info
    proj["tool_versions"] = tool_versions()
    save_project(project_dir, proj)
    append_event(project_dir, "intake_normalize", inputs_hash=f"sha256:{proj['source']['sha256']}",
                 files=[PROXY_NAME], fps=fps, frames=proxy_info["frames"])
    return proxy_info


def source_frame(project_dir: Path, frame: int) -> np.ndarray:
    """Full-resolution source frame for project-timeline frame `frame`, BGR.

    The proxy's fps filter maps each output time f/fps to the *nearest* source frame, while an accurate seek
    returns the first frame at or after the seek time; seeking half a source frame early makes them agree.
    """
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    src_fps = proj.get("source_info", {}).get("fps") or proj["fps"]
    t = max(0.0, frame / proj["fps"] - 0.5 / src_fps)
    return media.extract_frame(project_dir / proj["source"]["file"], t)


def add_cli(steps) -> None:
    p = steps.add_parser("normalize", help="0a: resample to project fps and write the analysis proxy")
    p.add_argument("project")
    p.add_argument("--force", action="store_true")

    def run(args):
        info = make_proxy(resolve_project(args.project), force=args.force)
        print(f"Proxy: {info['file']} {info['width']}x{info['height']} @ {info['fps']} fps, {info['frames']} frames")

    p.set_defaults(func=run)
