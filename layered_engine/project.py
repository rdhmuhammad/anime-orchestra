"""Projects: one folder per creation, with project.json settings and an append-only history.jsonl.

Spec: wiki patterns/workspace/project-layout-and-history, patterns/contracts/intake-json.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path

from layered_engine import workspace
from layered_engine.errors import UserError

PROJECT_DIRS = ("source", "intake", "shots", "output")
SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# Starting values from the report; tune in Phase 0 and record changes in the wiki.
DEFAULT_SETTINGS = {
    "fps": 24,
    "analysis_height": 480,
    "max_output_height": 1080,
    "rejected_shots": "keep_source",   # Gate 0 answer Q4: rejected shots stay in the edit as plain source cuts
    "overlay_masks": [],               # burned-in logos/captions: [{"x":0,"y":0,"w":0,"h":0,"frames":[a,b]|null}], fractions of the frame
    "chunk_budget": {"max_frames": 720, "max_shots": 8, "split_overlap_frames": 12},
    "intake": {
        "detector": {"name": "AdaptiveDetector", "adaptive_threshold": 3.0, "min_scene_len": 12,
                     "hash_threshold": 0.35},
        "camera": {"max_pan_pct": 10.0, "max_scale_pct": 2.0, "max_rot_deg": 1.0, "max_bg_residual_pct": 5.0},
        "storyboard": {"search_frames": 12, "thumb_size": 320},
    },
}


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_project(project_dir: Path) -> dict:
    path = Path(project_dir) / "project.json"
    if not path.is_file():
        raise UserError(f"{project_dir} is not a project (no project.json)")
    return json.loads(path.read_text(encoding="utf-8"))


def save_project(project_dir: Path, data: dict) -> None:
    path = Path(project_dir) / "project.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_event(project_dir: Path, event: str, **fields) -> dict:
    """Append one line to history.jsonl. Never rewrites earlier lines."""
    record = {"time": now_iso(), "event": event, **fields}
    with open(Path(project_dir) / "history.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_history(project_dir: Path) -> list[dict]:
    path = Path(project_dir) / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def create_project(video: str | Path, name: str, root: Path | None = None, date: str | None = None) -> Path:
    video = Path(video)
    if not video.is_file():
        raise UserError(f"video not found: {video}")
    if not SLUG_RE.match(name):
        raise UserError(f"project name must be lowercase-hyphenated (got {name!r})")
    root = root or workspace.resolve_workspace()
    config = workspace.load_config(root)
    date = date or datetime.date.today().isoformat()
    project_dir = workspace.projects_dir(root) / f"{date}_{name}"
    if project_dir.exists():
        raise UserError(f"project already exists: {project_dir}")
    for sub in PROJECT_DIRS:
        (project_dir / sub).mkdir(parents=True)

    source = project_dir / "source" / video.name
    shutil.copy2(video, source)
    os.chmod(source, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)  # read-only: the source is never modified
    digest = sha256_file(source)

    settings = copy.deepcopy(DEFAULT_SETTINGS)
    settings["fps"] = config.get("fps", settings["fps"])
    data = {
        "version": 1,
        "name": name,
        "created": now_iso(),
        **settings,
        "source": {"file": f"source/{video.name}", "sha256": digest, "original_path": video.resolve().as_posix()},
    }
    save_project(project_dir, data)
    append_event(project_dir, "project_created", inputs_hash=f"sha256:{digest}", files=[data["source"]["file"]])
    return project_dir


def resolve_project(arg: str | Path) -> Path:
    """Accept a path to a project folder, or a folder name inside the workspace's projects dir."""
    path = Path(arg)
    if (path / "project.json").is_file():
        return path.resolve()
    candidate = workspace.projects_dir(workspace.resolve_workspace()) / str(arg)
    if (candidate / "project.json").is_file():
        return candidate
    raise UserError(f"no project at {arg}")


def register(sub) -> None:
    pr = sub.add_parser("project", help="Create or list projects")
    pr_sub = pr.add_subparsers(dest="project_command", metavar="<action>", required=True)
    new = pr_sub.add_parser("new", help="Create a project from a reference video")
    new.add_argument("video")
    new.add_argument("--name", required=True, help="lowercase-hyphenated slug, e.g. station-goodbye")
    new.set_defaults(func=lambda a: print(f"Project created: {create_project(a.video, a.name)}"))
    ls = pr_sub.add_parser("list", help="List projects in the workspace")
    ls.set_defaults(func=_list)


def _list(args) -> None:
    pdir = workspace.projects_dir(workspace.resolve_workspace())
    for p in sorted(pdir.iterdir()):
        if (p / "project.json").is_file():
            print(p.name)
