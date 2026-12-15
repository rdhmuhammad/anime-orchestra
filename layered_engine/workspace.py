"""Workspace root: asked for once, remembered globally, holds shared models/libraries and all projects.

Spec: wiki patterns/workspace/project-layout-and-history.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from layered_engine.errors import UserError

ENV_WORKSPACE = "LVE_WORKSPACE"      # overrides the remembered workspace
ENV_CONFIG_HOME = "LVE_CONFIG_HOME"  # where the global pointer file lives (tests use a temp dir)

DEFAULT_CONFIG = {
    "version": 1,
    "fps": 24,
    "models_dir": "models",
    "libraries_dir": "libraries",
    "projects_dir": "projects",
    "gui_port": 7860,
}


def pointer_file() -> Path:
    home = os.environ.get(ENV_CONFIG_HOME)
    base = Path(home) if home else Path.home() / ".layered_engine"
    return base / "workspace.json"


def init_workspace(root: str | Path) -> Path:
    """Create (or adopt) a workspace and remember it globally. Existing config.json is kept."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    config = dict(DEFAULT_CONFIG)
    if config_path.is_file():
        config.update(json.loads(config_path.read_text(encoding="utf-8")))
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for key in ("models_dir", "libraries_dir", "projects_dir"):
        (root / config[key]).mkdir(exist_ok=True)
    pointer = pointer_file()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(json.dumps({"workspace": root.as_posix()}, indent=2) + "\n", encoding="utf-8")
    return root


def resolve_workspace(explicit: str | Path | None = None) -> Path:
    """Explicit argument > $LVE_WORKSPACE > remembered pointer."""
    candidate = explicit or os.environ.get(ENV_WORKSPACE)
    if not candidate and pointer_file().is_file():
        candidate = json.loads(pointer_file().read_text(encoding="utf-8")).get("workspace")
    if not candidate:
        raise UserError("no workspace yet — run `lve workspace init <path>` once (e.g. ~/AnimeEngine)")
    root = Path(candidate).expanduser().resolve()
    if not (root / "config.json").is_file():
        raise UserError(f"{root} is not a workspace (no config.json) — run `lve workspace init {root}`")
    return root


def load_config(root: Path) -> dict:
    config = dict(DEFAULT_CONFIG)
    config.update(json.loads((root / "config.json").read_text(encoding="utf-8")))
    return config


def projects_dir(root: Path) -> Path:
    return root / load_config(root)["projects_dir"]


def register(sub) -> None:
    ws = sub.add_parser("workspace", help="Create or show the workspace root")
    ws_sub = ws.add_subparsers(dest="ws_command", metavar="<action>", required=True)
    init = ws_sub.add_parser("init", help="Create a workspace and remember it")
    init.add_argument("path")
    init.set_defaults(func=lambda a: print(f"Workspace ready: {init_workspace(a.path)}"))
    show = ws_sub.add_parser("show", help="Print the current workspace and its config")
    show.set_defaults(func=_show)


def _show(args) -> None:
    root = resolve_workspace()
    print(root)
    print(json.dumps(load_config(root), indent=2))
