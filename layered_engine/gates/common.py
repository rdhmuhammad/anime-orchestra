"""Plumbing shared by Gates 1-3 (task TASK-030). UI-free.

Spec: wiki concepts/approval-gates, patterns/workspace/project-layout-and-history.

Every gate decision is one line in history.jsonl and, for an approval, one new file `shots/<id>/gates/gate_N_vNNN.json`
that is created exclusively: an earlier record is never opened for writing. A record names the files it approved with
their sha256, so "approved" means "the files are still exactly these"; once one changes the gate shows
"changed since the last approval".
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from layered_engine.project import sha256_file


def gates_dir(project_dir: Path, shot_id: str) -> Path:
    return Path(project_dir) / "shots" / shot_id / "gates"


def next_number(folder: Path, stem: str, suffix: str = ".json") -> int:
    """1 + the highest `<stem>_vNNN<suffix>` in `folder` (a folder that is not there yet counts as empty)."""
    found = [int(m.group(1)) for p in Path(folder).glob(f"{stem}_v*{suffix}")
             if (m := re.fullmatch(rf"{re.escape(stem)}_v(\d+){re.escape(suffix)}", p.name))]
    return max(found, default=0) + 1


def write_new_json(folder: Path, stem: str, doc: dict) -> Path:
    """Write `doc` as the next `<stem>_vNNN.json`. The file is created exclusively, so nothing is ever overwritten."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        path = folder / f"{stem}_v{next_number(folder, stem):03d}.json"
        try:
            with open(path, "x", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, indent=2) + "\n")
            return path
        except FileExistsError:
            continue


def new_folder(parent: Path, prefix: str) -> Path:
    """Create the next `<prefix>NNN` folder (v001, v002, ...) under `parent`."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        n = 1 + max([int(p.name[len(prefix):]) for p in parent.glob(f"{prefix}[0-9][0-9][0-9]") if p.is_dir()], default=0)
        path = parent / f"{prefix}{n:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue


def latest_folder(parent: Path, prefix: str) -> Path | None:
    found = sorted(p for p in Path(parent).glob(f"{prefix}[0-9][0-9][0-9]") if p.is_dir())
    return found[-1] if found else None


def latest_record(project_dir: Path, shot_id: str, gate: int) -> dict | None:
    files = sorted(gates_dir(project_dir, shot_id).glob(f"gate_{gate}_v[0-9][0-9][0-9].json"))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def hash_files(project_dir: Path, rels: Iterable[str]) -> dict[str, str]:
    """{relative path: sha256} for files that exist; a missing file is recorded as None."""
    out = {}
    for rel in sorted(set(rels)):
        p = Path(project_dir) / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    return out


def files_unchanged(project_dir: Path, recorded: dict[str, str]) -> list[str]:
    """Recorded files that are gone or different now."""
    now = hash_files(project_dir, recorded)
    return [rel for rel, digest in recorded.items() if now[rel] != digest]


def record_status(project_dir: Path, shot_id: str, gate: int) -> str:
    """"approved" (record's files all unchanged), "changed" (they are not) or "not approved"."""
    rec = latest_record(project_dir, shot_id, gate)
    if rec is None:
        return "not approved"
    return "changed" if files_unchanged(project_dir, rec["files"]) else "approved"


def status_line(project_dir: Path, shot_id: str, gate: int) -> str:
    rec = latest_record(project_dir, shot_id, gate)
    state = record_status(project_dir, shot_id, gate)
    if state == "approved":
        return f"✅ Approved {rec['time']}" + (f" — {rec['note']}" if rec.get("note") else "")
    if state == "changed":
        return "⚠️ Changed since the last approval — approve again."
    return "⏳ Not approved yet."


def rel(project_dir: Path, path: Path) -> str:
    return Path(path).resolve().relative_to(Path(project_dir).resolve()).as_posix()
