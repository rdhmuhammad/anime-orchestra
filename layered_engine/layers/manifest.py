"""2 -> 3 contract: write and check layers_manifest.json (task TASK-016).

Spec: wiki patterns/contracts/layers-manifest. For Phase 1 a shot's manifest is one `background` (the newest clean
plate) plus one `character_part` per cutout, each a root part pivoting at its feet. Splitting a character into
articulated parts, secondary chains and sprite swaps (TASK-023 onward) add entries of the other documented types; the
validator already accepts them.

The manifest lives in `shots/<id>/layers/manifest_vNNN/layers_manifest.json`; file paths are relative to that folder
(`../v001/char_01.png`, `../plate_v001/bg_plate.png`). A redo writes the next version; an earlier one is never touched.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from layered_engine.contracts import check, validate_layers_manifest
from layered_engine.errors import UserError
from layered_engine.layers.clean_plate import latest_version
from layered_engine.project import append_event, resolve_project

MANIFEST_NAME = "layers_manifest.json"
Z_STEP = 10                # character layers get z 10, 20, ... so parts can be slotted in between later


def _load(path: Path) -> dict:
    if not path.is_file():
        raise UserError(f"{path} is missing")
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest(project_dir: Path, shot_id: str, cutout_version: str | None = None,
                   plate_version: str | None = None, only: list[str] | None = None) -> list[dict]:
    """The manifest (not yet written) for a shot's cutouts and clean plate."""
    project_dir = Path(project_dir)
    layers_dir = project_dir / "shots" / shot_id / "layers"
    cut_dir = layers_dir / cutout_version if cutout_version else latest_version(layers_dir)
    plate_dir = layers_dir / plate_version if plate_version else latest_version(layers_dir, "plate_v")
    if cut_dir is None or not (cut_dir / "cutout.json").is_file():
        raise UserError(f"{shot_id} has no cutouts: run `lve cutout {project_dir.name} {shot_id}` first")
    if plate_dir is None or not (plate_dir / "bg_plate.png").is_file():
        raise UserError(f"{shot_id} has no clean plate: run `lve plate {project_dir.name} {shot_id}` first")
    cutout = _load(cut_dir / "cutout.json")
    plate = _load(plate_dir / "plate.json")
    if plate.get("cutouts") != cut_dir.name:
        raise UserError(f"the clean plate was made from cutouts {plate.get('cutouts')}, not {cut_dir.name}: "
                        f"re-run `lve plate` for these cutouts")
    chars = [c for c in cutout["characters"] if not only or c["id"] in only]
    unknown = sorted(set(only or []) - {c["id"] for c in cutout["characters"]})
    if unknown:
        raise UserError(f"{cut_dir.name} has no {', '.join(unknown)}")
    if not chars:
        raise UserError(f"{shot_id} has no characters to put in a manifest")
    not_removed = [c["id"] for c in chars if c["id"] not in plate.get("removed", [])]
    if not_removed:
        raise UserError(f"{', '.join(not_removed)} is still part of the clean plate {plate_dir.name} "
                        f"(it removed {', '.join(plate.get('removed', [])) or 'nothing'}): either re-run `lve plate` so it "
                        f"removes them too, or leave them out of the manifest with --only")
    folder = layers_dir / "manifest_v000"                       # only used to compute relative paths
    rel = lambda target: Path(_relpath(target, folder)).as_posix()  # noqa: E731
    manifest = [{"id": "bg", "type": "background", "file": rel(plate_dir / "bg_plate.png"),
                 "bounds": [0, 0, cutout["canvas"][0], cutout["canvas"][1]]}]
    for i, c in enumerate(chars, start=1):
        x, y, w, h = c["bbox"]
        manifest.append({"id": c["id"], "type": "character_part", "file": rel(project_dir / c["file"]),
                         "z_index": i * Z_STEP, "pivot_xy": [x + w / 2, y + h], "parent_id": None,
                         "bounds": [x, y, w, h]})
    return manifest


def _relpath(target: Path, start: Path) -> str:
    import os

    return os.path.relpath(target, start)


def write_manifest(project_dir: Path, shot_id: str, **kwargs) -> dict:
    """Build, validate against the real files, then write the next `manifest_vNNN`. Nothing is written when invalid."""
    project_dir = Path(project_dir)
    return write_layers(project_dir, shot_id, build_manifest(project_dir, shot_id, **kwargs))


def write_layers(project_dir: Path, shot_id: str, manifest: list[dict], extra_files=None) -> dict:
    """Validate a built manifest where it will live, then write it as the next `manifest_vNNN` (nothing is written when invalid).

    `extra_files(folder)` may copy more files next to the manifest first (used for reused library art); they stay if valid."""
    project_dir = Path(project_dir)
    layers_dir = project_dir / "shots" / shot_id / "layers"
    n = len(list(layers_dir.glob("manifest_v[0-9][0-9][0-9]"))) + 1
    out_dir = layers_dir / f"manifest_v{n:03d}"
    # validate where it will live: relative paths resolve from the version folder
    out_dir.mkdir(parents=True)
    try:
        if extra_files is not None:
            extra_files(out_dir)
        check(validate_layers_manifest(manifest, out_dir))
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rel = (out_dir / MANIFEST_NAME).relative_to(project_dir).as_posix()
    append_event(project_dir, "layers_manifest", shot=shot_id, file=rel, layers=[m["id"] for m in manifest])
    return {"shot": shot_id, "file": rel, "layers": manifest}


def check_file(path: Path) -> list[str]:
    """Problems in a manifest file on disk, files checked relative to its folder."""
    path = Path(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"cannot read {path}: {exc}"]
    return validate_layers_manifest(manifest, path.parent)


def add_cli(sub) -> None:
    p = sub.add_parser("manifest", help="write layers_manifest.json for a shot's cutouts and clean plate")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--cutout", default=None, help="cutout version folder, e.g. v002 (default: newest)")
    p.add_argument("--plate", default=None, help="plate version folder, e.g. plate_v002 (default: newest)")
    p.add_argument("--only", nargs="+", metavar="CHAR", help="include only these characters")

    def run(args):
        res = write_manifest(resolve_project(args.project), args.shot, cutout_version=args.cutout,
                             plate_version=args.plate, only=args.only)
        print(f"{res['shot']}: {len(res['layers'])} layer(s) -> {res['file']}")
        for layer in res["layers"]:
            print(f"  {layer['id']:10s} {layer['type']:15s} {layer['file']}")

    p.set_defaults(func=run)

    c = sub.add_parser("manifest-check", help="validate an existing layers_manifest.json (and the files it names)")
    c.add_argument("file", help="path to layers_manifest.json")

    def run_check(args):
        problems = check_file(Path(args.file))
        if problems:
            raise UserError("manifest check failed:\n  " + "\n  ".join(problems))
        print("manifest is valid")

    c.set_defaults(func=run_check)
