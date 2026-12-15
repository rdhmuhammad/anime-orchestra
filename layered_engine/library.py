"""Character library: approved character assets published once, reused by later shots and chunks (task TASK-032).

Spec: wiki patterns/workspace/project-layout-and-history (Reuse), patterns/intake/chunk-planner (Reuse across chunks).

    <workspace>/libraries/<name>/vNNN/
        character.json     where it came from (project, shot, Gate 2 record), sha256, canvas, bounds, pivot
        <char>.png         the approved straight-alpha RGBA layer, byte for byte

`publish` refuses anything that Gate 2 has not approved (and unchanged) and never rewrites a version: publishing the same
bytes again returns the version that exists, different bytes make the next one. `reuse` puts a published character into
another shot's manifest: the shot's own cutout and clean plate stay (the plate still needs its character removed), but the
character layer drawn over it is the library art, moved so its feet land on the feet of the shot's own cutout. The new
manifest is validated like any other, so art that does not fit the plate's hole is refused rather than half drawn.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from layered_engine import workspace
from layered_engine.errors import UserError
from layered_engine.gates import common, gate2
from layered_engine.layers import manifest as manifest_mod
from layered_engine.layers import parts
from layered_engine.project import append_event, now_iso, sha256_file

NAME = re.compile(r"^[a-z][a-z0-9_-]*$")
CHARACTER_FILE = "character.json"
SAME = 1e-9


def libraries_dir(project_dir: Path) -> Path:
    project_dir = Path(project_dir).resolve()
    root = project_dir.parent.parent
    if project_dir.parent.name != "projects" or not (root / "config.json").is_file():
        raise UserError(f"{project_dir} is not inside a workspace's projects folder, so there is no library to publish to")
    return root / workspace.load_config(root).get("libraries_dir", "libraries")


def _check_name(name: str) -> str:
    if not NAME.match(name or ""):
        raise UserError(f"library name {name!r}: use lowercase letters, digits, - and _, starting with a letter")
    return name


def versions(project_dir: Path, name: str) -> list[Path]:
    folder = libraries_dir(project_dir) / _check_name(name)
    return sorted(p for p in folder.glob("v[0-9][0-9][0-9]") if (p / CHARACTER_FILE).is_file()) if folder.is_dir() else []


def read(project_dir: Path, name: str, version: str | None = None) -> dict:
    """The entry of a library version (default: newest) with its `dir`; refuses one whose image changed since it was published."""
    found = versions(project_dir, name)
    if not found:
        raise UserError(f"the library has no character {name!r}: publish one from an approved shot first")
    folder = next((p for p in found if p.name == version), None) if version else found[-1]
    if folder is None:
        raise UserError(f"the library has no {name} {version} (it has {', '.join(p.name for p in found)})")
    entry = json.loads((folder / CHARACTER_FILE).read_text(encoding="utf-8"))
    image = folder / entry["file"]
    if not image.is_file() or sha256_file(image) != entry["sha256"]:
        raise UserError(f"{name} {folder.name}: the library image {entry['file']} is missing or changed since it was published")
    return {**entry, "dir": folder}


def _manifest_layer(project_dir: Path, shot_id: str, char_id: str | None) -> tuple[Path, dict]:
    folder = manifest_mod.latest_version(Path(project_dir) / "shots" / shot_id / "layers", "manifest_v")
    if folder is None or not (folder / manifest_mod.MANIFEST_NAME).is_file():
        raise UserError(f"{shot_id} has no layers manifest yet")
    layers = json.loads((folder / manifest_mod.MANIFEST_NAME).read_text(encoding="utf-8"))
    chars = [m for m in layers if m["type"] == "character_part" and m.get("parent_id") is None]
    layer = next((m for m in chars if m["id"] == char_id), None) if char_id else (chars[0] if chars else None)
    if layer is None:
        raise UserError(f"{shot_id} has no character {char_id!r} in {folder.name}" if char_id else f"{shot_id} has no character in {folder.name}")
    return folder, layer


# -- publish ---------------------------------------------------------------------------------------------------------

def publish(project_dir: Path, shot_id: str, name: str, char_id: str | None = None, note: str = "") -> dict:
    """Copy a Gate 2-approved character layer into the library as the next version of `name` (or return the identical one)."""
    project_dir = Path(project_dir)
    _check_name(name)
    if gate2.status(project_dir, shot_id) != "approved":
        raise UserError(f"Gate 2 is not approved for {shot_id} (or changed since): only approved characters go into the library")
    folder, layer = _manifest_layer(project_dir, shot_id, char_id)
    if layer.get("library"):
        raise UserError(f"{layer['id']} in {shot_id} already comes from the library ({layer['library']['name']} {layer['library']['version']}): "
                        f"publish the original")
    src = (folder / layer["file"]).resolve()
    digest = sha256_file(src)
    existing = versions(project_dir, name)
    if existing:
        last = json.loads((existing[-1] / CHARACTER_FILE).read_text(encoding="utf-8"))
        if last["sha256"] == digest:
            return {**last, "dir": existing[-1].as_posix(), "published": False}
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    record = common.latest_record(project_dir, shot_id, gate2.GATE)
    root = libraries_dir(project_dir) / name
    dest = common.new_folder(root, "v")
    target = dest / f"{layer['id']}.png"
    target.write_bytes(src.read_bytes())
    entry = {"name": name, "version": dest.name, "char_id": layer["id"], "file": target.name, "sha256": digest,
             "canvas": [img.shape[1], img.shape[0]], "bounds": layer["bounds"], "pivot_xy": layer["pivot_xy"],
             "source": {"project": project_dir.name, "shot": shot_id, "manifest": folder.name},
             "gate_2": {"time": record["time"], "note": record.get("note", "")}, "published": now_iso(), "note": note}
    (dest / CHARACTER_FILE).write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "library_publish", shot=shot_id, name=name, version=dest.name, inputs_hash=f"sha256:{digest}", note=note)
    return {**entry, "dir": dest.as_posix(), "published": True}


# -- reuse -----------------------------------------------------------------------------------------------------------

def align(lib_img: np.ndarray, lib_pivot, lib_bounds, shot_pivot, shot_bounds, canvas: tuple[int, int]) -> tuple[np.ndarray, dict]:
    """The library art on the shot's canvas: scaled about its feet so it is as tall as the shot's cutout, feet on the shot's feet."""
    s = float(shot_bounds[3]) / float(lib_bounds[3])
    dx, dy = shot_pivot[0] - lib_pivot[0], shot_pivot[1] - lib_pivot[1]
    same = abs(s - 1.0) < SAME and (lib_img.shape[1], lib_img.shape[0]) == tuple(canvas) and abs(dx) < SAME and abs(dy) < SAME
    info = {"scale": round(s, 6), "dx": round(float(dx), 3), "dy": round(float(dy), 3), "identical_pixels": same}
    if same:
        return lib_img, info
    a = lib_img[..., 3:4].astype(np.float32) / 255.0
    pre = np.concatenate([lib_img[..., :3].astype(np.float32) * a, a * 255.0], axis=2)
    px, py = lib_pivot
    M = np.array([[s, 0.0, shot_pivot[0] - s * px], [0.0, s, shot_pivot[1] - s * py]], np.float64)
    warped = cv2.warpAffine(pre, M, tuple(canvas), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    alpha = warped[..., 3:4] / 255.0
    rgb = np.divide(warped[..., :3], alpha, out=np.zeros_like(warped[..., :3]), where=alpha > 1e-6)
    out = np.clip(np.rint(np.concatenate([rgb, warped[..., 3:4]], axis=2)), 0, 255).astype(np.uint8)
    return out, info


def reuse(project_dir: Path, shot_id: str, name: str, char_id: str | None = None, version: str | None = None, note: str = "") -> dict:
    """Write the next manifest of `shot_id` with its character layer replaced by the library's `name`. The shot needs its own
    cutout and clean plate already (the plate must lose the real character); Gate 2 then approves this manifest as usual."""
    project_dir = Path(project_dir)
    entry = read(project_dir, name, version)
    built = manifest_mod.build_manifest(project_dir, shot_id)
    chars = [m for m in built if m["type"] == "character_part"]
    layer = next((m for m in chars if m["id"] == char_id), None) if char_id else (chars[0] if chars else None)
    if layer is None:
        raise UserError(f"{shot_id} has no character {char_id!r} to replace" if char_id else f"{shot_id} has no character to replace")
    lib_img = cv2.imread(str(entry["dir"] / entry["file"]), cv2.IMREAD_UNCHANGED)
    if lib_img is None or lib_img.ndim != 3 or lib_img.shape[2] != 4:
        raise UserError(f"the library image {entry['file']} is not a readable RGBA image")
    folder = Path(project_dir) / "shots" / shot_id / "layers" / "manifest_v000"
    base_img = cv2.imread(str((folder / layer["file"]).resolve()), cv2.IMREAD_UNCHANGED)
    canvas = (base_img.shape[1], base_img.shape[0])
    aligned, info = align(lib_img, entry["pivot_xy"], entry["bounds"], layer["pivot_xy"], layer["bounds"], canvas)
    file_name = f"{layer['id']}_{entry['name']}_{entry['version']}.png"
    swapped = {**layer, "file": file_name, "bounds": parts.bbox(aligned),
               "library": {"name": entry["name"], "version": entry["version"], "sha256": entry["sha256"], "placement": info,
                           "source": entry["source"]}}
    new_manifest = [swapped if m is layer else m for m in built]

    def write_art(out_dir: Path) -> None:
        if info["identical_pixels"]:
            (out_dir / file_name).write_bytes((entry["dir"] / entry["file"]).read_bytes())    # the very bytes that were approved
        else:
            ok, buf = cv2.imencode(".png", aligned)
            if not ok:
                raise UserError("cannot encode the aligned library image")
            (out_dir / file_name).write_bytes(buf.tobytes())

    res = manifest_mod.write_layers(project_dir, shot_id, new_manifest, extra_files=write_art)
    append_event(project_dir, "library_reuse", shot=shot_id, name=name, version=entry["version"], char=layer["id"], file=res["file"],
                 inputs_hash=f"sha256:{entry['sha256']}", placement=info, note=note)
    return {**res, "library": swapped["library"]}


# -- command line ------------------------------------------------------------------------------------------------------

def register(sub) -> None:
    from layered_engine.project import resolve_project

    lib = sub.add_parser("library", help="Publish approved characters to the workspace library and reuse them in other shots")
    act = lib.add_subparsers(dest="library_command", metavar="<action>", required=True)

    pub = act.add_parser("publish", help="copy a Gate 2-approved character into the library")
    pub.add_argument("project")
    pub.add_argument("shot")
    pub.add_argument("name", help="library name, e.g. hero")
    pub.add_argument("--char", default=None, help="character id in the shot's manifest (default: the first)")

    def run_publish(args):
        r = publish(resolve_project(args.project), args.shot, args.name, args.char)
        print(f"{r['name']} {r['version']} {'published' if r['published'] else 'already in the library'} (sha256 {r['sha256'][:12]})")

    pub.set_defaults(func=run_publish)

    use = act.add_parser("reuse", help="write the shot's next manifest with the library's character in place of its own cutout")
    use.add_argument("project")
    use.add_argument("shot")
    use.add_argument("name")
    use.add_argument("--char", default=None)
    use.add_argument("--version", default=None, help="library version (default: newest)")

    def run_reuse(args):
        r = reuse(resolve_project(args.project), args.shot, args.name, args.char, args.version)
        print(f"{args.shot}: {r['library']['name']} {r['library']['version']} -> {r['file']} (placement {r['library']['placement']})")

    use.set_defaults(func=run_reuse)

    ls = act.add_parser("list", help="characters in the workspace library")
    ls.add_argument("project")

    def run_list(args):
        root = libraries_dir(resolve_project(args.project))
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            print(f"{d.name}: {', '.join(v.name for v in sorted(d.glob('v[0-9][0-9][0-9]')))}")

    ls.set_defaults(func=run_list)
