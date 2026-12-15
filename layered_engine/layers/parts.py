"""2c: split a character cutout into articulated parts with pivots and rounded overlap caps (task TASK-023).

Spec: wiki concepts/layer-2-cutouts-and-clean-plate (2c), patterns/contracts/layers-manifest, patterns/assets/cutout-alpha-rules.

Pose landmarks seed the cut lines (the rig is in rig.py): every visible pixel goes to the nearest bone (the torso is the
quad shoulders-hips, the head's bone is extended past the face), speckles in the cut are smoothed, then each joint gets a
**rounded overlap cap**: the disc around the pivot, limited to fully opaque pixels, is copied into BOTH the parent and the
child. Two things follow:

  * rotate a child about its pivot and its own cap turns into itself while the parent's cap stays put, so the joint never
    opens a gap, whatever the angle (acceptance: no gap at +-45 degrees);
  * at rest, only opaque pixels are drawn twice (same colour, alpha 1) and every soft-edge pixel belongs to one part,
    so stacking the parts reproduces the cutout exactly: no doubled edges, no stroke.

Manual correction of a cut line is a GUI step that comes later; for now the landmarks can be supplied by hand.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from layered_engine import rig
from layered_engine.errors import UserError
from layered_engine.layers.clean_plate import latest_version
from layered_engine.project import append_event, resolve_project

OPAQUE = 255               # alpha (0..255) of an interior pixel: only these are copied into caps, so nothing is drawn twice at partial alpha
VISIBLE = 5                # alpha above this counts for bounds and checks (layers-manifest ALPHA_FLOOR)
HEAD_WEIGHT = 0.6          # head bone distance counts less: hair and the face are wider than a bone
HEAD_EXTENSION = 0.9       # head bone is extended this far beyond the ear line, to reach the top of the head
CAP_FACTOR = 1.5           # cap radius = this x the child's half thickness at the joint
CAP_MIN_PX = 4
CAP_MAX_SHARE = 0.6        # ... and at most this share of the child's bone length
MIN_PART_PX = 20           # a part with fewer visible pixels is dropped
GAP_ANGLES = (-45, 45)
Z_STEP = 10


# -- cutting ------------------------------------------------------------------------------------------------------

def _segment_distance(shape: tuple[int, int], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = (b - a).astype(np.float32)
    len2 = max(float(v @ v), 1e-6)
    t = np.clip(((xx - a[0]) * v[0] + (yy - a[1]) * v[1]) / len2, 0, 1)
    return np.hypot(xx - (a[0] + t * v[0]), yy - (a[1] + t * v[1]))


def _torso_distance(shape: tuple[int, int], joints: dict) -> np.ndarray:
    quad = np.array([joints["shoulder_l"], joints["shoulder_r"], joints["hip_r"], joints["hip_l"]], dtype=np.float32)
    inside = np.zeros(shape, np.uint8)
    cv2.fillPoly(inside, [np.rint(quad).astype(np.int32)], 1)
    return cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)


def bone_costs(shape: tuple[int, int], joints: dict, present: list[str]) -> np.ndarray:
    """(parts, H, W) cost: how far every pixel is from each bone."""
    costs = []
    for p in present:
        a, b = (np.asarray(joints[j], dtype=np.float32) for j in rig.part_joints(p))
        if p == "torso" and all(j in joints for j in ("shoulder_l", "shoulder_r", "hip_l", "hip_r")):
            costs.append(_torso_distance(shape, joints))
            continue
        if p == "head":
            b = b + (b - a) * HEAD_EXTENSION
        d = _segment_distance(shape, a, b)
        costs.append(d * HEAD_WEIGHT if p == "head" else d)
    return np.stack(costs)


def assign_labels(alpha: np.ndarray, joints: dict, present: list[str]) -> np.ndarray:
    """Part index per pixel (-1 where the layer is empty). Speckles in the cut lines are removed with a median filter."""
    labels = np.argmin(bone_costs(alpha.shape, joints, present), axis=0).astype(np.uint8)
    labels = cv2.medianBlur(labels, 5)
    return np.where(alpha > 0, labels.astype(np.int16), -1)


def _half_thickness(mask: np.ndarray, pivot: np.ndarray, reach: float) -> float:
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    near = np.hypot(xx - pivot[0], yy - pivot[1]) <= reach
    return float(dt[near].max()) if near.any() and mask[near].any() else 0.0


def split_character(layer: np.ndarray, joints: dict, caps: bool = True) -> dict:
    """Parts of one straight-alpha BGRA character layer.

    `caps=False` leaves the overlap caps out (only used to show in tests what they prevent).

    Returns {"present": [...], "parts": {id: {"layer", "pivot_xy", "parent_id", "cap_radius"}}, "warnings": [...]}.
    """
    if layer.ndim != 3 or layer.shape[2] != 4:
        raise UserError("a character layer must be BGRA (straight alpha)")
    alpha = layer[..., 3]
    present = rig.available_parts(joints)
    if not present:
        raise UserError("the pose has no torso (both shoulders and both hips are needed): cannot split this character")
    labels = assign_labels(alpha, joints, present)
    warnings: list[str] = []
    kept = []
    for i, p in enumerate(present):
        if int((labels == i).sum()) >= MIN_PART_PX:
            kept.append(p)
        else:
            warnings.append(f"{p}: fewer than {MIN_PART_PX} pixels fall on this bone (cut off by the frame or a "
                            f"landmark off the character), left out")
    if "torso" not in kept:
        raise UserError("the torso bone covers no pixels of this character: the landmarks do not match the cutout")
    index = {p: present.index(p) for p in kept}
    owned = {p: labels == index[p] for p in kept}
    opaque = alpha >= OPAQUE
    extra = {p: np.zeros(alpha.shape, bool) for p in kept}
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    radii: dict[str, float] = {}
    for p in kept:
        parent = rig.effective_parent(p, kept)
        if parent is None:
            continue
        pivot = np.asarray(joints[rig.part_joints(p)[0]])
        a, b = (np.asarray(joints[j]) for j in rig.part_joints(p))
        length = float(np.hypot(*(b - a)))
        half = _half_thickness(alpha >= 128, pivot, 0.35 * length) if length else 0.0
        r = float(np.clip(CAP_FACTOR * half, CAP_MIN_PX, max(CAP_MIN_PX, CAP_MAX_SHARE * length)))
        radii[p] = round(r, 2)
        disc = (np.hypot(xx - pivot[0], yy - pivot[1]) <= r) & opaque & caps
        extra[p] |= disc
        extra[parent] |= disc
    parts: dict = {}
    for p in kept:
        keep = owned[p] | extra[p]
        out = layer.copy()
        out[..., 3] = np.where(keep, alpha, 0)
        if int((out[..., 3] > VISIBLE).sum()) < MIN_PART_PX:
            warnings.append(f"{p}: nothing visible, left out")
            continue
        out[out[..., 3] == 0, :3] = 0
        parts[p] = {"layer": out, "pivot_xy": [float(v) for v in joints[rig.part_joints(p)[0]]],
                    "parent_id": rig.effective_parent(p, kept), "cap_radius": radii.get(p, 0.0)}
    for p, info in parts.items():                       # a dropped part cannot stay a parent
        while info["parent_id"] is not None and info["parent_id"] not in parts:
            info["parent_id"] = rig.PARTS[info["parent_id"]][0]
    return {"present": list(parts), "parts": parts, "warnings": warnings}


def bbox(layer: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(layer[..., 3] > VISIBLE)
    return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


# -- project level ------------------------------------------------------------------------------------------------

def landmarks_to_joints(landmarks, canvas: tuple[int, int], space: str = "normalized") -> tuple[dict, dict]:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 33 or arr.shape[1] < 2:
        raise UserError("landmarks must be 33 rows of [x, y] or [x, y, visibility] (MediaPipe Pose order)")
    pts = arr[:, :2] * (np.array(canvas, dtype=np.float64) if space == "normalized" else 1.0)
    vis = arr[:, 2] if arr.shape[1] > 2 else np.ones(33)
    return rig.joints_from(pts, vis)


def detect_joints(bgr: np.ndarray, bbox_xywh: list[int], backend=None) -> dict:
    """Run the pose backend on a padded crop around the character, mapped back to full-canvas pixels."""
    from layered_engine.motion.pose import default_backend

    h, w = bgr.shape[:2]
    x, y, bw, bh = bbox_xywh
    pad = 0.15
    x0, y0 = max(0, int(x - pad * bw)), max(0, int(y - pad * bh))
    x1, y1 = min(w, int(x + bw * (1 + pad))), min(h, int(y + bh * (1 + pad)))
    own = backend is None
    backend = backend or default_backend()
    try:
        found = backend.detect(np.ascontiguousarray(bgr[y0:y1, x0:x1]), 0)
    finally:
        if own and hasattr(backend, "close"):
            backend.close()
    if found is None:
        raise UserError("no pose was found on this character: supply landmarks with --landmarks file.json")
    found = np.asarray(found, dtype=np.float64).copy()
    found[:, 0] = x0 + found[:, 0] * (x1 - x0)
    found[:, 1] = y0 + found[:, 1] * (y1 - y0)
    return found                                           # pixel space, (33, 3)


def split_shot(project_dir: Path, shot_id: str, char_id: str | None = None, cutout_version: str | None = None,
               landmarks=None, landmark_space: str = "normalized", backend=None) -> dict:
    """Split one character of a shot into parts: shots/<id>/layers/parts_vNNN/ (PNGs + parts.json)."""
    project_dir = Path(project_dir)
    layers_dir = project_dir / "shots" / shot_id / "layers"
    cut_dir = layers_dir / cutout_version if cutout_version else latest_version(layers_dir)
    if cut_dir is None or not (cut_dir / "cutout.json").is_file():
        raise UserError(f"{shot_id} has no cutouts: run `lve cutout {project_dir.name} {shot_id}` first")
    cutout = json.loads((cut_dir / "cutout.json").read_text(encoding="utf-8"))
    chars = cutout["characters"]
    if char_id is None:
        if len(chars) != 1:
            raise UserError(f"{cut_dir.name} has {len(chars)} characters ({', '.join(c['id'] for c in chars)}): "
                            f"name one with --char")
        char_id = chars[0]["id"]
    entry = next((c for c in chars if c["id"] == char_id), None)
    if entry is None:
        raise UserError(f"{cut_dir.name} has no {char_id}")
    layer = cv2.imread(str(project_dir / entry["file"]), cv2.IMREAD_UNCHANGED)
    canvas = (layer.shape[1], layer.shape[0])
    if landmarks is not None:
        joints, conf = landmarks_to_joints(landmarks, canvas, landmark_space)
        source = "supplied landmarks"
    else:
        frame = cv2.imread(str(project_dir / cutout["source"]), cv2.IMREAD_COLOR)
        px = detect_joints(frame, entry["bbox"], backend)
        joints, conf = rig.joints_from(px[:, :2], px[:, 2])
        source = getattr(backend, "name", "mediapipe-pose-landmarker-lite")
    t0 = time.perf_counter()
    split = split_character(layer, joints)
    seconds = round(time.perf_counter() - t0, 3)
    present = split["present"]
    n = len(list(layers_dir.glob("parts_v[0-9][0-9][0-9]"))) + 1
    out_dir = layers_dir / f"parts_v{n:03d}"
    out_dir.mkdir(parents=True)
    rest = rig.local_angles(joints, present)
    parts_doc = {}
    for rank, p in enumerate(sorted(present, key=rig.Z_ORDER.index)):
        info = split["parts"][p]
        name = f"{char_id}_{p}.png"
        cv2.imwrite(str(out_dir / name), info["layer"])
        parts_doc[p] = {"id": f"{char_id}_{p}", "file": name, "pivot_xy": [round(v, 2) for v in info["pivot_xy"]],
                        "parent_id": f"{char_id}_{info['parent_id']}" if info["parent_id"] else None, "z_rank": rank,
                        "bounds": bbox(info["layer"]), "cap_radius": info["cap_radius"], "rest_angle_deg": round(rest[p], 3)}
    pelvis = joints["pelvis"]
    doc = {"shot": shot_id, "character": char_id, "cutout": cut_dir.name, "canvas": list(canvas),
           "landmark_source": source, "seconds": seconds, "warnings": split["warnings"],
           "rest_root": [round(float(pelvis[0]) / canvas[0], 5), round(float(pelvis[1]) / canvas[1], 5)],
           "joints": {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in joints.items()}, "parts": parts_doc}
    from layered_engine.render.articulated import joint_gap_test

    doc["gap_test"] = joint_gap_test(layer, {p: {**parts_doc[p], "layer": split["parts"][p]["layer"], "parent": split["parts"][p]["parent_id"]}
                                             for p in present})
    (out_dir / "parts.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "layers_parts", shot=shot_id, character=char_id, folder=out_dir.relative_to(project_dir).as_posix(),
                 parts=present, gap_test_passed=doc["gap_test"]["passed"])
    return {**doc, "folder": out_dir.relative_to(project_dir).as_posix()}


def latest_parts(project_dir: Path, shot_id: str) -> Path:
    folder = latest_version(Path(project_dir) / "shots" / shot_id / "layers", "parts_v")
    if folder is None or not (folder / "parts.json").is_file():
        raise UserError(f"{shot_id} has no parts: run `lve parts {Path(project_dir).name} {shot_id}` first")
    return folder


def write_parts_manifest(project_dir: Path, shot_id: str, parts_version: str | None = None) -> dict:
    """A new manifest_vNNN where the split character's single layer is replaced by its parts (z-ordered, with parents)."""
    from layered_engine.contracts import check, validate_layers_manifest
    from layered_engine.layers import manifest as mf

    project_dir = Path(project_dir)
    layers_dir = project_dir / "shots" / shot_id / "layers"
    folder = layers_dir / parts_version if parts_version else latest_parts(project_dir, shot_id)
    doc = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
    base = mf.build_manifest(project_dir, shot_id, cutout_version=doc["cutout"], only=[doc["character"]])
    char = next(m for m in base if m["id"] == doc["character"])
    z0 = char["z_index"]
    n = len(list(layers_dir.glob("manifest_v[0-9][0-9][0-9]"))) + 1
    out_dir = layers_dir / f"manifest_v{n:03d}"
    out_dir.mkdir(parents=True)
    rel = lambda name: mf._relpath(folder / name, out_dir).replace("\\", "/")  # noqa: E731
    layers = [m for m in base if m["id"] != doc["character"]]
    for p, info in doc["parts"].items():
        layers.append({"id": info["id"], "type": "character_part", "file": rel(info["file"]), "z_index": z0 + info["z_rank"],
                       "pivot_xy": info["pivot_xy"], "parent_id": info["parent_id"], "bounds": info["bounds"]})
    try:
        check(validate_layers_manifest(layers, out_dir))
    except Exception:
        for f in out_dir.glob("*"):
            f.unlink()
        out_dir.rmdir()
        raise
    (out_dir / mf.MANIFEST_NAME).write_text(json.dumps(layers, indent=2) + "\n", encoding="utf-8")
    where = (out_dir / mf.MANIFEST_NAME).relative_to(project_dir).as_posix()
    append_event(project_dir, "layers_manifest", shot=shot_id, file=where, layers=[m["id"] for m in layers])
    return {"shot": shot_id, "file": where, "layers": layers}


def add_cli(sub) -> None:
    p = sub.add_parser("parts", help="2c: split a character cutout into articulated parts (pose-seeded), write a manifest")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--char", default=None, help="character id (needed when the shot has several)")
    p.add_argument("--cutout", default=None, help="cutout version folder, e.g. v002 (default: newest)")
    p.add_argument("--landmarks", default=None, help="JSON file with 33 [x, y, visibility] rows (MediaPipe order) "
                   "instead of running the pose model")
    p.add_argument("--pixels", action="store_true", help="the landmarks file is in pixels, not 0..1")
    p.add_argument("--no-manifest", action="store_true", help="only write the parts, not a new manifest")

    def run(args):
        lm = None
        if args.landmarks:
            raw = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))
            lm = raw["landmarks"] if isinstance(raw, dict) else raw
        project = resolve_project(args.project)
        res = split_shot(project, args.shot, args.char, args.cutout, lm, "pixels" if args.pixels else "normalized")
        print(f"{res['shot']} {res['character']}: {len(res['parts'])} part(s) -> {res['folder']}  ({res['landmark_source']})")
        for name, info in res["parts"].items():
            print(f"  {name:12s} pivot {info['pivot_xy']}  parent {info['parent_id']}  cap r={info['cap_radius']}")
        for w in res["warnings"]:
            print(f"  warning: {w}")
        g = res["gap_test"]
        print(f"joint gap test at +-{GAP_ANGLES[1]} deg: {'PASSED' if g['passed'] else 'FAILED'} "
              f"(worst {g['worst_gap_px']} px missing)")
        if not args.no_manifest:
            m = write_parts_manifest(project, args.shot, Path(res["folder"]).name)
            print(f"manifest -> {m['file']}")
        if not g["passed"]:
            raise UserError("a joint opens a gap when rotated: see parts.json gap_test")

    p.set_defaults(func=run)
