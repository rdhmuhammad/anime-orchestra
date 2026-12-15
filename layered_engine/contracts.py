"""Validators for the JSON contracts between layers (no schema library: plain checks, readable messages).

Spec: wiki patterns/contracts/intake-json. Each validator returns a list of problems; `check()` raises on any.
"""

from __future__ import annotations

import re

from layered_engine.errors import UserError

SHOT_ID = re.compile(r"^shot_\d{3,}$")
PART_ID = re.compile(r"^shot_\d{3,}[a-z]$")
CHUNK_ID = re.compile(r"^chunk_\d{2,}$")
SHOT_STATUS = {"pending", "accepted", "rejected"}
CHUNK_STATUS = {"queued", "in_progress", "done"}
MOVES = {"hold", "truck", "zoom", "dolly", "rotate_pan"}
HOLD_LABELS = {"on_1s", "on_2s", "on_3s", "still", "mixed"}


class ContractError(UserError):
    pass


def _need(obj: dict, keys: tuple[str, ...], where: str, errors: list[str]) -> bool:
    missing = [k for k in keys if k not in obj]
    if missing:
        errors.append(f"{where}: missing {', '.join(missing)}")
    return not missing


def selected(shot: dict) -> bool:
    return shot.get("status") == "accepted" or (shot.get("status") == "rejected" and bool(shot.get("override")))


def _validate_big_movers(shot: dict, where: str) -> list[str]:
    """`big_movers` is optional; only selected shots have it (rejected shots have no usable background)."""
    if "big_movers" not in shot:
        return []
    if not selected(shot):
        return [f"{where}: rejected shot has big_movers"]
    e = []
    for m in shot["big_movers"]:
        if not all(k in m for k in ("id", "start_f", "end_f", "peak_area_pct", "path")):
            e.append(f"{where}: big mover missing id/start_f/end_f/peak_area_pct/path")
            continue
        if not shot["start_f"] <= m["start_f"] <= m["end_f"] <= shot["end_f"]:
            e.append(f"{where}: big mover {m['id']} frames outside the shot")
        if not m["path"] or any(not m["start_f"] <= p.get("f", -1) <= m["end_f"] or not all(k in p for k in "xywh")
                                for p in m["path"]):
            e.append(f"{where}: big mover {m['id']} has a bad path")
    return e


def validate_shots(doc: dict, stage: str = "final") -> list[str]:
    """`stage`: "detected" (after shot detection) or "final" (after the whole intake)."""
    e: list[str] = []
    if not _need(doc, ("source", "source_sha256", "fps", "analysis_res", "frames", "detector", "shots"), "shots.json", e):
        return e
    shots, frames = doc["shots"], doc["frames"]
    if not shots:
        return e + ["shots.json: no shots"]
    ids = [s.get("id") for s in shots]
    if len(set(ids)) != len(ids):
        e.append("shots.json: duplicate shot ids")
    if shots[0].get("start_f") != 0 or shots[-1].get("end_f") != frames - 1:
        e.append(f"shots.json: shots must cover frames 0..{frames - 1}")
    for a, b in zip(shots, shots[1:]):
        if b.get("start_f") != a.get("end_f", -2) + 1:
            e.append(f"shots.json: gap or overlap between {a.get('id')} and {b.get('id')}")
    for s in shots:
        where = f"shots.json {s.get('id')}"
        if not _need(s, ("id", "start_f", "end_f", "status"), where, e):
            continue
        if not SHOT_ID.match(s["id"]):
            e.append(f"{where}: bad id")
        if s["end_f"] < s["start_f"]:
            e.append(f"{where}: end_f < start_f")
        if s["status"] not in SHOT_STATUS:
            e.append(f"{where}: unknown status {s['status']!r}")
        if stage != "final":
            continue
        if s["status"] == "pending":
            e.append(f"{where}: still pending after intake")
        if s["status"] == "rejected" and not s.get("reason"):
            e.append(f"{where}: rejected without a reason")
        if _need(s, ("camera", "bg_residual_pct", "holds"), where, e):
            if s["camera"].get("move") not in MOVES:
                e.append(f"{where}: unknown camera move {s['camera'].get('move')!r}")
            if s["holds"] not in HOLD_LABELS:
                e.append(f"{where}: unknown holds label {s['holds']!r}")
        if selected(s):
            sb = s.get("storyboard") or []
            if not sb:
                e.append(f"{where}: selected shot without a storyboard frame")
            for entry in sb:
                if not s["start_f"] <= entry.get("f", -1) <= s["end_f"]:
                    e.append(f"{where}: storyboard frame {entry.get('f')} outside the shot")
                if not str(entry.get("file", "")).startswith(f"shots/{s['id']}/storyboard/"):
                    e.append(f"{where}: storyboard file outside shots/{s['id']}/storyboard/")
        elif s.get("storyboard"):
            e.append(f"{where}: rejected shot has a storyboard frame")
        e += _validate_big_movers(s, where)
    return e


def validate_queue(queue: dict, shots_doc: dict) -> list[str]:
    e: list[str] = []
    if not _need(queue, ("budget", "chunks", "parts"), "queue.json", e):
        return e
    budget = queue["budget"]
    shots = {s["id"]: s for s in shots_doc["shots"]}
    parts = {p["id"]: p for p in queue["parts"]}
    for p in parts.values():
        if not PART_ID.match(p["id"]) or p.get("split_of") not in shots:
            e.append(f"queue.json part {p['id']}: bad id or unknown split_of")
    expected = []
    for s in shots_doc["shots"]:
        if selected(s):
            split = [pid for pid, p in parts.items() if p["split_of"] == s["id"]]
            expected.extend(sorted(split) if split else [s["id"]])
    queued = []
    for c in queue["chunks"]:
        where = f"queue.json {c.get('id')}"
        if not _need(c, ("id", "shots", "frames", "status"), where, e):
            continue
        if not CHUNK_ID.match(c["id"]):
            e.append(f"{where}: bad id")
        if c["status"] not in CHUNK_STATUS:
            e.append(f"{where}: unknown status {c['status']!r}")
        total = 0
        for sid in c["shots"]:
            item = parts.get(sid) or shots.get(sid)
            if item is None:
                e.append(f"{where}: unknown shot {sid}")
                continue
            total += item["end_f"] - item["start_f"] + 1
        if total != c["frames"]:
            e.append(f"{where}: frames {c['frames']} != sum of its shots {total}")
        if len(c["shots"]) > 1 and (total > budget["max_frames"] or len(c["shots"]) > budget["max_shots"]):
            e.append(f"{where}: over budget ({total} frames, {len(c['shots'])} shots)")
        queued.extend(c["shots"])
    if queued != expected:
        e.append(f"queue.json: queued shots {queued} != selected shots in order {expected}")
    return e


# -- layers_manifest.json (Layer 2 -> 3), spec: wiki patterns/contracts/layers-manifest -------------------------

LAYER_ID = re.compile(r"^[a-z][a-z0-9_]*$")
LAYER_TYPES = {"background", "character_part", "prop_2d", "fg_overlay", "background_plane", "ground_card", "secondary",
               "sprite_swap"}
V1_TYPES = {"background", "character_part", "prop_2d", "fg_overlay"}      # a v1 manifest uses only these
NEEDS_Z_INDEX = {"character_part", "prop_2d", "fg_overlay", "secondary", "sprite_swap"}
NEEDS_PIVOT = {"character_part", "secondary", "sprite_swap"}
MESH_KINDS = {"rope", "grid"}
ALPHA_FLOOR = 5            # alpha (0..255) above this counts as a visible pixel of a layer


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pair(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v)


def _safe_rel(path) -> bool:
    """Relative, inside the manifest folder's project: no drive, no absolute path."""
    return isinstance(path, str) and path != "" and not re.match(r"^([A-Za-z]:|[\\/])", path)


def _layer_files(layer: dict) -> list[str]:
    files = [layer["file"]] if "file" in layer else []
    if layer.get("valid_alpha"):
        files.append(layer["valid_alpha"])
    files += [v.get("file") for v in (layer.get("variants") or {}).values() if isinstance(v, dict)]
    return files


def _validate_chain(layer: dict, where: str) -> list[str]:
    e = []
    mesh, chain = layer.get("mesh"), layer.get("chain")
    if not isinstance(mesh, dict) or mesh.get("kind") not in MESH_KINDS or not isinstance(mesh.get("segments"), int) \
            or mesh["segments"] < 1:
        e.append(f"{where}: secondary needs mesh {{kind: rope|grid, segments: >= 1}}")
    if not isinstance(chain, dict):
        return e + [f"{where}: secondary needs a chain"]
    nodes = chain.get("nodes")
    if not isinstance(nodes, list) or len(nodes) < 2 or not all(_pair(n) for n in nodes):
        e.append(f"{where}: chain.nodes needs at least two [x, y] points")
    for k in ("stiffness", "damping", "inertia"):
        if not _is_num(chain.get(k)) or not 0 <= chain[k] <= 1:
            e.append(f"{where}: chain.{k} must be a number from 0 to 1")
    if not _is_num(chain.get("max_bend_deg")) or not 0 < chain["max_bend_deg"] <= 180:
        e.append(f"{where}: chain.max_bend_deg must be above 0 and at most 180")
    if not _is_num(chain.get("wind_scale")) or chain["wind_scale"] < 0:
        e.append(f"{where}: chain.wind_scale must be 0 or more")
    if not isinstance(chain.get("colliders"), list):
        e.append(f"{where}: chain.colliders must be a list (may be empty)")
    return e


def validate_layers_manifest(manifest, base_dir=None) -> list[str]:
    """Problems in a layers manifest (a list of layer entries). With `base_dir` (the manifest's folder) the image
    files are checked as well: they exist, are RGBA PNGs, bounds fit inside them, and the clean plate's hole covers
    every visible pixel of every movable layer (hard Gate 2 contract: no baked-in body)."""
    if not isinstance(manifest, list) or not manifest:
        return ["layers_manifest.json must be a non-empty list of layers"]
    e: list[str] = []
    ids: dict[str, dict] = {}
    for i, layer in enumerate(manifest):
        if not isinstance(layer, dict):
            e.append(f"layer {i}: not an object")
            continue
        lid = layer.get("id")
        where = f"layer {lid!r}" if isinstance(lid, str) else f"layer {i}"
        if not isinstance(lid, str) or not LAYER_ID.match(lid):
            e.append(f"{where}: id must be lowercase letters, digits and underscores")
            continue
        if lid in ids:
            e.append(f"{where}: duplicate id")
            continue
        ids[lid] = layer
        t = layer.get("type")
        if t not in LAYER_TYPES:
            e.append(f"{where}: type must be one of {', '.join(sorted(LAYER_TYPES))}")
            continue
        if t != "sprite_swap" and "file" not in layer:
            e.append(f"{where}: missing file")
        for f in _layer_files(layer):
            if not _safe_rel(f):
                e.append(f"{where}: file {f!r} must be a relative path")
        if t in NEEDS_Z_INDEX and not isinstance(layer.get("z_index"), int):
            e.append(f"{where}: {t} needs an integer z_index")
        if "z_index" in layer and not isinstance(layer["z_index"], int):
            e.append(f"{where}: z_index must be an integer")
        if t in NEEDS_PIVOT and not _pair(layer.get("pivot_xy")):
            e.append(f"{where}: {t} needs pivot_xy [x, y]")
        if "pivot_xy" in layer and not _pair(layer["pivot_xy"]):
            e.append(f"{where}: pivot_xy must be [x, y]")
        if "canvas_offset" in layer and not _pair(layer["canvas_offset"]):
            e.append(f"{where}: canvas_offset must be [x, y]")
        b = layer.get("bounds")
        if b is not None and not (isinstance(b, (list, tuple)) and len(b) == 4 and all(_is_num(v) for v in b)
                                  and b[2] > 0 and b[3] > 0):
            e.append(f"{where}: bounds must be [x, y, w, h] with w and h above 0")
        if t == "background_plane":
            if not _is_num(layer.get("depth_z")) or layer["depth_z"] <= 0:
                e.append(f"{where}: background_plane needs depth_z above 0")
            if not _pair(layer.get("canvas_offset")):
                e.append(f"{where}: background_plane needs canvas_offset [x, y]")
        elif t == "ground_card":
            if not _is_num(layer.get("depth_z")) or layer["depth_z"] <= 0:
                e.append(f"{where}: ground_card needs depth_z above 0")
            if not _is_num(layer.get("tilt_deg")):
                e.append(f"{where}: ground_card needs tilt_deg")
        elif t == "secondary":
            e += _validate_chain(layer, where)
            if not layer.get("parent_id"):
                e.append(f"{where}: secondary needs parent_id")
        elif t == "sprite_swap":
            variants = layer.get("variants")
            if not isinstance(variants, dict) or not variants or not all(
                    isinstance(v, dict) and "file" in v for v in variants.values()):
                e.append(f"{where}: sprite_swap needs variants {{name: {{file}}}}")
            elif layer.get("default") not in variants:
                e.append(f"{where}: sprite_swap default {layer.get('default')!r} is not one of its variants")
            if not layer.get("parent_id"):
                e.append(f"{where}: sprite_swap needs parent_id")
    for lid, layer in ids.items():                            # parents exist, no cycles
        parent = layer.get("parent_id")
        if parent is not None and parent not in ids:
            e.append(f"layer {lid!r}: parent_id {parent!r} is not a layer")
    for lid in ids:
        seen, cur = {lid}, ids[lid].get("parent_id")
        while cur in ids:
            if cur in seen:
                e.append(f"layer {lid!r}: parent_id chain loops")
                break
            seen.add(cur)
            cur = ids[cur].get("parent_id")
    if not any(layer.get("type") in ("background", "background_plane") for layer in ids.values()):
        e.append("no background or background_plane layer")
    if base_dir is not None and not e:
        e += _validate_layer_files(ids, base_dir)
    return e


def _validate_layer_files(ids: dict[str, dict], base_dir) -> list[str]:
    from pathlib import Path

    import cv2
    import numpy as np

    base = Path(base_dir)
    e: list[str] = []
    images: dict[str, np.ndarray] = {}
    for lid, layer in ids.items():
        for rel in [f for f in _layer_files(layer) if f]:
            path = (base / rel).resolve()
            if not path.is_file():
                e.append(f"layer {lid!r}: file {rel} does not exist")
                continue
            if path.suffix.lower() != ".png":
                e.append(f"layer {lid!r}: {rel} must be a PNG")
                continue
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is None:
                e.append(f"layer {lid!r}: {rel} is not a readable image")
                continue
            if rel == layer.get("file"):
                if layer["type"] not in ("background", "background_plane") and (img.ndim != 3 or img.shape[2] != 4):
                    e.append(f"layer {lid!r}: {rel} must be RGBA (straight alpha), found "
                             f"{1 if img.ndim == 2 else img.shape[2]} channel(s)")
                    continue
                images[lid] = img
                b = layer.get("bounds")
                if b is not None:
                    off = layer.get("canvas_offset") or [0, 0]
                    h, w = img.shape[:2]
                    if b[0] < off[0] or b[1] < off[1] or b[0] + b[2] > off[0] + w or b[1] + b[3] > off[1] + h:
                        e.append(f"layer {lid!r}: bounds {list(b)} lie outside its {w}x{h} image")
    if e:
        return e
    backgrounds = [lid for lid, layer in ids.items() if layer["type"] == "background" and lid in images]
    movable = [lid for lid, layer in ids.items()
               if layer["type"] in ("character_part", "prop_2d") and lid in images and images[lid].shape[2] == 4]
    for bg in backgrounds[:1]:
        bg_path = (base / ids[bg]["file"]).resolve()
        hole_path = bg_path.with_name("hole_mask.png")
        if not hole_path.is_file() or not movable:
            continue
        hole = cv2.imread(str(hole_path), cv2.IMREAD_GRAYSCALE)
        for lid in movable:
            if ids[lid].get("library"):
                continue            # reused library art is not this shot's silhouette: the shot's own cutout must be in the hole (build_manifest checks)
            alpha = images[lid][..., 3]
            if alpha.shape != hole.shape:
                e.append(f"layer {lid!r}: its image is {alpha.shape[1]}x{alpha.shape[0]} but the clean plate's hole is "
                         f"{hole.shape[1]}x{hole.shape[0]}")
                continue
            left = int(((alpha > ALPHA_FLOOR) & (hole == 0)).sum())
            if left:
                e.append(f"layer {lid!r}: {left} visible pixel(s) are not covered by the clean plate's hole, so the "
                         f"character would stay baked into {ids[bg]['file']} (Gate 2 hard fail)")
    return e


JOINT_INTERPOLATIONS = {"catmull-rom", "cubic-bezier"}


def validate_motion_keyframes(doc: dict) -> list[str]:
    """motion_keyframes.json (wiki patterns/contracts/motion-json): joint channels as continuous splines only."""
    e: list[str] = []
    if not _need(doc, ("version", "fps", "duration_frames", "characters"), "motion_keyframes.json", e):
        return e
    if not _is_num(doc["fps"]) or doc["fps"] <= 0:
        e.append("motion_keyframes.json: fps must be above 0")
    n = doc["duration_frames"]
    if not isinstance(n, int) or n < 1:
        return e + ["motion_keyframes.json: duration_frames must be a whole number of at least 1"]
    if not isinstance(doc["characters"], dict) or not doc["characters"]:
        return e + ["motion_keyframes.json: characters must name at least one character"]
    for cid, char in doc["characters"].items():
        channels = char.get("channels") if isinstance(char, dict) else None
        if not isinstance(channels, dict) or not channels:
            e.append(f"motion_keyframes.json {cid}: no channels")
            continue
        for name, ch in channels.items():
            where = f"motion_keyframes.json {cid}.{name}"
            interp = ch.get("interpolation")
            if interp not in JOINT_INTERPOLATIONS:
                e.append(f"{where}: interpolation must be catmull-rom or cubic-bezier (step is only for sprite swaps; "
                         f"smoothstep/easing is banned), found {interp!r}")
                continue
            keys = ch.get("keys")
            if not isinstance(keys, list) or not keys:
                e.append(f"{where}: no keys")
                continue
            frames = [k.get("f") for k in keys]
            if not all(isinstance(f, int) and 0 <= f < n for f in frames) or frames != sorted(set(frames)):
                e.append(f"{where}: key frames must be whole numbers inside 0..{n - 1}, strictly increasing")
            for k in keys:
                if not _is_num(k.get("v")):
                    e.append(f"{where}: key at frame {k.get('f')} has no numeric v")
                if "c" in k and not (_is_num(k["c"]) and 0 <= k["c"] <= 1):
                    e.append(f"{where}: key confidence c must be 0..1")
                if any(x in k for x in ("ease", "easing", "smooth")):
                    e.append(f"{where}: per-key easing is not allowed (key at frame {k.get('f')})")
                if interp == "cubic-bezier" and not _is_num(k.get("t")):
                    e.append(f"{where}: cubic-bezier keys need a tangent t (one per key, so velocity matches both sides)")
            for hold in ch.get("hold_frames", []):
                if not (isinstance(hold, (list, tuple)) and len(hold) == 2 and all(isinstance(x, int) for x in hold)
                        and 0 <= hold[0] <= hold[1] < n):
                    e.append(f"{where}: hold_frames entries must be [first, last] inside the clip")
    return e


def validate_secondary_motion(doc: dict) -> list[str]:
    """secondary_motion.json (wiki patterns/contracts/motion-json): one offset-from-rest array per chain, frame 0 all zero."""
    import re as _re

    e: list[str] = []
    if not _need(doc, ("fps", "substeps", "iterations", "precision", "seed", "input_hash", "chains"), "secondary_motion.json", e):
        return e
    if doc["precision"] != "float64":
        e.append("secondary_motion.json: precision must be float64")
    if not isinstance(doc["input_hash"], str) or not _re.fullmatch(r"sha256:[0-9a-f]{64}", doc["input_hash"]):
        e.append("secondary_motion.json: input_hash must be sha256:<64 hex digits>")
    if not isinstance(doc["substeps"], int) or doc["substeps"] < 1 or not isinstance(doc["iterations"], int) or doc["iterations"] < 1:
        e.append("secondary_motion.json: substeps and iterations must be whole numbers of at least 1")
    if not isinstance(doc["chains"], dict) or not doc["chains"]:
        return e + ["secondary_motion.json: no chains"]
    frames = None
    for cid, chain in doc["chains"].items():
        where = f"secondary_motion.json {cid}"
        off = chain.get("offsets") if isinstance(chain, dict) else None
        if not isinstance(off, list) or not off:
            e.append(f"{where}: no offsets")
            continue
        frames = len(off) if frames is None else frames
        if len(off) != frames:
            e.append(f"{where}: {len(off)} frames but the other chains have {frames}")
        nodes = len(off[0]) if isinstance(off[0], list) else 0
        if nodes < 2 or any(not isinstance(f, list) or len(f) != nodes or not all(_pair(n) for n in f) for f in off):
            e.append(f"{where}: every frame needs the same number (2 or more) of [dx, dy] node offsets")
            continue
        if any(v != 0 for n in off[0] for v in n):
            e.append(f"{where}: frame 0 must be all zero (the first frame is the approved frame)")
        if any(f[0] != [0, 0] for f in off):
            e.append(f"{where}: node 0 is pinned to the parent, its offset must be zero in every frame")
    return e


EYE_STATES = {"open", "half", "closed", "smile_closed"}
MOUTH_SHAPES = {"closed", "small", "mid", "wide", "mid_round", "o_small"}


def _validate_face_channel(ch: dict, where: str, n: int, values: set | None, e: list[str]) -> None:
    interp = ch.get("interpolation")
    keys = ch.get("keys")
    if not isinstance(keys, list) or not keys:
        e.append(f"{where}: no keys")
        return
    frames = [k.get("f") for k in keys]
    if not all(isinstance(f, int) and 0 <= f < n for f in frames) or frames != sorted(set(frames)):
        e.append(f"{where}: key frames must be whole numbers inside 0..{n - 1}, strictly increasing")
        return
    if interp == "step":
        hold = ch.get("min_hold")
        if not isinstance(hold, int) or hold < 1:
            e.append(f"{where}: a step channel needs a whole min_hold of at least 1")
            hold = 1
        if frames[0] != 0:
            e.append(f"{where}: the first key must be at frame 0 (a sprite has to be showing from the start)")
        allowed = set(ch["library"]) if isinstance(ch.get("library"), list) else values
        for i, k in enumerate(keys):
            if not isinstance(k.get("v"), str) or (allowed is not None and k["v"] not in allowed):
                e.append(f"{where}: key at frame {k['f']} names {k.get('v')!r}, which is not one of {sorted(allowed) if allowed else 'the sprites'}")
            if i and k.get("v") == keys[i - 1].get("v"):
                e.append(f"{where}: the key at frame {k['f']} repeats the sprite already showing")
            if i and k["f"] - keys[i - 1]["f"] < hold:
                e.append(f"{where}: the sprite before frame {k['f']} is shown for {k['f'] - keys[i - 1]['f']} frame(s), under min_hold {hold}")
        if isinstance(ch.get("step"), int) and ch["step"] > 1 and any(f % ch["step"] for f in frames):
            e.append(f"{where}: keys must land on multiples of {ch['step']} frames (on {ch['step']}s)")
    elif interp in JOINT_INTERPOLATIONS:
        if not all(_is_num(k.get("v")) for k in keys):
            e.append(f"{where}: every key needs a numeric v")
    else:
        e.append(f"{where}: interpolation must be step (sprites) or catmull-rom/cubic-bezier (continuous), found {interp!r}")


def validate_face_hand_tracks(doc: dict) -> list[str]:
    """face_hand_tracks.json (wiki patterns/contracts/motion-json): sprite swaps are step tracks with a minimum hold."""
    e: list[str] = []
    if not _need(doc, ("fps", "duration_frames", "characters"), "face_hand_tracks.json", e):
        return e
    if not _is_num(doc["fps"]) or doc["fps"] <= 0:
        e.append("face_hand_tracks.json: fps must be above 0")
    n = doc["duration_frames"]
    if not isinstance(n, int) or n < 1:
        return e + ["face_hand_tracks.json: duration_frames must be a whole number of at least 1"]
    if not isinstance(doc["characters"], dict) or not doc["characters"]:
        return e + ["face_hand_tracks.json: characters must name at least one character"]
    for cid, track in doc["characters"].items():
        if not isinstance(track, dict) or not track:
            e.append(f"face_hand_tracks.json {cid}: no tracks")
            continue
        for name, ch in track.items():
            where = f"face_hand_tracks.json {cid}.{name}"
            if name == "blink_seed":
                if not isinstance(ch, int):
                    e.append(f"{where}: must be a whole number")
            elif name == "blink_starts":
                if not isinstance(ch, list) or not all(isinstance(f, int) and 0 <= f < n for f in ch):
                    e.append(f"{where}: must be a list of frames inside the clip")
            elif not isinstance(ch, dict):
                e.append(f"{where}: not an object")
            elif name.startswith("eye_"):
                _validate_face_channel(ch, where, n, EYE_STATES, e)
            elif name == "mouth":
                _validate_face_channel(ch, where, n, MOUTH_SHAPES, e)
            elif name.startswith("hand_"):
                for sub, sch in ch.items():
                    if not isinstance(sch, dict):
                        e.append(f"{where}.{sub}: not an object")
                    else:
                        _validate_face_channel(sch, f"{where}.{sub}", n, None, e)
                        if sub == "wrist_rot" and sch.get("interpolation") == "step":
                            e.append(f"{where}.{sub}: wrist rotation is continuous, not a sprite swap")
            else:
                _validate_face_channel(ch, where, n, None, e)
    return e


def validate_3d_scene(doc: dict) -> list[str]:
    """3d_scene.json (wiki patterns/contracts/timeline-json): props with model + keyed path, camera match, shadow catcher."""
    e: list[str] = []
    if not _need(doc, ("version", "camera_track", "camera_match", "props"), "3d_scene.json", e):
        return e
    if doc["camera_track"] != "timeline.json#camera":
        e.append("3d_scene.json: camera_track must be \"timeline.json#camera\" (one camera for every layer)")
    m = doc["camera_match"]
    if not isinstance(m, dict) or not _is_num(m.get("horizon_y")) or not _is_num(m.get("camera_height")) or m["camera_height"] <= 0:
        e.append("3d_scene.json: camera_match needs horizon_y (an image row) and camera_height above 0")
    g = doc.get("ground", {})
    if not isinstance(g, dict):
        e.append("3d_scene.json: ground must be an object")
    else:
        colour = g.get("shadow_color", "auto")
        if colour != "auto" and not (isinstance(colour, list) and len(colour) == 3 and all(isinstance(c, int) and 0 <= c <= 255 for c in colour)):
            e.append("3d_scene.json: ground.shadow_color must be \"auto\" (sampled from the plate) or [r, g, b]")
        elif colour != "auto" and max(colour) < 24:
            e.append("3d_scene.json: ground.shadow_color is almost black: a pasted-in shadow; use the scene's own shadow colour")
        if "shadow_opacity" in g and not (_is_num(g["shadow_opacity"]) and 0 < g["shadow_opacity"] <= 1):
            e.append("3d_scene.json: ground.shadow_opacity must be above 0 and at most 1")
        if "blur_radius" in g and not (_is_num(g["blur_radius"]) and g["blur_radius"] >= 0):
            e.append("3d_scene.json: ground.blur_radius must be 0 or more")
    props = doc["props"]
    if not isinstance(props, list) or not props:
        return e + ["3d_scene.json: props must list at least one prop"]
    seen = set()
    for p in props:
        where = f"3d_scene.json prop {p.get('id')!r}" if isinstance(p, dict) else "3d_scene.json prop"
        if not isinstance(p, dict) or not isinstance(p.get("id"), str) or not LAYER_ID.match(p["id"]) or p["id"] in seen:
            e.append(f"{where}: needs a unique id of lowercase letters, digits and underscores")
            continue
        seen.add(p["id"])
        model = p.get("model")
        if not isinstance(model, dict) or model.get("kind") not in ("procedural", "glb"):
            e.append(f"{where}: model.kind must be procedural or glb")
        elif model["kind"] == "glb" and (not _safe_rel(model.get("file")) or not str(model["file"]).lower().endswith((".glb", ".gltf"))):
            e.append(f"{where}: a glb model needs a relative .glb/.gltf file")
        elif model["kind"] == "procedural" and model.get("name") not in ("train", "box"):
            e.append(f"{where}: the built-in models are train and box")
        if not any(_is_num(p.get(k)) and p[k] > 0 for k in ("scale", "height_px")):
            e.append(f"{where}: needs scale (px per model unit) or height_px above 0")
        keys = (p.get("path") or {}).get("keys") if isinstance(p.get("path"), dict) else None
        if not isinstance(keys, list) or not keys:
            e.append(f"{where}: path.keys is empty")
            continue
        frames = [k.get("f") for k in keys]
        if not all(isinstance(f, int) and f >= 0 for f in frames) or frames != sorted(set(frames)):
            e.append(f"{where}: path key frames must be whole numbers, strictly increasing")
        for k in keys:
            if not _is_num(k.get("x")) or not _is_num(k.get("z")) or k["z"] <= 0:
                e.append(f"{where}: every path key needs x and a depth z above 0 (frame {k.get('f')})")
        if (p["path"].get("interpolation") or "catmull-rom") != "catmull-rom":
            e.append(f"{where}: path interpolation must be catmull-rom")
    return e


CAMERA_MOVES = ("hold", "truck")      # v3: a slow truck of at most 10 % of the frame, or none (decisions/reject-heavy-camera-...)
MAX_INTENT_SCALE = 1.02               # the intake rejects zoom beyond 2 %, so the declared envelope cannot ask for more


def validate_camera_intent(intent, size: tuple[int, int] | None = None, max_pan_pct: float | None = None) -> list[str]:
    """`camera_intent` of scene_spec.json: {"move": "hold"|"truck", "max_offset_px": [x, y], "max_scale": 1.0}."""
    if not isinstance(intent, dict):
        return ["camera_intent must be an object"]
    e: list[str] = []
    if intent.get("move") not in CAMERA_MOVES:
        e.append(f"camera_intent.move must be one of {', '.join(CAMERA_MOVES)}")
    off = intent.get("max_offset_px")
    if not (_pair(off) and all(_is_num(v) and v >= 0 for v in off)):
        e.append("camera_intent.max_offset_px must be two numbers [x, y], 0 or more (the farthest the camera may move)")
    elif intent.get("move") == "hold" and any(off):
        e.append("camera_intent: a hold cannot move the camera: max_offset_px must be [0, 0]")
    elif size and max_pan_pct is not None and (off[0] > size[0] * max_pan_pct / 100 + 1e-6 or off[1] > size[1] * max_pan_pct / 100 + 1e-6):
        e.append(f"camera_intent.max_offset_px {off} is more than {max_pan_pct:g} % of the {size[0]}x{size[1]} frame: "
                 "a bigger move needs a wider plate than the engine builds")
    scale = intent.get("max_scale", 1.0)
    if not (_is_num(scale) and 1.0 <= scale <= MAX_INTENT_SCALE):
        e.append(f"camera_intent.max_scale must be between 1.0 and {MAX_INTENT_SCALE} (zoom and dolly are not supported)")
    return e


def validate_scene_spec(doc: dict) -> list[str]:
    """scene_spec.json (Layer 1 -> 2): frame size, focal estimate, the locked first frame and the camera intent."""
    e: list[str] = []
    if not _need(doc, ("version", "shot", "width", "height", "aspect", "focal_px", "first_frame", "camera_intent"), "scene_spec.json", e):
        return e
    if not (isinstance(doc["width"], int) and isinstance(doc["height"], int) and doc["width"] > 0 and doc["height"] > 0):
        e.append("scene_spec.json: width and height must be whole numbers above 0")
    elif abs(doc["aspect"] - doc["width"] / doc["height"]) > 1e-3:
        e.append("scene_spec.json: aspect is not width / height")
    if not (_is_num(doc["focal_px"]) and doc["focal_px"] > 0):
        e.append("scene_spec.json: focal_px must be above 0")
    ff = doc["first_frame"]
    if not isinstance(ff, dict) or not _safe_rel(ff.get("file")) or not isinstance(ff.get("sha256"), str):
        e.append("scene_spec.json: first_frame needs a relative file and its sha256")
    return e + [f"scene_spec.json: {m}" for m in validate_camera_intent(doc["camera_intent"], (doc["width"], doc["height"]))
                if isinstance(doc["width"], int) and isinstance(doc["height"], int)]


FX_MAX_PETALS = 400        # petals on screen per layer: modest, the iGPU is for inference (wiki concepts/layer-3c-procedural-fx)
FX_MAX_LIGHTS = 16


def _range2(v, lo: float, hi: float | None = None) -> bool:
    return (isinstance(v, list) and len(v) == 2 and all(_is_num(x) for x in v) and lo <= v[0] <= v[1] and (hi is None or v[1] <= hi))


def _rgb(v) -> bool:
    return isinstance(v, list) and len(v) == 3 and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in v)


def validate_fx_scene(doc: dict) -> list[str]:
    """fx_scene.json (wiki patterns/contracts/timeline-json): seeded petal and glow layers that read the shared camera."""
    e: list[str] = []
    if not _need(doc, ("version", "seed", "camera_track", "layers"), "fx_scene.json", e):
        return e
    if doc["camera_track"] != "timeline.json#camera":
        e.append("fx_scene.json: camera_track must be \"timeline.json#camera\" (one camera for every layer)")
    if not isinstance(doc["seed"], int) or isinstance(doc["seed"], bool) or not 0 <= doc["seed"] < 2 ** 32:
        e.append("fx_scene.json: seed must be a whole number from 0 to 4294967295")
    layers = doc["layers"]
    if not isinstance(layers, list) or not layers:
        return e + ["fx_scene.json: layers must list at least one layer"]
    seen = set()
    for lay in layers:
        where = f"fx_scene.json layer {lay.get('id')!r}" if isinstance(lay, dict) else "fx_scene.json layer"
        if not isinstance(lay, dict) or not isinstance(lay.get("id"), str) or not LAYER_ID.match(lay["id"]) or lay["id"] in seen:
            e.append(f"{where}: needs a unique id of lowercase letters, digits and underscores")
            continue
        seen.add(lay["id"])
        if "seed" in lay and (not isinstance(lay["seed"], int) or isinstance(lay["seed"], bool) or not 0 <= lay["seed"] < 2 ** 32):
            e.append(f"{where}: seed must be a whole number from 0 to 4294967295")
        kind = lay.get("kind")
        if kind == "petals":
            n = lay.get("count")
            if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= FX_MAX_PETALS:
                e.append(f"{where}: count (petals on screen) must be a whole number from 1 to {FX_MAX_PETALS}")
            d = lay.get("depth_z")
            if _is_num(d) and d > 0:
                pass
            elif not (_range2(d, 0) and d[0] > 0):
                e.append(f"{where}: depth_z must be a depth above 0 or [nearest, farthest]")
            for name, lo in (("size_px", 0.5), ("fall_px_s", 0.0), ("sway_px", 0.0)):
                if name in lay and not (_range2(lay[name], lo) and (name != "size_px" or lay[name][0] > 0)):
                    e.append(f"{where}: {name} must be [min, max] with min <= max" + (" and above 0" if name == "size_px" else ""))
            if "wind_px_s" in lay and not _is_num(lay["wind_px_s"]):
                e.append(f"{where}: wind_px_s must be a number (px/s, negative blows left)")
            if "opacity" in lay and not (_is_num(lay["opacity"]) and 0 < lay["opacity"] <= 1):
                e.append(f"{where}: opacity must be above 0 and at most 1")
            if "flutter" in lay and not (_is_num(lay["flutter"]) and 0 <= lay["flutter"] <= 1):
                e.append(f"{where}: flutter must be from 0 (petals keep their pose) to 1 (they spin and tumble)")
            pal = lay.get("palette")
            if not isinstance(pal, list) or not 1 <= len(pal) <= 6 or not all(_rgb(c) for c in pal):
                e.append(f"{where}: palette must list 1 to 6 colours [r, g, b]")
        elif kind == "glow":
            lights = lay.get("lights")
            if not isinstance(lights, list) or not 1 <= len(lights) <= FX_MAX_LIGHTS:
                e.append(f"{where}: lights must list 1 to {FX_MAX_LIGHTS} lights")
                continue
            for k, li in enumerate(lights):
                if not isinstance(li, dict) or not all(_is_num(li.get(a)) for a in ("x", "y")) or not _is_num(li.get("depth_z")) or li["depth_z"] <= 0:
                    e.append(f"{where}: light {k} needs x, y (px on its plane) and a depth_z above 0")
                    continue
                if not _is_num(li.get("radius_px")) or li["radius_px"] <= 0:
                    e.append(f"{where}: light {k} needs radius_px above 0")
                if not _rgb(li.get("color")):
                    e.append(f"{where}: light {k} needs color [r, g, b]")
                if "intensity" in li and not (_is_num(li["intensity"]) and 0 < li["intensity"] <= 1.5):
                    e.append(f"{where}: light {k} intensity must be above 0 and at most 1.5")
                if "flicker" in li and not (_is_num(li["flicker"]) and 0 <= li["flicker"] <= 0.6):
                    e.append(f"{where}: light {k} flicker must be from 0 to 0.6")
        else:
            e.append(f"{where}: kind must be petals or glow")
    return e


def check(errors: list[str]) -> None:
    if errors:
        raise ContractError("contract check failed:\n  " + "\n  ".join(errors))
