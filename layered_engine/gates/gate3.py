"""Gate 3 — approve the motion and composite preview of a shot (task TASK-030). UI-free.

Spec: wiki concepts/approval-gates, concepts/layer-4-composite-and-encode, patterns/contracts/timeline-json.

What this gate reviews is what the earlier steps already rendered: the articulated rig preview, the prop and FX renders,
the secondary bake and the sprite-swap tracks. `checks()` lists their measured results; `make_proxy()` cuts the 12 fps,
low-res proxy the person actually watches before any full encode.

The things Gate 3 lets you change are *tweaks*. They are not written into the approved files: each change writes a new
`gates/gate_3_tweaks_vNNN.json` that holds the whole current set, and the renderers lay it over the base files
(`apply_timeline`, `apply_3d_scene`, `apply_fx_scene`, `apply_secondary`, `effective_face_hand`):

    z_index                 {track id: z}                 stacking order of the timeline's tracks
    shadow_blur_radius      px                            soft edge of the prop shadow
    fx_intensity            {fx layer id: 0..2}           multiplies glow intensity / petal opacity
    camera_keys             the keys of the camera move   retimed, but only inside the Gate 1 envelope
    secondary               {chain id: {stiffness, damping, inertia}}   re-baked by `rebake_secondary`
    lipsync_offset_frames   whole frames                  shifts the Rhubarb mouth cues against the audio

Approval records the sha256 of everything it covers in `gates/gate_3_vNNN.json`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np

from layered_engine import media
from layered_engine.errors import UserError
from layered_engine.gates import common, gate1, gate2
from layered_engine.intake.shots import read_shots
from layered_engine.layers.clean_plate import latest_version
from layered_engine.motion import face_hand, secondary
from layered_engine.project import append_event, load_project, now_iso
from layered_engine.render import articulated, camera

GATE = 3
PASS, FAIL, MISSING, NA, MANUAL = gate2.PASS, gate2.FAIL, gate2.MISSING, gate2.NA, gate2.MANUAL
TWEAKS = "gate_3_tweaks"
PROXY_FPS = 12
PROXY_HEIGHT = 240
CAMERA_TOL_PX = 0.5          # a spline between keys may overshoot the envelope by this much before it counts
MAX_SHADOW_BLUR = 60.0
MAX_FX_SCALE = 2.0
MAX_LIPSYNC_OFFSET = 24
CHAIN_RANGES = {"stiffness": (0.0, 1.0), "damping": (0.0, 1.0), "inertia": (0.0, 1.0)}


def shot_dir(project_dir: Path, shot_id: str) -> Path:
    return Path(project_dir) / "shots" / shot_id


def _json(path: Path | None):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path is not None and Path(path).is_file() else None


def _timeline(project_dir: Path, shot_id: str) -> dict | None:
    return _json(shot_dir(project_dir, shot_id) / "timeline.json")


# -- the camera envelope -----------------------------------------------------------------------------------------------

def envelope(project_dir: Path, shot_id: str, timeline: dict | None = None) -> dict | None:
    """x range, y range and max scale the camera may use: Gate 1's declared intent, else the timeline's own."""
    spec = gate1.latest_scene_spec(project_dir, shot_id)
    timeline = timeline or _timeline(project_dir, shot_id)
    if spec:
        # the intent is in pixels of the locked first frame, the timeline's camera in pixels of its own (proxy) frame
        kx = timeline["width"] / spec["width"] if timeline else 1.0
        ky = timeline["height"] / spec["height"] if timeline else 1.0
        mx, my = spec["camera_intent"]["max_offset_px"]
        return {"x": [-mx * kx, mx * kx], "y": [-my * ky, my * ky], "max_scale": spec["camera_intent"]["max_scale"],
                "from": "Gate 1 camera intent"}
    cam = (timeline or {}).get("camera") or {}
    env = cam.get("envelope")
    if not env:
        return None
    return {"x": env["max_offset_px"], "y": env.get("max_offset_y_px", [0.0, 0.0]), "max_scale": env.get("max_scale", 1.0),
            "from": "the timeline's measured envelope"}


def camera_problems(keys: list[dict], total_frames: int, env: dict | None) -> list[str]:
    """Why `keys` is not an acceptable camera move for a shot of `total_frames` frames inside `env`."""
    e = []
    if not isinstance(keys, list) or len(keys) < 2:
        return ["the camera needs at least two keys"]
    for k in keys:
        if not isinstance(k, dict) or not isinstance(k.get("f"), int) or any(not isinstance(k.get(c), (int, float)) for c in camera.CHANNELS if c in k) \
                or any(c not in k for c in ("cam_x", "cam_y", "zoom", "roll_deg")):
            return ["every camera key needs a whole frame f and cam_x, cam_y, zoom, roll_deg"]
    frames = [k["f"] for k in keys]
    if frames != sorted(set(frames)):
        return ["camera key frames must be strictly increasing"]
    if frames[0] != 0 or frames[-1] != total_frames - 1:
        e.append(f"the first and last camera keys must stay on frames 0 and {total_frames - 1}: retime the keys in between")
    full = [{**camera.REST, **k} for k in keys]
    track = camera.evaluate(full, np.arange(total_frames))
    if env:
        for axis, name in (("x", "cam_x"), ("y", "cam_y")):
            lo, hi = env[axis]
            if track[name].min() < lo - CAMERA_TOL_PX or track[name].max() > hi + CAMERA_TOL_PX:
                e.append(f"the camera leaves its envelope on {name}: it reaches {track[name].min():.1f}..{track[name].max():.1f} px but "
                         f"{env['from']} allows {lo:.1f}..{hi:.1f}; going outside it means making the plates again (Layer 2d)")
        if track["zoom"].max() > env["max_scale"] + 1e-6 or track["zoom"].min() < 1.0 / env["max_scale"] - 1e-6:
            e.append(f"the camera zooms beyond the envelope (max scale {env['max_scale']})")
    return e


# -- tweaks ------------------------------------------------------------------------------------------------------------

def latest_tweaks(project_dir: Path, shot_id: str) -> dict:
    """The current tweak set ({} when nothing was ever changed)."""
    files = sorted(common.gates_dir(project_dir, shot_id).glob(f"{TWEAKS}_v[0-9][0-9][0-9].json"))
    return _json(files[-1])["tweaks"] if files else {}


def tweaks_version(project_dir: Path, shot_id: str) -> int:
    return common.next_number(common.gates_dir(project_dir, shot_id), TWEAKS) - 1


def _check_tweaks(project_dir: Path, shot_id: str, t: dict) -> None:
    timeline = _timeline(project_dir, shot_id)
    problems = []
    if "z_index" in t:
        known = {tr["id"] for tr in (timeline or {}).get("tracks", [])}
        for tid, z in t["z_index"].items():
            if timeline is not None and tid not in known:
                problems.append(f"z_index: no track {tid!r} in the timeline (it has {', '.join(sorted(known))})")
            if not isinstance(z, int) or isinstance(z, bool) or z < 0:
                problems.append(f"z_index {tid}: must be a whole number, 0 or more")
    if "shadow_blur_radius" in t and not (isinstance(t["shadow_blur_radius"], (int, float)) and 0 <= t["shadow_blur_radius"] <= MAX_SHADOW_BLUR):
        problems.append(f"shadow_blur_radius must be between 0 and {MAX_SHADOW_BLUR:g} px")
    for lid, v in t.get("fx_intensity", {}).items():
        if not (isinstance(v, (int, float)) and 0 <= v <= MAX_FX_SCALE):
            problems.append(f"fx_intensity {lid}: must be between 0 and {MAX_FX_SCALE:g}")
    if "lipsync_offset_frames" in t and not (isinstance(t["lipsync_offset_frames"], int) and abs(t["lipsync_offset_frames"]) <= MAX_LIPSYNC_OFFSET):
        problems.append(f"lipsync_offset_frames must be a whole number between -{MAX_LIPSYNC_OFFSET} and {MAX_LIPSYNC_OFFSET}")
    for cid, params in t.get("secondary", {}).items():
        for k, v in params.items():
            lo, hi = CHAIN_RANGES.get(k, (None, None))
            if lo is None:
                problems.append(f"secondary {cid}: only {', '.join(CHAIN_RANGES)} can be tweaked (got {k})")
            elif not (isinstance(v, (int, float)) and lo <= v <= hi):
                problems.append(f"secondary {cid}.{k}: must be between {lo:g} and {hi:g}")
    if "camera_keys" in t:
        if timeline is None:
            problems.append("camera_keys: the shot has no timeline.json yet (run `lve camera-test`)")
        else:
            problems += camera_problems(t["camera_keys"], timeline["total_frames"], envelope(project_dir, shot_id, timeline))
    if problems:
        raise UserError("; ".join(problems))


def set_tweaks(project_dir: Path, shot_id: str, note: str = "", **changes) -> dict:
    """Change tweaks. Dict-valued ones merge key by key; None removes a tweak (a key inside a dict too). Writes a new version."""
    project_dir = Path(project_dir)
    known = {"z_index", "shadow_blur_radius", "fx_intensity", "camera_keys", "secondary", "lipsync_offset_frames"}
    unknown = sorted(set(changes) - known)
    if unknown:
        raise UserError(f"unknown tweak {', '.join(unknown)}; the tweaks are {', '.join(sorted(known))}")
    if gate2.status(project_dir, shot_id) != "approved":
        raise UserError(f"Gate 2 is not approved for {shot_id} (or changed since): approve the cutouts before tweaking the motion")
    current = copy.deepcopy(latest_tweaks(project_dir, shot_id))
    for key, value in changes.items():
        if value is None:
            current.pop(key, None)
        elif key in ("z_index", "fx_intensity"):
            merged = {**current.get(key, {}), **value}
            current[key] = {k: v for k, v in merged.items() if v is not None}
        elif key == "secondary":
            merged = {cid: {**current.get("secondary", {}).get(cid, {}), **params} for cid, params in value.items()}
            current["secondary"] = {**{c: p for c, p in current.get("secondary", {}).items() if c not in merged}, **merged}
        else:
            current[key] = value
    current = {k: v for k, v in current.items() if v not in ({}, None)}
    _check_tweaks(project_dir, shot_id, current)
    previous = latest_tweaks(project_dir, shot_id)
    path = common.write_new_json(common.gates_dir(project_dir, shot_id), TWEAKS,
                                 {"version": 1, "shot": shot_id, "time": now_iso(), "tweaks": current, "note": note})
    append_event(project_dir, "gate_3_tweak", shot=shot_id, previous=previous, tweaks=current, changed=sorted(changes),
                 files=[common.rel(project_dir, path)], note=note)
    return current


def apply_timeline(timeline: dict, tweaks: dict) -> dict:
    """The timeline with the z-index and camera tweaks laid over it (a copy)."""
    out = copy.deepcopy(timeline)
    for tr in out.get("tracks", []):
        if tr["id"] in tweaks.get("z_index", {}):
            tr["z_index"] = tweaks["z_index"][tr["id"]]
    if "camera_keys" in tweaks:
        out["camera"]["keys"] = copy.deepcopy(tweaks["camera_keys"])
    return out


def apply_3d_scene(scene: dict, tweaks: dict) -> dict:
    out = copy.deepcopy(scene)
    if "shadow_blur_radius" in tweaks:
        out.setdefault("ground", {})["blur_radius"] = float(tweaks["shadow_blur_radius"])
    return out


def apply_fx_scene(scene: dict, tweaks: dict) -> dict:
    """Glow intensity and petal opacity scaled by `fx_intensity` (capped at what the contract allows)."""
    out = copy.deepcopy(scene)
    for layer in out.get("layers", []):
        scale = tweaks.get("fx_intensity", {}).get(layer["id"])
        if scale is None:
            continue
        if layer["kind"] == "glow":
            for light in layer["lights"]:
                light["intensity"] = round(min(light["intensity"] * scale, 1.5), 4)
        else:
            layer["opacity"] = round(min(layer.get("opacity", 1.0) * scale, 1.0), 4)
    return out


def apply_secondary(chains: dict, tweaks: dict) -> dict:
    out = copy.deepcopy(chains)
    for cid, params in tweaks.get("secondary", {}).items():
        if cid not in out:
            raise UserError(f"no secondary chain {cid!r} (the shot has {', '.join(sorted(out))})")
        out[cid].update(params)
    return out


def effective_face_hand(project_dir: Path, shot_id: str) -> dict:
    """The newest face_hand_tracks with the lip-sync offset tweak applied (mouth cues re-timed from the raw Rhubarb file)."""
    folder = latest_version(shot_dir(project_dir, shot_id) / "motion", "facehand_v")
    doc = _json(folder / "face_hand_tracks.json") if folder else None
    if doc is None:
        raise UserError(f"{shot_id} has no face and hand tracks: run `lve facehand` first")
    offset = latest_tweaks(project_dir, shot_id).get("lipsync_offset_frames")
    char_id = next(iter(doc["characters"]))
    mouth = doc["characters"][char_id].get("mouth")
    if offset is None or mouth is None or mouth.get("offset_frames") == offset:
        return doc
    raw = doc.get("lipsync_raw")
    if not raw or not (folder / raw).is_file():
        raise UserError("the mouth did not come from audio (no Rhubarb file): lipsync_offset_frames does not apply")
    out = copy.deepcopy(doc)
    labels = face_hand.mouth_from_rhubarb(face_hand.read_rhubarb(_json(folder / raw)), doc["duration_frames"], doc["fps"], offset)
    out["characters"][char_id]["mouth"] = face_hand._step_channel(labels, face_hand.MOUTH_MIN_HOLD, "rhubarb",
                                                                  offset_frames=offset, step=face_hand.MOUTH_STEP)
    return out


def rebake_secondary(project_dir: Path, shot_id: str, note: str = "") -> dict:
    """Bake the secondary chains again with the stiffness/damping/inertia tweaks (seconds, local, deterministic)."""
    project_dir = Path(project_dir)
    from layered_engine.layers.parts import latest_parts

    char_id = articulated.load_rig(latest_parts(project_dir, shot_id))["doc"]["character"]
    chains = apply_secondary(secondary.chains_from_manifest(project_dir, shot_id, char_id), latest_tweaks(project_dir, shot_id))
    res = secondary.bake_project(project_dir, shot_id, chains)
    append_event(project_dir, "gate_3_rebake", shot=shot_id, folder=res["folder"], new_version=res["new_version"],
                 input_hash=res["input_hash"], note=note)
    return res


# -- previews and the 12 fps proxy ----------------------------------------------------------------------------------------

def preview_sources(project_dir: Path, shot_id: str) -> list[dict]:
    """Preview videos that exist for the shot: the composite of all its layers, the articulated rig, the 3D props, the FX."""
    out = []
    root = shot_dir(project_dir, shot_id)
    for kind, parent, prefix in (("composite", root / "preview", "comp_v"), ("rig", root / "preview", "rig_v"), ("props", root / "props", "render_v"), ("fx", root / "fx", "render_v")):
        folder = common.latest_folder(parent, prefix) if parent.is_dir() else None
        if folder and (folder / "preview.mp4").is_file():
            out.append({"kind": kind, "folder": common.rel(project_dir, folder), "file": common.rel(project_dir, folder / "preview.mp4")})
    return out


def latest_proxy(project_dir: Path, shot_id: str) -> Path | None:
    folder = common.latest_folder(shot_dir(project_dir, shot_id) / "preview", "proxy_v")
    return folder / "proxy.mp4" if folder and (folder / "proxy.mp4").is_file() else None


def make_proxy(project_dir: Path, shot_id: str, kind: str | None = None, note: str = "") -> dict:
    """Cut a 12 fps, 240 px high copy of a preview video to shots/<id>/preview/proxy_vNNN/proxy.mp4."""
    project_dir = Path(project_dir)
    sources = preview_sources(project_dir, shot_id)
    if not sources:
        raise UserError(f"{shot_id} has no preview video yet: run `lve compose-preview`, `lve rig-preview`, `lve prop` or `lve fx` first")
    src = next((s for s in sources if s["kind"] == kind), None) if kind else sources[0]
    if src is None:
        raise UserError(f"{shot_id} has no {kind} preview (it has {', '.join(s['kind'] for s in sources)})")
    path = project_dir / src["file"]
    info = media.probe(path)
    step = max(1, round(info["fps"] / PROXY_FPS))
    h = min(PROXY_HEIGHT, info["height"]) // 2 * 2
    w = round(info["width"] * h / info["height"]) // 2 * 2
    folder = common.new_folder(shot_dir(project_dir, shot_id) / "preview", "proxy_v")
    n = 0
    with media.VideoWriter(folder / "proxy.mp4", w, h, info["fps"] / step, crf=23) as writer:
        for i, frame in enumerate(media.iter_frames(path)):
            if i % step == 0:
                writer.write(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA))
                n += 1
    record = {"shot": shot_id, "source": src, "source_fps": info["fps"], "fps": info["fps"] / step, "size": [w, h], "frames": n,
              "time": now_iso(), "note": note}
    (folder / "proxy.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "gate_3_proxy", shot=shot_id, folder=common.rel(project_dir, folder), source=src["file"], frames=n, note=note)
    return {**record, "folder": common.rel(project_dir, folder), "file": common.rel(project_dir, folder / "proxy.mp4")}


# -- checks ------------------------------------------------------------------------------------------------------------

def _report(project_dir: Path, shot_id: str, parent: str, prefix: str) -> tuple[Path | None, dict | None]:
    folder = common.latest_folder(shot_dir(project_dir, shot_id) / parent, prefix)
    return folder, _json(folder / "report.json") if folder else None


def _c(cid, label, state, detail, required=True):
    return {"id": cid, "label": label, "state": state, "detail": detail, "required": required}


def checks(project_dir: Path, shot_id: str) -> list[dict]:
    project_dir = Path(project_dir)
    root = shot_dir(project_dir, shot_id)
    tweaks = latest_tweaks(project_dir, shot_id)
    out = []

    has_parts = common.latest_folder(root / "layers", "parts_v") is not None
    folder, rep = _report(project_dir, shot_id, "preview", "rig_v")
    if rep is None:
        out.append(_c("rig", "Joint smoothness and joint gaps", MISSING if has_parts else NA,
                      f"no rig preview yet: run `lve rig-preview {project_dir.name} {shot_id}`" if has_parts else "the character is not split into parts",
                      required=has_parts))
    else:
        s, g = rep["smoothness"], rep["joint_gaps"]
        stalled = sum(c["stalled_keys"] for c in s["channels"].values())
        out.append(_c("rig", "Joint smoothness and joint gaps", PASS if rep["passed"] else FAIL,
                      f"{folder.name}: {rep['frames']} frames; " + ("no stop-and-go, no joint gaps" if rep["passed"] else
                      f"{stalled} stalled key(s), worst joint gap {g['worst_missing_px']} px")))

    timeline = _timeline(project_dir, shot_id)
    shot = next((s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id), {})
    still = (shot.get("camera") or {}).get("move", "hold") == "hold"
    if timeline is None:
        out.append(_c("camera", "Camera inside its envelope", NA if still else MISSING,
                      "the camera does not move" if still else f"no timeline yet: run `lve camera-test {project_dir.name} {shot_id}`", required=not still))
        tracks = []
    else:
        tl = apply_timeline(timeline, tweaks)
        env = envelope(project_dir, shot_id, timeline)
        probs = camera_problems(tl["camera"]["keys"], tl["total_frames"], env)
        out.append(_c("camera", "Camera inside its envelope", FAIL if probs else PASS,
                      probs[0] if probs else f"{len(tl['camera']['keys'])} keys over {tl['total_frames']} frames, inside {env['from'] if env else 'no declared envelope'}"
                      + (" (retimed)" if "camera_keys" in tweaks else "")))
        tracks = tl["tracks"]
    zs = [t["z_index"] for t in tracks]
    if tracks:
        out.append(_c("z_order", "Track z-order", FAIL if len(set(zs)) != len(zs) else PASS,
                      "two tracks share a z-index: " + ", ".join(sorted({t["id"] for t in tracks if zs.count(t["z_index"]) > 1}))
                      if len(set(zs)) != len(zs) else "tracks " + " < ".join(t["id"] for t in sorted(tracks, key=lambda t: t["z_index"])), required=False))
    out.append(_c("limb_order", "Limb z-order", MANUAL if has_parts else NA,
                  "look at the preview: no limb should pass in front of or behind the wrong part" if has_parts else "no articulated character", required=False))

    for cid, label, scene, parent in (("props", "3D prop and shadow", "3d_scene.json", "props"), ("fx", "Shader FX", "fx_scene.json", "fx")):
        folder, rep = _report(project_dir, shot_id, parent, "render_v")
        if rep is None:
            wanted = (root / scene).is_file()
            out.append(_c(cid, label, MISSING if wanted else NA,
                          f"{scene} exists but nothing was rendered: run `lve {'prop' if cid == 'props' else 'fx'} {project_dir.name} {shot_id}`" if wanted else f"no {scene}",
                          required=False))
        else:
            out.append(_c(cid, label, PASS if rep["passed"] else FAIL, f"{folder.name}: " + ("checks passed" if rep["passed"] else "its own checks failed (see report.json)"), required=False))

    sec_folder, sec = _report(project_dir, shot_id, "motion", "secondary_v")
    if sec is None:
        out.append(_c("secondary", "Secondary motion", NA, "no secondary chains baked", required=False))
    else:
        baked = (_json(sec_folder / "secondary_motion.json") or {}).get("params", {})
        stale = [cid for cid, p in tweaks.get("secondary", {}).items() if any(abs(baked.get(cid, {}).get(k, p[k] + 1) - p[k]) > 1e-12 for k in p)]
        out.append(_c("secondary", "Secondary motion", MISSING if stale else PASS,
                      f"{', '.join(stale)}: stiffness/damping changed, bake again" if stale else
                      f"{sec_folder.name}: {', '.join(sorted(sec['chains']))}", required=bool(stale)))

    fh_folder, fh = _report(project_dir, shot_id, "motion", "facehand_v")
    if fh is None:
        out.append(_c("swaps", "Sprite-swap flicker", NA, "no hand or face tracks", required=False))
    else:
        bad = {n: c for n, c in fh["channels"].items() if isinstance(c, dict) and (c.get("short_runs") or c.get("flips"))}
        out.append(_c("swaps", "Sprite-swap flicker", FAIL if bad else PASS,
                      f"{fh_folder.name}: " + (", ".join(f"{n} has {c['short_runs']} short run(s), {c['flips']} flip(s)" for n, c in bad.items()) if bad
                                               else "no sprite shows for less than its minimum hold"), required=False))
        offset = tweaks.get("lipsync_offset_frames")
        out.append(_c("lipsync", "Lip sync", MANUAL if "mouth" in fh["channels"] else NA,
                      f"offset {offset if offset is not None else 'as built'}: watch a line of dialogue against the audio" if "mouth" in fh["channels"] else "no mouth track",
                      required=False))

    sources = preview_sources(project_dir, shot_id)
    proxy = latest_proxy(project_dir, shot_id)
    if not sources:
        out.append(_c("proxy", "12 fps proxy preview", NA, "no preview video exists yet, so there is nothing to watch", required=False))
    elif proxy is None:
        out.append(_c("proxy", "12 fps proxy preview", MISSING, "make the proxy and watch it before approving"))
    else:
        rec = _json(proxy.with_name("proxy.json")) or {}
        newer = [s for s in sources if (project_dir / s["file"]).stat().st_mtime > proxy.stat().st_mtime]
        out.append(_c("proxy", "12 fps proxy preview", MISSING if newer else PASS,
                      f"{proxy.parent.name} is older than the {newer[0]['kind']} preview: make the proxy again" if newer else
                      f"{proxy.parent.name}: {rec.get('frames', '?')} frames at {rec.get('fps', PROXY_FPS):g} fps from the {rec.get('source', {}).get('kind', '?')} preview"))
    return out


def blockers(checklist: list[dict]) -> list[str]:
    return gate2.blockers(checklist)


# -- approval --------------------------------------------------------------------------------------------------------

def _covered(project_dir: Path, shot_id: str) -> tuple[list[str], dict]:
    root = shot_dir(project_dir, shot_id)
    rels, names = [], {}
    for key, parent, prefix, files in (("rig_preview", "preview", "rig_v", ["report.json", "preview.mp4"]),
                                       ("props", "props", "render_v", ["report.json"]), ("fx", "fx", "render_v", ["report.json"]),
                                       ("proxy", "preview", "proxy_v", ["proxy.mp4", "proxy.json"]),
                                       ("secondary", "motion", "secondary_v", ["secondary_motion.json"]),
                                       ("face_hand", "motion", "facehand_v", ["face_hand_tracks.json"]),
                                       ("motion", "motion", "v", ["motion_keyframes.json"])):
        folder = common.latest_folder(root / parent, prefix) if (root / parent).is_dir() else None
        names[key] = folder.name if folder else None
        rels += [common.rel(project_dir, folder / f) for f in files if folder and (folder / f).is_file()]
    for name in ("timeline.json", "3d_scene.json", "fx_scene.json"):
        if (root / name).is_file():
            rels.append(common.rel(project_dir, root / name))
    names["tweaks"] = tweaks_version(project_dir, shot_id)
    tw = common.gates_dir(project_dir, shot_id) / f"{TWEAKS}_v{names['tweaks']:03d}.json"
    if names["tweaks"] and tw.is_file():
        rels.append(common.rel(project_dir, tw))
    return rels, names


def status(project_dir: Path, shot_id: str) -> str:
    state = common.record_status(project_dir, shot_id, GATE)
    if state != "approved":
        return state
    rec = common.latest_record(project_dir, shot_id, GATE)
    return "approved" if _covered(project_dir, shot_id)[1] == rec["versions"] else "changed"


def approve(project_dir: Path, shot_id: str, note: str = "") -> dict:
    project_dir = Path(project_dir)
    if gate2.status(project_dir, shot_id) != "approved":
        raise UserError(f"Gate 2 is not approved for {shot_id} (or changed since): approve the cutouts and plate before the motion")
    checklist = checks(project_dir, shot_id)
    problems = blockers(checklist)
    if problems:
        raise UserError("Gate 3 cannot be approved yet:\n  " + "\n  ".join(problems))
    rels, names = _covered(project_dir, shot_id)
    files = common.hash_files(project_dir, rels)
    record = {"gate": GATE, "time": now_iso(), "shot": shot_id, "versions": names, "tweaks": latest_tweaks(project_dir, shot_id),
              "checks": [{k: c[k] for k in ("id", "state", "detail")} for c in checklist], "files": files, "note": note}
    path = common.write_new_json(common.gates_dir(project_dir, shot_id), "gate_3", record)
    digest = common.hash_files(project_dir, [common.rel(project_dir, path)])
    append_event(project_dir, "gate_3_approved", shot=shot_id, versions=names, tweaks=record["tweaks"],
                 inputs_hash=f"sha256:{next(iter(digest.values()))}", files=[common.rel(project_dir, path), *rels[:20]], note=note)
    return record
