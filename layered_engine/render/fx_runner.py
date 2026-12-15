"""Layer 3c: procedural shader FX, falling petals and lamp glow, rendered headless (task TASK-029, Phase 4).

Spec: wiki concepts/layer-3c-procedural-fx, patterns/rendering/shader-fx-petals-glow, patterns/contracts/timeline-json.

`web/fx/` is a small WebGL2 page driven in headless Chromium by the same Playwright session as the 3D props
(`three_runner.Session`). This module plans: it turns `fx_scene.json` (a seed and a list of petal / glow layers) and the shot's
`timeline.json` camera track into a replay spec, and the page draws. Per frame and per layer it writes
    fx_<id>_####.png      one transparent pass, straight alpha, at the shot's frame size
`composite_passes` lays the passes between the planes of the multiplane camera by their depth_z.

Determinism. Nothing in the page uses a clock or Math.random. A petal's place at time t is a closed-form function of
(layer seed, petal id, t) computed in the vertex shader from an integer hash, so one seed gives one picture, in any frame
order, in any session. `report.json` carries a digest of every layer's pixels; `verify_deterministic` renders again in a fresh
browser and compares.

Parallax. Petals and lights are placed on planes at a `depth_z` and projected with the camera's own formula
(render/camera.py `plane_matrix`, the same one the planes and the 3D props use), so a pan moves a near petal faster than a far one.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.project import append_event, resolve_project
from layered_engine.render import camera, three_runner

SCENE_FILE = "fx_scene.json"
PAGE = "/fx/index.html"
GLOW_TOL_PX = 0.75              # the drawn glow's centre vs plane_matrix of its light, per frame
MAX_INSTANCES = 4 * contracts.FX_MAX_PETALS   # a pan that needs more petals than this to fill the picture is refused
FLICKER_HZ = 5.0                # how fast a lamp's brightness wanders
DEFAULT_PETALS = {"size_px": [11.0, 20.0], "fall_px_s": [26.0, 52.0], "sway_px": [10.0, 26.0], "wind_px_s": -14.0, "opacity": 0.92, "flutter": 1.0,
                  "palette": [[255, 208, 222], [250, 182, 204], [255, 226, 232]]}


# -- the scene file -----------------------------------------------------------------------------------------------------------

def example_scene(size: tuple[int, int], z_ref: float = 1.0) -> dict:
    """A starting fx_scene.json: cherry petals drifting past, and one warm street lamp."""
    w, h = size
    return {"version": 1, "seed": 2024, "camera_track": "timeline.json#camera",
            "layers": [{"id": "petals", "kind": "petals", "count": 70, "depth_z": [round(z_ref * 0.7, 3), round(z_ref * 2.2, 3)], **DEFAULT_PETALS},
                       {"id": "lamp_glow", "kind": "glow",
                        "lights": [{"x": round(w * 0.72, 1), "y": round(h * 0.45, 1), "depth_z": round(z_ref * 1.5, 3), "radius_px": round(h * 0.14, 1),
                                    "color": [255, 214, 140], "intensity": 0.85, "flicker": 0.12}]}]}


def _check_scene(scene: dict) -> dict:
    contracts.check(contracts.validate_fx_scene(scene))
    return scene


def load_scene(path: Path) -> dict:
    try:
        return _check_scene(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise UserError(f"cannot read {path}: {exc}") from exc


def layer_seed(scene_seed: int, layer: dict) -> int:
    """The 32-bit seed of one layer: its own `seed` if it has one, else derived from the scene seed and the layer id."""
    if "seed" in layer:
        return int(layer["seed"])
    return zlib.crc32(f"{scene_seed}/{layer['id']}".encode("utf-8")) & 0xFFFFFFFF


def depth_range(layer: dict) -> tuple[float, float]:
    """(nearest, farthest) depth_z of a petal layer; a glow layer's is the range of its lights."""
    if layer["kind"] == "glow":
        zs = [float(li["depth_z"]) for li in layer["lights"]]
        return min(zs), max(zs)
    d = layer["depth_z"]
    return (float(d), float(d)) if isinstance(d, (int, float)) else (float(d[0]), float(d[1]))


# -- planning -----------------------------------------------------------------------------------------------------------------

def petal_domain(layer: dict, track: dict, size: tuple[int, int], z_ref: float) -> tuple[list[float], int]:
    """([x0, y0, w, h] in plane px, number of petals): a region that covers the frame on the layer's planes at every frame of the
    camera track, plus a margin for petal size and sway. The petals wrap inside it; their number keeps `count` on screen."""
    w, h = size
    centre = ((w - 1) / 2.0, (h - 1) / 2.0)
    zmin, zmax = depth_range(layer)
    corners = np.array([[-0.5, -0.5, 1], [w - 0.5, -0.5, 1], [-0.5, h - 0.5, 1], [w - 0.5, h - 0.5, 1]], np.float64)
    lo = np.full(2, np.inf)
    hi = np.full(2, -np.inf)
    for i in range(len(track["cam_x"])):
        cam = camera.cam_at(track, i)
        for z in {zmin, zmax}:
            M = np.vstack([camera.plane_matrix(z, z_ref, cam, (0, 0), centre), [0, 0, 1]])
            pts = (np.linalg.inv(M) @ corners.T).T[:, :2]
            lo, hi = np.minimum(lo, pts.min(axis=0)), np.maximum(hi, pts.max(axis=0))
    big = layer.get("size_px", DEFAULT_PETALS["size_px"])[1]
    sway = layer.get("sway_px", DEFAULT_PETALS["sway_px"])[1]
    margin = (big + sway) * z_ref / zmin + 8.0
    domain = [float(lo[0] - margin), float(lo[1] - margin), float(hi[0] - lo[0] + 2 * margin), float(hi[1] - lo[1] + 2 * margin)]
    total = int(math.ceil(layer["count"] * domain[2] * domain[3] / (w * h)))
    if total > MAX_INSTANCES:
        raise UserError(f"layer {layer['id']!r}: the camera travels so far that {total} petals would be needed to keep {layer['count']} on screen "
                        f"(limit {MAX_INSTANCES}); lower count or split the shot")
    return domain, total


def _flicker(rng: np.random.Generator, frames: int, fps: float) -> np.ndarray:
    """Smooth wandering in [-1, 1], one value per frame: value noise at FLICKER_HZ with cosine interpolation."""
    nodes = rng.random(int(math.ceil(frames / fps * FLICKER_HZ)) + 3) * 2.0 - 1.0
    pos = np.arange(frames) / fps * FLICKER_HZ
    i = np.floor(pos).astype(int)
    t = (1.0 - np.cos((pos - i) * math.pi)) / 2.0
    return nodes[i] * (1 - t) + nodes[i + 1] * t


def glow_frames(layer: dict, seed: int, track: dict, size: tuple[int, int], z_ref: float, fps: float) -> list[list[dict]]:
    """Per frame, per light: where it is on screen (the camera's own projection), how big, how strong."""
    w, h = size
    centre = ((w - 1) / 2.0, (h - 1) / 2.0)
    frames = len(track["cam_x"])
    noise = [_flicker(np.random.default_rng([seed, k]), frames, fps) for k in range(len(layer["lights"]))]
    out = []
    for i in range(frames):
        cam = camera.cam_at(track, i)
        row = []
        for k, li in enumerate(layer["lights"]):
            M = camera.plane_matrix(float(li["depth_z"]), z_ref, cam, (0, 0), centre)
            sx, sy = M @ np.array([li["x"], li["y"], 1.0])
            scale = float(math.hypot(M[0, 0], M[1, 0]))
            strength = float(li.get("intensity", 0.8)) * (1.0 + float(li.get("flicker", 0.0)) * float(noise[k][i]))
            row.append({"x": float(sx), "y": float(sy), "r": float(li["radius_px"]) * scale, "k": max(strength, 0.0), "color": li["color"]})
        out.append(row)
    return out


def build_spec(scene: dict, timeline: dict, seed: int | None = None) -> dict:
    """The replay spec the page draws from."""
    size = (int(timeline["width"]), int(timeline["height"]))
    z_ref = float(timeline.get("z_ref", 1.0))
    frames = int(timeline["total_frames"])
    fps = float(timeline["fps"])
    base = int(scene["seed"] if seed is None else seed)
    track = camera.evaluate(timeline["camera"]["keys"], np.arange(frames))
    cams = [camera.cam_at(track, i) for i in range(frames)]
    layers = []
    for lay in scene["layers"]:
        ls = layer_seed(base, lay)
        if lay["kind"] == "petals":
            domain, total = petal_domain(lay, track, size, z_ref)
            zmin, zmax = depth_range(lay)
            layers.append({"id": lay["id"], "kind": "petals", "seed": ls, "total": total, "domain": domain, "depth": [zmin, zmax],
                           **{k: lay.get(k, DEFAULT_PETALS[k]) for k in ("size_px", "fall_px_s", "sway_px", "wind_px_s", "opacity", "flutter", "palette")}})
            layers[-1].update(size=layers[-1].pop("size_px"), fall=layers[-1].pop("fall_px_s"), sway=layers[-1].pop("sway_px"),
                              wind=float(layers[-1].pop("wind_px_s")), opacity=float(layers[-1]["opacity"]), flutter=float(layers[-1]["flutter"]))
        else:
            layers.append({"id": lay["id"], "kind": "glow", "seed": ls, "frames": glow_frames(lay, ls, track, size, z_ref, fps),
                           "depth": list(depth_range(lay))})
    return {"width": size[0], "height": size[1], "fps": fps, "z_ref": z_ref, "frames": frames, "seed": base, "cameras": cams, "layers": layers}


# -- measuring ------------------------------------------------------------------------------------------------------------------

def glow_centre_error(pass_rgba: np.ndarray, lights: list[dict]) -> float | None:
    """Largest distance (px) between a light's planned screen position and the alpha-weighted centre of what was drawn.
    Only lights whose whole neighbourhood is inside the frame and clear of other lights are measured; None if there are none."""
    h, w = pass_rgba.shape[:2]
    a = pass_rgba[..., 3].astype(np.float64) / 255.0
    worst = None
    for k, li in enumerate(lights):
        r = li["r"]
        if r < 3 or any(math.hypot(li["x"] - o["x"], li["y"] - o["y"]) < 4 * max(r, o["r"]) for j, o in enumerate(lights) if j != k):
            continue
        half = int(math.ceil(1.6 * r))
        x0, y0 = int(round(li["x"])) - half, int(round(li["y"])) - half
        if x0 < 0 or y0 < 0 or x0 + 2 * half + 1 > w or y0 + 2 * half + 1 > h:
            continue
        win = a[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1]
        if win.sum() < 1e-6:
            continue
        ys, xs = np.mgrid[y0:y0 + 2 * half + 1, x0:x0 + 2 * half + 1]
        err = math.hypot((win * xs).sum() / win.sum() - li["x"], (win * ys).sum() / win.sum() - li["y"])
        worst = err if worst is None else max(worst, err)
    return worst


def over_passes(base_bgr: np.ndarray, passes: list[np.ndarray]) -> np.ndarray:
    out = base_bgr
    for rgba in passes:
        out = three_runner.over(out, rgba)
    return out


def composite_passes(planes: list[dict], cam: dict, size: tuple[int, int], z_ref: float, passes: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """The planes (far to near) with each FX pass laid between them at its depth_z: planes farther than a pass go under it, nearer
    planes go over it. The farthest plane is the backdrop and always at the bottom."""
    base, _ = camera.render_frame(planes[:1], cam, size, z_ref)
    rest = list(planes[1:])
    out = base
    for rgba, depth in sorted(passes, key=lambda p: -p[1]):
        behind = [p for p in rest if p["z"] > depth]
        rest = [p for p in rest if p["z"] <= depth]
        if behind:
            fg, alpha = camera.render_frame(behind, cam, size, z_ref, extend_first=False)
            out = three_runner.over(out, np.dstack([fg, alpha]))
        out = three_runner.over(out, rgba)
    if rest:
        fg, alpha = camera.render_frame(rest, cam, size, z_ref, extend_first=False)
        out = three_runner.over(out, np.dstack([fg, alpha]))
    return out


# -- the whole render ------------------------------------------------------------------------------------------------------------

def _frames_arg(frames: range | None, total: int) -> range:
    frames = frames if frames is not None else range(total)
    if frames.start < 0 or frames.stop > total or len(frames) == 0:
        raise UserError(f"frames {frames.start}..{frames.stop - 1} are outside the timeline's {total} frames")
    return frames


def render_passes(scene: dict, timeline: dict, frames, seed: int | None = None, force_software: bool = False):
    """Yield (frame, {layer id: BGRA array}, spec) for every frame; one headless browser for all of them."""
    spec = build_spec(_check_scene(scene), timeline, seed)
    with three_runner.Session(spec, None, force_software, page=PAGE) as session:
        for i in frames:
            res = session.frame(i)
            yield i, {lid: three_runner._decode(url) for lid, url in res["layers"].items()}, spec, session.software


def render_fx(scene: dict, timeline: dict, out_dir: Path, planes: list[dict] | None = None, frames: range | None = None, seed: int | None = None,
              preview: bool = True, force_software: bool = False) -> dict:
    """Render every layer of `scene` for `frames` into `out_dir` and check it. Returns the report (also written as report.json)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = int(timeline["total_frames"])
    frames = _frames_arg(frames, total)
    size = (int(timeline["width"]), int(timeline["height"]))
    z_ref = float(timeline.get("z_ref", 1.0))
    track = camera.evaluate(timeline["camera"]["keys"], np.arange(total))
    t0 = time.perf_counter()
    digests: dict[str, hashlib._Hash] = {}
    coverage: dict[str, list[float]] = {}
    blank: dict[str, int] = {}
    glow_err, writer, software, spec = None, None, False, None
    for i, passes, spec, software in render_passes(scene, timeline, frames, seed, force_software):
        for lay in spec["layers"]:
            img = passes[lay["id"]]
            cv2.imwrite(str(out_dir / f"fx_{lay['id']}_{i:04d}.png"), img)
            digests.setdefault(lay["id"], hashlib.sha256()).update(img.tobytes())
            frac = float((img[..., 3] > 8).mean())
            coverage.setdefault(lay["id"], []).append(frac)
            blank[lay["id"]] = blank.get(lay["id"], 0) + (1 if frac == 0.0 else 0)
            if lay["kind"] == "glow":
                e = glow_centre_error(img, lay["frames"][i])
                if e is not None:
                    glow_err = e if glow_err is None else max(glow_err, e)
        if preview and planes:
            stack = [(passes[lay["id"]], lay["depth"][0]) for lay in spec["layers"]]
            frame = composite_passes(planes, camera.cam_at(track, i), size, z_ref, stack)
            if writer is None:
                writer = three_runner._video_writer(out_dir / "preview.mp4", size, float(timeline["fps"]))
            writer.write(frame)
    if writer is not None:
        writer.release()
    layers = {}
    for lay in spec["layers"]:
        layers[lay["id"]] = {"kind": lay["kind"], "seed": lay["seed"], "digest": digests[lay["id"]].hexdigest(),
                             "mean_coverage": round(float(np.mean(coverage[lay["id"]])), 4), "blank_frames": blank[lay["id"]],
                             **({"petals": lay["total"], "depth_z": lay["depth"]} if lay["kind"] == "petals" else {"lights": len(lay["frames"][0])})}
    report = {"frames": len(frames), "first_frame": frames.start, "size": list(size), "seed": spec["seed"], "layers": layers,
              "glow_error_px": None if glow_err is None else round(glow_err, 4), "glow_tolerance_px": GLOW_TOL_PX,
              "seconds": round(time.perf_counter() - t0, 2), "software_rendering": software}
    report["passed"] = bool(all(v["blank_frames"] == 0 for v in layers.values()) and (glow_err is None or glow_err <= GLOW_TOL_PX))
    (out_dir / "fx_scene.json").write_text(json.dumps({**scene, "seed": spec["seed"]}, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def verify_deterministic(scene: dict, timeline: dict, frames: list[int] | None = None, seed: int | None = None, force_software: bool = False) -> dict:
    """Render the same frames twice, each time in a fresh browser, the second time in the opposite order, and compare pixel by pixel.
    {'identical': bool, 'frames': [...], 'differing': [(layer, frame), ...]}."""
    total = int(timeline["total_frames"])
    picks = sorted(set(frames if frames is not None else [0, total // 2, total - 1]))
    first = {(lid, i): img for i, passes, _, _ in render_passes(scene, timeline, picks, seed, force_software) for lid, img in passes.items()}
    second = {}
    for i in reversed(picks):                                  # a new browser per frame, last frame first: no state can carry over
        for j, passes, _, _ in render_passes(scene, timeline, range(i, i + 1), seed, force_software):
            second.update({(lid, j): img for lid, img in passes.items()})
    differing = sorted(k for k in first if not np.array_equal(first[k], second[k]))
    return {"identical": not differing, "frames": picks, "differing": differing}


# -- project level ---------------------------------------------------------------------------------------------------------------------

def run_shot(project_dir: Path, shot_id: str, scene_file: Path | None = None, frames: range | None = None, seed: int | None = None,
             preview: bool = True, force_software: bool = False, verify: bool = False) -> dict:
    project_dir = Path(project_dir)
    shot_dir = project_dir / "shots" / shot_id
    timeline_path = shot_dir / "timeline.json"
    if not timeline_path.is_file():
        raise UserError(f"{shot_id} has no timeline.json: run `lve camera-test {project_dir.name} {shot_id}` first")
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    scene_path = Path(scene_file) if scene_file else shot_dir / SCENE_FILE
    if not scene_path.is_file():
        raise UserError(f"no {scene_path.name} for {shot_id}: write one (`lve fx {project_dir.name} {shot_id} --example` makes a starting file)")
    scene = load_scene(scene_path)
    from layered_engine.gates import gate3      # Gate 3 tweaks (z-order, camera retime, shader intensity) lie over the base files

    tweaks = gate3.latest_tweaks(project_dir, shot_id)
    timeline, scene = gate3.apply_timeline(timeline, tweaks), gate3.apply_fx_scene(scene, tweaks)
    try:
        planes = camera.load_planes(project_dir, shot_id)["planes"]
    except UserError:
        planes = None
    root = shot_dir / "fx"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"render_v{len(list(root.glob('render_v[0-9][0-9][0-9]'))) + 1:03d}"
    report = render_fx(scene, timeline, out, planes, frames, seed, preview, force_software)
    if verify:
        check = verify_deterministic(scene, timeline, seed=seed, force_software=force_software)
        report["deterministic"] = check["identical"]
        report["passed"] = bool(report["passed"] and check["identical"])
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rel = out.relative_to(project_dir).as_posix()
    append_event(project_dir, "render_fx", shot=shot_id, folder=rel, frames=report["frames"], seed=report["seed"], passed=report["passed"],
                 seconds=report["seconds"])
    return {**report, "folder": rel}


def add_cli(sub) -> None:
    p = sub.add_parser("fx", help="3c: render seeded procedural FX passes (petals, lamp glow) with depth parallax (headless WebGL) for a shot")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_002")
    p.add_argument("--scene", default=None, help=f"an {SCENE_FILE} (default: shots/<id>/{SCENE_FILE})")
    p.add_argument("--example", action="store_true", help=f"write a starting {SCENE_FILE} for the shot and stop")
    p.add_argument("--seed", type=int, default=None, help="override the scene's seed (the same seed always gives the same pictures)")
    p.add_argument("--frames", nargs=2, type=int, metavar=("FIRST", "LAST"), help="render only these frames (inclusive)")
    p.add_argument("--no-preview", action="store_true", help="skip the composite preview video")
    p.add_argument("--verify", action="store_true", help="also render sample frames again in fresh browsers and compare pixel by pixel")
    p.add_argument("--software", action="store_true", help="force SwiftShader (no GPU)")

    def run(args):
        project = resolve_project(args.project)
        if args.example:
            tl_path = project / "shots" / args.shot / "timeline.json"
            if not tl_path.is_file():
                raise UserError(f"{args.shot} has no timeline.json: run `lve camera-test` first")
            tl = json.loads(tl_path.read_text(encoding="utf-8"))
            target = project / "shots" / args.shot / SCENE_FILE
            if target.exists():
                raise UserError(f"{target} already exists")
            target.write_text(json.dumps(example_scene((tl["width"], tl["height"]), float(tl.get("z_ref", 1.0))), indent=2) + "\n", encoding="utf-8")
            print(f"wrote {target.relative_to(project).as_posix()}: edit the layers, then run `lve fx` again")
            return
        res = run_shot(project, args.shot, Path(args.scene) if args.scene else None,
                       range(args.frames[0], args.frames[1] + 1) if args.frames else None, args.seed, not args.no_preview, args.software, args.verify)
        print(f"{args.shot}: {res['frames']} frame(s) of {', '.join(res['layers'])} (seed {res['seed']}) in {res['seconds']} s -> {res['folder']}/"
              f"{'  (software rendering)' if res.get('software_rendering') else ''}")
        for lid, v in res["layers"].items():
            print(f"  {lid}: {v['kind']}, digest {v['digest'][:12]}, covers {v['mean_coverage'] * 100:.1f}% of the frame on average")
        if res["glow_error_px"] is not None:
            print(f"  glow position: drawn vs camera projection differ by at most {res['glow_error_px']} px (limit {res['glow_tolerance_px']})")
        if "deterministic" in res:
            print(f"  deterministic: {'yes, identical pixels in fresh browsers' if res['deterministic'] else 'NO'}")
        print("PASSED" if res["passed"] else "FAILED")
        if not res["passed"]:
            raise UserError("the FX render failed its checks: see report.json")

    p.set_defaults(func=run)
