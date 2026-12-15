"""Layer 3b: rigid 3D props with a soft, scene-tinted shadow catcher, rendered headless (task TASK-028, Phase 3).

Spec: wiki concepts/layer-3b-3d-props, decisions/threejs-instead-of-blender, patterns/contracts/timeline-json.

Three.js (web/three-prop/) is driven in headless Chromium by Playwright. All planning happens here: this module turns the
shot's `timeline.json` camera track and the author's `3d_scene.json` into a per-frame replay table, so the browser only
draws. Per frame it writes
    3d_<id>_####.png       the prop alone, straight alpha
    shadow_<id>_####.png   the shadow alone: the scene's own shadow colour (never black), softened here, straight alpha
and `composite_frame` puts them between the planes of the multiplane camera, so a prop passes behind nearer planes.

Camera match. The 2D planes use screen = (p - ctr) * s + ctr - cam * z_ref / z (see render/camera.py). The 3D camera is
the same pinhole: focal length f_px, trucked by cam_x / cam_y, dollied by cam_z, zoomed and rolled about the frame centre,
so anything standing still in the world slides across the picture exactly like a plane at its depth. The ground is a
plane under the camera; its vanishing line is put on `horizon_y` by pitching the whole 3D world (not by shifting the
lens), which keeps scaling about the frame centre like the planes.
"""

from __future__ import annotations

import base64
import glob
import json
import math
import os
import time
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.motion import spline
from layered_engine.project import append_event, resolve_project
from layered_engine.render import camera

WEB_DIR = Path(__file__).resolve().parents[2] / "web" / "three-prop"
FX_WEB_DIR = WEB_DIR.parent / "fx"                    # the Layer 3c page (render/fx_runner.py) is served by the same browser session
SCENE_FILE = "3d_scene.json"
ORIGIN = "http://lve.local"
SOFTWARE_ARGS = ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"]
ENV_CHROMIUM = "LVE_CHROMIUM"
SHADOW_MAP = 2048
SHADOW_RADIUS = 2
ANCHOR_TOL_PX = 0.75           # the browser's projection of a prop vs the analytic pinhole, per frame
MIN_SHADOW_SOFTNESS_PX = 2.0   # 10-90 % edge width of the finished shadow
DEFAULT_LIGHT = {"ambient": {"color": [150, 160, 190], "intensity": 1.1}, "key": {"color": [255, 240, 220], "intensity": 1.6,
                                                                              "direction": [-0.55, 1.0, 0.35]}}
MIME = {".js": "text/javascript", ".html": "text/html", ".json": "application/json", ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json", ".bin": "application/octet-stream", ".txt": "text/plain", ".png": "image/png"}


# -- geometry ---------------------------------------------------------------------------------------------------------------

def f_px_for(width: int) -> float:
    return float(width)


def pitch_rad(size: tuple[int, int], horizon_y: float, f_px: float) -> float:
    """Pitch of the world so that the ground's vanishing line lands on image row `horizon_y` (a row index)."""
    return math.atan(((size[1] - 1) / 2.0 - horizon_y) / f_px)


def ground_height_for(row: float, depth_z: float, size: tuple[int, int], z_ref: float, horizon_y: float) -> float:
    """Camera height above the ground (px at the reference depth) that puts a ground point at depth `depth_z` on image row `row`."""
    f = f_px_for(size[0])
    phi = pitch_rad(size, horizon_y, f)
    r = (size[1] / 2.0 - (row + 0.5)) / f                                 # tan of the angle above the optical axis
    dp = depth_z * f / z_ref
    height = dp * (math.sin(phi) - r * math.cos(phi)) / (math.cos(phi) + r * math.sin(phi))
    if height <= 0:
        raise UserError(f"row {row:g} is not below the horizon at row {horizon_y:g}: a ground point cannot appear there")
    return height


def camera_states(track: dict, size: tuple[int, int], z_ref: float) -> list[dict]:
    """Per frame, the three.js camera: position, vertical field of view and roll (see the module docstring)."""
    f = f_px_for(size[0])
    k = f / z_ref
    out = []
    for i in range(len(track["cam_x"])):
        zoom = float(track["zoom"][i])
        out.append({"x": float(track["cam_x"][i]), "y": -float(track["cam_y"][i]), "z": -float(track["cam_z"][i]) * k,
                    "fov_deg": math.degrees(2.0 * math.atan(size[1] / 2.0 / (f * zoom))), "roll_deg": float(track["roll_deg"][i]),
                    "zoom": zoom})
    return out


def prop_states(prop: dict, frames: int, ground_y: float, k: float) -> list[dict]:
    """Per frame the prop's place in the pitched world: x px, y (on the ground), depth t = z * k; invisible outside its keys."""
    keys = prop["path"]["keys"]
    f = np.arange(frames, dtype=np.float64)
    chans = {n: spline.evaluate([{"f": kk["f"], "v": float(kk.get(n, 0.0))} for kk in keys], f) for n in ("x", "z", "yaw_deg")}
    first, last = keys[0]["f"], keys[-1]["f"]
    return [{"x": float(chans["x"][i]), "y": ground_y + float(prop.get("lift", 0.0)), "z": -float(chans["z"][i]) * k,
             "yaw_deg": float(chans["yaw_deg"][i]), "visible": bool(first <= i <= last), "depth_z": float(chans["z"][i])}
            for i in range(frames)]


def project_point(cam: dict, size: tuple[int, int], pitch: float, x: float, y: float, t: float) -> tuple[float, float]:
    """Where the camera `cam` sees the point (x, y, depth t) of the pitched world, in image pixel indices. This is the
    reference the browser's own projection is checked against."""
    f = f_px_for(size[0]) * cam["zoom"]
    c, s = math.cos(pitch), math.sin(pitch)
    yc, dc = y * c + t * s, t * c - y * s                       # camera-aligned height and depth
    d = dc - (-cam["z"])                                         # camera.z is minus its dolly
    u, v = (x - cam["x"]) * f / d, -(yc - cam["y"]) * f / d     # y up -> y down
    th = math.radians(cam["roll_deg"])
    # three rotates the camera by +th, which turns the picture clockwise on a y-down screen
    ur, vr = u * math.cos(th) - v * math.sin(th), u * math.sin(th) + v * math.cos(th)
    return size[0] / 2.0 + ur - 0.5, size[1] / 2.0 + vr - 0.5


# -- the scene file -----------------------------------------------------------------------------------------------------------

def example_scene(size: tuple[int, int], z_ref: float, horizon_y: float | None = None, base_row: float | None = None,
                  depth_z: float | None = None, frames: int = 96) -> dict:
    """A starting 3d_scene.json: a train crossing the frame at depth `depth_z`, its wheels on image row `base_row`."""
    w, h = size
    horizon_y = horizon_y if horizon_y is not None else round(h * 0.42, 1)
    base_row = base_row if base_row is not None else round(h * 0.78, 1)
    depth_z = depth_z if depth_z is not None else round(z_ref * 1.5, 3)
    return {"version": 1, "camera_track": "timeline.json#camera",
            "camera_match": {"horizon_y": horizon_y, "camera_height": round(ground_height_for(base_row, depth_z, size, z_ref, horizon_y), 2)},
            "ground": {"shadow_color": "auto", "shadow_opacity": 0.55, "blur_radius": 7.0},
            "light": DEFAULT_LIGHT,
            "props": [{"id": "train", "model": {"kind": "procedural", "name": "train"}, "height_px": round(h * 0.2, 1),
                       "path": {"interpolation": "catmull-rom",
                                "keys": [{"f": 0, "x": -w * 0.9, "z": depth_z, "yaw_deg": 0.0},
                                         {"f": frames - 1, "x": w * 0.9, "z": depth_z, "yaw_deg": 0.0}]}}]}


def sample_shadow_color(plate_bgr: np.ndarray, horizon_y: float) -> list[int]:
    """The colour of the scene's own shadows [r, g, b]: the darkest tenth of the ground band, never close to black.

    A pure black shadow on a dusk street is the tell-tale of a pasted-in 3D object (failure 6 in the wiki), so the sample
    is kept above a floor and, when the plate has no real shadows, derived from the ground colour instead."""
    h = plate_bgr.shape[0]
    band = plate_bgr[min(int(horizon_y) + 2, h - 1):].reshape(-1, 3).astype(np.float64)
    if len(band) == 0:
        band = plate_bgr.reshape(-1, 3).astype(np.float64)
    lum = band @ np.array([0.114, 0.587, 0.299])
    dark = band[lum <= np.quantile(lum, 0.1)].mean(axis=0)
    ground = np.median(band, axis=0)
    colour = dark
    if colour.max() < 28:                                            # too black: tint the ground colour towards blue-violet instead
        colour = ground * 0.45 + np.array([40.0, 12.0, 14.0])        # BGR
    return [int(round(v)) for v in colour[::-1]]


def _check_scene(scene: dict) -> dict:
    contracts.check(contracts.validate_3d_scene(scene))
    return scene


def load_scene(path: Path) -> dict:
    try:
        return _check_scene(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise UserError(f"cannot read {path}: {exc}") from exc


# -- the browser ------------------------------------------------------------------------------------------------------------

def _chromium_candidates() -> list[str]:
    found = []
    if os.environ.get(ENV_CHROMIUM):
        found.append(os.environ[ENV_CHROMIUM])
    roots = [os.environ.get("PLAYWRIGHT_BROWSERS_PATH"), os.path.expandvars(r"%LOCALAPPDATA%\ms-playwright"),
             os.path.expanduser("~/.cache/ms-playwright"), os.path.expanduser("~/Library/Caches/ms-playwright")]
    for root in [r for r in roots if r]:
        for pattern in ("chromium-*/chrome-win64/chrome.exe", "chromium-*/chrome-linux/chrome", "chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium"):
            found += sorted(glob.glob(os.path.join(root, pattern)), reverse=True)
    return found


def _launch(pw, software: bool):
    from playwright.sync_api import Error as PlaywrightError

    args = list(SOFTWARE_ARGS) if software else []
    try:
        return pw.chromium.launch(args=args)
    except PlaywrightError as first:
        for exe in _chromium_candidates():                           # the bundled build is missing: any Chromium already on disk will do
            try:
                return pw.chromium.launch(executable_path=exe, args=args)
            except PlaywrightError:
                continue
        for channel in ("chrome", "msedge"):
            try:
                return pw.chromium.launch(channel=channel, args=args)
            except PlaywrightError:
                continue
        raise UserError("no Chromium for Playwright: run `playwright install chromium` (in the engine's environment) or set "
                        f"{ENV_CHROMIUM} to a Chromium/Chrome executable. {str(first).splitlines()[0]}") from first


def _router(model_dir: Path | None):
    mounts = {"/three-prop/": WEB_DIR, "/fx/": FX_WEB_DIR, "/model/": Path(model_dir) if model_dir else None}

    def handle(route):
        path = unquote(route.request.url[len(ORIGIN):].split("?")[0])
        base, rel = next(((b, path[len(prefix):]) for prefix, b in mounts.items() if path.startswith(prefix)), (None, None))
        if base is None or rel is None:
            return route.fulfill(status=404, body="not found")
        target = (Path(base) / rel).resolve()
        if Path(base).resolve() not in target.parents or not target.is_file():
            return route.fulfill(status=404, body="not found")
        route.fulfill(status=200, body=target.read_bytes(), headers={"content-type": MIME.get(target.suffix.lower(), "application/octet-stream"),
                                                                    "access-control-allow-origin": "*"})
    return handle


class Session:
    """A headless Chromium with a page (the prop page by default, `/fx/index.html` for FX) loaded and `lve.init(spec)` run.
    Use as a context manager."""

    def __init__(self, spec: dict, model_dir: Path | None = None, force_software: bool = False, page: str = "/three-prop/index.html"):
        self.spec, self.model_dir, self.force_software, self.url = spec, model_dir, force_software, page
        self.software = force_software
        self._pw = self._browser = self.page = None
        self.errors: list[str] = []

    def __enter__(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise UserError("Playwright is not installed: `uv add playwright` (Apache-2.0)") from exc
        self._pw = sync_playwright().start()
        try:
            try:
                self._open(self.force_software)
            except UserError as exc:
                if self.software or "WebGL" not in str(exc):
                    raise
                self._close_browser()                               # no usable GPU: Chrome 141+ needs the SwiftShader flag
                self._open(True)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _open(self, software: bool) -> None:
        self.software = software
        self._browser = _launch(self._pw, software)
        ctx = self._browser.new_context(viewport={"width": self.spec["width"], "height": self.spec["height"]})
        ctx.route(f"{ORIGIN}/**", _router(self.model_dir))
        self.page = ctx.new_page()
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.goto(f"{ORIGIN}{self.url}")
        try:
            self.page.wait_for_function("window.lve !== undefined", timeout=30000)
            self.page.evaluate("spec => lve.init(spec)", self.spec)
        except Exception as exc:
            detail = "; ".join(self.errors[-3:]) or str(exc).splitlines()[0]
            raise UserError(f"the 3D page did not start ({'WebGL' if 'WebGL' in detail or 'context' in detail.lower() else 'script'}): {detail}") from exc

    def frame(self, i: int) -> dict:
        return self.page.evaluate("i => lve.frame(i)", i)

    def _close_browser(self) -> None:
        try:
            if self._browser:
                self._browser.close()
        finally:
            self._browser = self.page = None

    def __exit__(self, *exc):
        self._close_browser()
        if self._pw:
            self._pw.stop()
            self._pw = None


def _decode(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise UserError("the browser returned a frame that is not RGBA")
    return img


# -- shadow, composite -----------------------------------------------------------------------------------------------------------

def finish_shadow(raw_rgba: np.ndarray, colour_rgb, opacity: float, blur_radius: float) -> np.ndarray:
    """The scene's shadow colour with alpha = shadow strength x opacity, softened by a Gaussian (sigma = blur_radius / 2)."""
    a = raw_rgba[..., 3].astype(np.float32) / 255.0
    if blur_radius > 0:
        a = cv2.GaussianBlur(a, (0, 0), sigmaX=blur_radius / 2.0)
    out = np.empty(raw_rgba.shape, np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = colour_rgb[2], colour_rgb[1], colour_rgb[0]
    out[..., 3] = np.clip(np.rint(a * opacity * 255.0), 0, 255).astype(np.uint8)
    return out


def shadow_softness(shadow_rgba: np.ndarray) -> float:
    """Typical width in px over which the shadow's alpha goes from 10 % to 90 % of its peak, across its edge."""
    a = shadow_rgba[..., 3].astype(np.float32)
    peak = float(a.max())
    if peak <= 0:
        return 0.0
    grad = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8.0)
    steep = grad[grad > 0.02 * peak]
    return float(0.8 * peak / np.percentile(steep, 90)) if len(steep) else 0.0


def over(base_bgr: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return np.clip(np.rint(rgba[..., :3].astype(np.float32) * a + base_bgr.astype(np.float32) * (1 - a)), 0, 255).astype(np.uint8)


def composite_frame(planes: list[dict], cam: dict, size: tuple[int, int], z_ref: float, prop_rgba: np.ndarray, shadow_rgba: np.ndarray,
                    prop_depth_z: float) -> np.ndarray:
    """Planes farther than the prop, then its shadow and the prop, then the nearer planes (which therefore hide it)."""
    far = [p for p in planes if p["z"] > prop_depth_z]
    near = [p for p in planes if p["z"] <= prop_depth_z]
    base, _ = camera.render_frame(far or planes[:1], cam, size, z_ref)
    out = over(over(base, shadow_rgba), prop_rgba)
    if far and near:
        fg, alpha = camera.render_frame(near, cam, size, z_ref, extend_first=False)
        out = over(out, np.dstack([fg, alpha]))
    elif not far and len(planes) > 1:
        fg, alpha = camera.render_frame(planes[1:], cam, size, z_ref, extend_first=False)
        out = over(out, np.dstack([fg, alpha]))
    return out


# -- the whole render ---------------------------------------------------------------------------------------------------------------

def build_spec(scene: dict, timeline: dict, plate_bgr: np.ndarray | None = None) -> tuple[dict, dict]:
    """(spec for the page, the scene with the derived camera match filled in)."""
    size = (int(timeline["width"]), int(timeline["height"]))
    z_ref = float(timeline.get("z_ref", 1.0))
    frames = int(timeline["total_frames"])
    f = f_px_for(size[0])
    k = f / z_ref
    match = scene["camera_match"]
    phi = pitch_rad(size, match["horizon_y"], f)
    ground_y = -float(match["camera_height"])
    keys = timeline["camera"]["keys"]
    track = camera.evaluate(keys, np.arange(frames))
    cams = camera_states(track, size, z_ref)
    ground = dict(scene.get("ground", {}))
    colour = ground.get("shadow_color", "auto")
    if colour == "auto":
        colour = sample_shadow_color(plate_bgr, match["horizon_y"]) if plate_bgr is not None else [48, 52, 84]
    light = scene.get("light", DEFAULT_LIGHT)
    props = []
    for p in scene["props"]:
        model = dict(p["model"])
        grow = float(p["path"]["keys"][0]["z"]) / z_ref        # sizes are as they look at the prop's first depth, not at z_ref
        props.append({"id": p["id"], "model": model, "scale": float(p.get("scale", 1.0)) * grow,
                      "height_px": float(p.get("height_px", 0.0)) * grow, "frames": prop_states(p, frames, ground_y, k)})
    spec = {"width": size[0], "height": size[1], "pitch_deg": math.degrees(phi), "ground_y": ground_y, "light": light,
            "shadow_map": SHADOW_MAP, "shadow_radius": SHADOW_RADIUS, "model_base": f"{ORIGIN}/model/", "cameras": cams, "props": props}
    derived = json.loads(json.dumps(scene))
    derived["camera_match"] = {**match, "fov_deg": round(math.degrees(2 * math.atan(size[1] / 2 / f)), 4),
                               "camera_pos": [0.0, 0.0, 0.0], "look_at": [0.0, 0.0, -round(f, 3)], "pitch_deg": round(math.degrees(phi), 4),
                               "z_ref": z_ref, "f_px": f}
    derived["ground"] = {**ground, "shadow_color": colour, "shadow_opacity": float(ground.get("shadow_opacity", 0.55)),
                         "blur_radius": float(ground.get("blur_radius", 6.0))}
    return spec, derived


def render_props(scene: dict, timeline: dict, out_dir: Path, model_dir: Path | None = None, plate_bgr: np.ndarray | None = None,
                 planes: list[dict] | None = None, frames: range | None = None, preview: bool = True,
                 force_software: bool = False) -> dict:
    """Render every frame of every prop into `out_dir` and check it. Returns the report (also written as report.json)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec, derived = build_spec(_check_scene(scene), timeline, plate_bgr)
    size = (spec["width"], spec["height"])
    total = int(timeline["total_frames"])
    z_ref = float(timeline.get("z_ref", 1.0))
    frames = frames if frames is not None else range(total)
    if frames.start < 0 or frames.stop > total:
        raise UserError(f"frames {frames.start}..{frames.stop - 1} are outside the timeline's {total} frames")
    for p in scene["props"]:
        if p["path"]["keys"][-1]["f"] >= total:
            raise UserError(f"prop {p['id']!r}: its path runs to frame {p['path']['keys'][-1]['f']} but the timeline has {total} frames")
    colour = derived["ground"]["shadow_color"]
    opacity, blur = derived["ground"]["shadow_opacity"], derived["ground"]["blur_radius"]
    phi = math.radians(spec["pitch_deg"])
    t0 = time.perf_counter()
    track = camera.evaluate(timeline["camera"]["keys"], np.arange(total))
    anchor_err, softness, writer = 0.0, [], None
    shadow_peak = 0
    visible_frames = {p["id"]: 0 for p in spec["props"]}
    with Session(spec, model_dir, force_software) as session:
        for i in frames:
            res = session.frame(i)
            prop_img = _decode(res["prop"])
            raw_shadow = _decode(res["shadow"])
            shadow = finish_shadow(raw_shadow, colour, opacity, blur)
            shown = [p for p in spec["props"] if p["frames"][i]["visible"]]
            for p in spec["props"]:
                if p["frames"][i]["visible"]:
                    visible_frames[p["id"]] += 1
                    st = p["frames"][i]
                    ex, ey = project_point(spec["cameras"][i], size, phi, st["x"], st["y"], st["z"] * -1.0)
                    bx, by = res["anchors"][p["id"]]
                    anchor_err = max(anchor_err, math.hypot(bx - 0.5 - ex, by - 0.5 - ey))
            for p in spec["props"]:
                tag = f"{p['id']}_{i:04d}"
                cv2.imwrite(str(out_dir / f"3d_{tag}.png"), prop_img)
                cv2.imwrite(str(out_dir / f"shadow_{tag}.png"), shadow)
            if shown and shadow[..., 3].max() > 0:
                softness.append(shadow_softness(shadow))
                shadow_peak = max(shadow_peak, int(shadow[..., 3].max()))
            if preview and planes:
                depth = shown[0]["frames"][i]["depth_z"] if shown else planes[-1]["z"] - 1.0
                frame = composite_frame(planes, camera.cam_at(track, i), size, z_ref, prop_img, shadow, depth)
                if writer is None:
                    writer = _video_writer(out_dir / "preview.mp4", size, float(timeline["fps"]))
                writer.write(frame)
        info = {"software_rendering": session.software}
    if writer is not None:
        writer.release()
    report = {"frames": len(frames), "first_frame": frames.start, "props": visible_frames, "size": list(size),
              "anchor_error_px": round(anchor_err, 4), "anchor_tolerance_px": ANCHOR_TOL_PX,
              "shadow": {"colour_rgb": colour, "opacity": opacity, "blur_radius": blur, "peak_alpha": shadow_peak,
                         "softness_px": round(float(np.median(softness)), 2) if softness else 0.0,
                         "black": max(colour) < 24},
              "seconds": round(time.perf_counter() - t0, 2), **info}
    report["passed"] = bool(report["anchor_error_px"] <= ANCHOR_TOL_PX and not report["shadow"]["black"]
                            and (not softness or report["shadow"]["softness_px"] >= MIN_SHADOW_SOFTNESS_PX or blur == 0))
    (out_dir / "3d_scene.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _video_writer(path: Path, size, fps):
    """`.write(frame)` and `.release()` on FFmpeg when it is there, on OpenCV's mp4v otherwise."""
    from layered_engine import media

    class Release:
        def __init__(self, inner):
            self.inner = inner
            self.write = inner.write

        def release(self):
            (self.inner.close if hasattr(self.inner, "close") else self.inner.release)()

    try:
        return Release(media.VideoWriter(path, size[0], size[1], fps))
    except Exception:
        return Release(cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size))


# -- project level ----------------------------------------------------------------------------------------------------------------

def run_shot(project_dir: Path, shot_id: str, scene_file: Path | None = None, frames: range | None = None, preview: bool = True,
             force_software: bool = False) -> dict:
    from layered_engine.layers import clean_plate

    project_dir = Path(project_dir)
    shot_dir = project_dir / "shots" / shot_id
    timeline_path = shot_dir / "timeline.json"
    if not timeline_path.is_file():
        raise UserError(f"{shot_id} has no timeline.json: run `lve camera-test {project_dir.name} {shot_id}` first")
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
    scene_path = Path(scene_file) if scene_file else shot_dir / SCENE_FILE
    if not scene_path.is_file():
        raise UserError(f"no {scene_path.name} for {shot_id}: write one (`lve prop {project_dir.name} {shot_id} --example` makes a starting file)")
    scene = load_scene(scene_path)
    from layered_engine.gates import gate3      # Gate 3 tweaks (z-order, camera retime, shadow blur) lie over the base files

    tweaks = gate3.latest_tweaks(project_dir, shot_id)
    timeline, scene = gate3.apply_timeline(timeline, tweaks), gate3.apply_3d_scene(scene, tweaks)
    plate_file = clean_plate.latest_plate(project_dir, shot_id)
    plate = cv2.imread(str(plate_file), cv2.IMREAD_COLOR) if plate_file else None
    try:
        planes = camera.load_planes(project_dir, shot_id)["planes"]
    except UserError:
        planes = None
    root = shot_dir / "props"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"render_v{len(list(root.glob('render_v[0-9][0-9][0-9]'))) + 1:03d}"
    report = render_props(scene, timeline, out, scene_path.parent, plate, planes, frames, preview, force_software)
    rel = out.relative_to(project_dir).as_posix()
    append_event(project_dir, "render_props", shot=shot_id, folder=rel, frames=report["frames"], passed=report["passed"],
                 anchor_error_px=report["anchor_error_px"], seconds=report["seconds"])
    return {**report, "folder": rel}


def add_cli(sub) -> None:
    p = sub.add_parser("prop", help="3b: render rigid 3D props with a soft shadow catcher (headless Three.js) for a shot")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_002")
    p.add_argument("--scene", default=None, help=f"a {SCENE_FILE} (default: shots/<id>/{SCENE_FILE})")
    p.add_argument("--example", action="store_true", help=f"write a starting {SCENE_FILE} for the shot and stop")
    p.add_argument("--frames", nargs=2, type=int, metavar=("FIRST", "LAST"), help="render only these frames (inclusive)")
    p.add_argument("--no-preview", action="store_true", help="skip the composite preview video")
    p.add_argument("--software", action="store_true", help="force SwiftShader (no GPU)")

    def run(args):
        project = resolve_project(args.project)
        if args.example:
            tl = json.loads((project / "shots" / args.shot / "timeline.json").read_text(encoding="utf-8")) \
                if (project / "shots" / args.shot / "timeline.json").is_file() else None
            if tl is None:
                raise UserError(f"{args.shot} has no timeline.json: run `lve camera-test` first")
            target = project / "shots" / args.shot / SCENE_FILE
            if target.exists():
                raise UserError(f"{target} already exists")
            doc = example_scene((tl["width"], tl["height"]), float(tl.get("z_ref", 1.0)), frames=tl["total_frames"])
            target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {target.relative_to(project).as_posix()}: edit the props, the horizon and the camera height, then run `lve prop` again")
            return
        res = run_shot(project, args.shot, Path(args.scene) if args.scene else None,
                       range(args.frames[0], args.frames[1] + 1) if args.frames else None, not args.no_preview, args.software)
        s = res["shadow"]
        print(f"{args.shot}: {res['frames']} frame(s) of {', '.join(res['props'])} in {res['seconds']} s -> {res['folder']}/"
              f"{'  (software rendering)' if res.get('software_rendering') else ''}")
        print(f"  ground lock: browser vs pinhole projection differ by at most {res['anchor_error_px']} px (limit {res['anchor_tolerance_px']})")
        print(f"  shadow: colour rgb{tuple(s['colour_rgb'])}, edge softness {s['softness_px']} px, opacity {s['opacity']}")
        print("PASSED" if res["passed"] else "FAILED")
        if not res["passed"]:
            raise UserError("the prop render failed its checks: see report.json")

    p.set_defaults(func=run)
