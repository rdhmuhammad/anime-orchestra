"""2d - depth planes with filled disocclusions (task TASK-020).

Spec: wiki concepts/multiplane-camera (steps 3-4), patterns/rendering/pinhole-multiplane-projection.

Depth Anything V2 **Small** (Apache-2.0; the Base/Large checkpoints are CC-BY-NC and are never used) gives a relative
depth map of the shot's wide plate. The map is cut into 2-3 flat planes at the valleys of its histogram (1-D k-means
when there is no valley), far to near. Each plane becomes a straight-alpha PNG with a 2-4 px feather. What a nearer
plane hides is filled with LaMa: the occluders' footprint grown by the parallax that can reveal it (pan travel x the
difference of the two planes' 1/z), so the camera can slide the planes without showing holes.

Depth is relative and monocular: planes get a nominal z (Z_FAR..Z_NEAR in scene units) from their mean depth. Those
numbers are a starting point for Gate 2, not a measurement.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from layered_engine.errors import UserError
from layered_engine.layers import clean_plate, cutout
from layered_engine.project import append_event, resolve_project

MODEL_DIR = "depth_anything_v2_small"
MODEL_FILE = "model.onnx"
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
MODEL_MB = 99
NET_SIZE = 518                    # the network's long side: a multiple of the ViT patch size (14)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

BINS = 64                         # depth histogram
SMOOTH_BINS = 1.5                 # histogram smoothing (sigma, bins)
MIN_PROMINENCE = 0.25             # a valley must be this far (share of the histogram peak) below the lower of its two flanks
MIN_AREA_PCT = 4.0                # a plane smaller than this is merged into its neighbour
MIN_PLANES, MAX_PLANES = 2, 3     # automatic choice; --planes may ask for up to HARD_MAX
HARD_MAX = 5
DEPTH_BLUR_PX = 2.0               # depth smoothed before cutting: no single-pixel speckle between planes
LABEL_MEDIAN_PX = 5               # and the label map median filtered
FEATHER_PX = 3                    # alpha edge, within the 2-4 px of the spec
EDGE_PX = 3                       # a disocclusion hole always covers at least this margin around an occluder
Z_FAR, Z_NEAR = 60.0, 20.0        # nominal z of depth 0 (far) and depth 1 (near), scene units
FALLBACK_PAN_PCT = 10.0           # parallax budget when the plate is not a pan plate: the v3 limit (share of frame width)
SUBDIR = "planes_v"

_runners: dict[str, object] = {}


# -- model -------------------------------------------------------------------------------------------------------

def model_path() -> Path:
    return cutout.models_dir() / MODEL_DIR / MODEL_FILE


def ensure_model(say=print) -> Path:
    """The Depth Anything V2 Small weights in the workspace models folder; downloaded once and checked (SHA-256)."""
    path = model_path()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    say(f"downloading Depth Anything V2 Small ({MODEL_MB} MB, Apache-2.0) from {MODEL_URL}")
    last = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, open(tmp, "wb") as out:
                while block := resp.read(1 << 20):
                    out.write(block)
            if clean_plate._sha256(tmp) != MODEL_SHA256:
                raise UserError("the downloaded depth model does not match its checksum")
            tmp.replace(path)
            return path
        except (OSError, UserError) as exc:
            last = exc
            tmp.unlink(missing_ok=True)
            say(f"  attempt {attempt} failed: {exc}")
    raise UserError(f"could not download the depth model after 3 attempts ({last}); fetch {MODEL_URL} to {path} by hand")


def get_runner():
    """f(bgr_uint8) -> float32 map (same size), 0 = far .. 1 = near, on the CPU."""
    key = str(model_path())
    if key not in _runners:
        import onnxruntime as ort

        session = ort.InferenceSession(str(ensure_model()), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name

        def run(bgr: np.ndarray) -> np.ndarray:
            h, w = bgr.shape[:2]
            s = NET_SIZE / max(h, w)
            nw, nh = max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)
            rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
            x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
            out = np.squeeze(session.run(None, {name: x})[0]).astype(np.float32)      # relative inverse depth: near is large
            return normalize_depth(cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC))

        _runners[key] = run
    return _runners[key]


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Relative depth stretched between its 2nd and 98th percentile to 0..1 (outliers do not squeeze the planes)."""
    lo, hi = np.percentile(depth, [2, 98])
    if hi - lo < 1e-6:
        return np.zeros_like(depth, np.float32)
    return np.clip((depth - lo) / (hi - lo), 0, 1).astype(np.float32)


# -- cutting the depth map into planes ---------------------------------------------------------------------------

def valleys(depth: np.ndarray) -> list[tuple[float, float]]:
    """(depth value, prominence) of every valley of the smoothed depth histogram, most prominent first."""
    hist, _ = np.histogram(depth, bins=BINS, range=(0, 1))
    h = cv2.GaussianBlur(hist.astype(np.float32).reshape(-1, 1), (1, 0), SMOOTH_BINS).ravel()
    h = h / max(float(h.max()), 1e-9)
    found = []
    for i in range(1, BINS - 1):
        if h[i] <= h[i - 1] and h[i] < h[i + 1]:
            left, right = h[:i].max(), h[i + 1:].max()
            prominence = float(min(left, right) - h[i])
            if prominence >= MIN_PROMINENCE:
                found.append(((i + 0.5) / BINS, prominence))
    return sorted(found, key=lambda v: -v[1])


def kmeans_thresholds(depth: np.ndarray, k: int, iterations: int = 30) -> list[float]:
    """1-D k-means on the depth values (a subsample); thresholds are the midpoints of neighbouring centres."""
    values = depth.ravel()[::max(1, depth.size // 20000)].astype(np.float64)
    centres = np.quantile(values, (np.arange(k) + 0.5) / k)
    for _ in range(iterations):
        assign = np.abs(values[:, None] - centres[None]).argmin(axis=1)
        new = np.array([values[assign == j].mean() if (assign == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres, atol=1e-5):
            break
        centres = new
    centres = np.sort(centres)
    return [float((a + b) / 2) for a, b in zip(centres[:-1], centres[1:])]


def _areas_ok(depth: np.ndarray, thresholds: list[float]) -> bool:
    edges = [0.0, *sorted(thresholds), 1.0001]
    share = [100 * float(((depth >= a) & (depth < b)).mean()) for a, b in zip(edges[:-1], edges[1:])]
    return min(share) >= MIN_AREA_PCT


def choose_thresholds(depth: np.ndarray, planes: int | None = None) -> tuple[list[float], str]:
    """Depth thresholds (ascending) that cut the map into planes, and how they were found ("valleys" / "kmeans").

    `planes` None: as many as there are valleys, between MIN_PLANES and MAX_PLANES. A number: exactly that many.
    """
    if planes is not None and not MIN_PLANES <= planes <= HARD_MAX:
        raise UserError(f"planes must be {MIN_PLANES}..{HARD_MAX}")
    want_max = (planes if planes else MAX_PLANES) - 1
    chosen: list[float] = []
    for value, _ in valleys(depth):                       # most prominent first, only those that leave sane planes
        if len(chosen) == want_max:
            break
        if _areas_ok(depth, chosen + [value]):
            chosen.append(value)
    if planes is None and len(chosen) >= MIN_PLANES - 1:
        return sorted(chosen), "valleys"
    if planes is not None and len(chosen) == planes - 1:
        return sorted(chosen), "valleys"
    k = planes or MIN_PLANES                              # no usable valleys: split evenly in depth-value clusters
    return kmeans_thresholds(depth, k), "kmeans"


def label_planes(depth: np.ndarray, thresholds: list[float]) -> np.ndarray:
    """uint8 plane index per pixel, 0 = farthest. Depth and labels are smoothed so planes have clean edges."""
    smooth = cv2.GaussianBlur(depth, (0, 0), DEPTH_BLUR_PX)
    labels = np.digitize(smooth, thresholds).astype(np.uint8)
    return cv2.medianBlur(labels, LABEL_MEDIAN_PX if LABEL_MEDIAN_PX % 2 else LABEL_MEDIAN_PX + 1)


# -- geometry ----------------------------------------------------------------------------------------------------

def plane_ids(n: int) -> list[str]:
    """Far to near: bg_far, [bg_mid, ...], bg_near."""
    if n == 2:
        return ["bg_far", "bg_near"]
    return ["bg_far"] + (["bg_mid"] if n == 3 else [f"bg_mid{i}" for i in range(1, n - 1)]) + ["bg_near"]


def depth_z(mean_depth: float) -> float:
    return round(Z_FAR - (Z_FAR - Z_NEAR) * float(mean_depth), 2)


def parallax_px(z_a: float, z_b: float, z_ref: float, travel_px: float) -> float:
    """Largest screen shift between two planes when the camera trucks `travel_px` at the reference depth:
    travel x |z_ref/z_a - z_ref/z_b| (pinhole rule: screen shift is proportional to 1/z)."""
    return float(travel_px) * abs(z_ref / z_a - z_ref / z_b)


def grow(mask: np.ndarray, px: float) -> np.ndarray:
    r = max(int(np.ceil(px)), 0)
    if r == 0:
        return mask.copy()
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def feather_alpha(mask: np.ndarray, feather: int = FEATHER_PX) -> np.ndarray:
    """uint8 alpha: the binary mask pulled in by half the feather, then blurred over `feather` px (straight alpha)."""
    if not 2 <= feather <= 4:
        raise UserError("feather must be 2..4 px")
    pulled = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=max(feather // 2, 1))
    a = cv2.GaussianBlur(pulled.astype(np.float32) / 255, (0, 0), feather / 2)
    a = np.maximum(a, 0)
    # keep the mask interior fully opaque: the blur of a thin region never makes it half-transparent
    deep = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * feather + 1,) * 2)) > 0
    a[deep] = 1.0
    return np.rint(a * 255).astype(np.uint8)


def split(plate: np.ndarray, depth: np.ndarray, travel_px: float, planes: int | None = None, feather: int = FEATHER_PX,
          runner=None) -> dict:
    """Cut `plate` into planes by `depth` (0 far .. 1 near) and fill what each plane has hidden behind nearer ones.

    Returns {"planes": [{id, rgba, valid, hole, mask, depth_z, ...}] far to near, "thresholds", "method", "labels"}.
    """
    thresholds, method = choose_thresholds(depth, planes)
    labels = label_planes(depth, thresholds)
    n = len(thresholds) + 1
    masks = [((labels == i) * 255).astype(np.uint8) for i in range(n)]
    means = [float(depth[labels == i].mean()) if (labels == i).any() else 0.0 for i in range(n)]
    zs = [depth_z(m) for m in means]
    z_ref = zs[int(np.argmax([float((labels == i).sum()) for i in range(n)]))]    # the stitch followed the biggest plane
    ids = plane_ids(n)
    out = []
    for i in range(n):
        hole = np.zeros_like(masks[0])
        reach = 0.0
        for j in range(i + 1, n):                                            # every nearer plane can slide over plane i
            s = parallax_px(zs[i], zs[j], z_ref, travel_px)
            reach = max(reach, s)
            hole = cv2.bitwise_or(hole, grow(masks[j], max(s, EDGE_PX)))
        filled = plate
        if hole.any():
            filled, _ = clean_plate.inpaint(plate, hole, runner)
        coverage = cv2.bitwise_or(masks[i], hole)
        alpha = feather_alpha(coverage, feather)
        rgba = np.dstack([filled, alpha])
        out.append({"id": ids[i], "rgba": rgba, "valid": ((alpha > 0) * 255).astype(np.uint8), "hole": hole,
                    "mask": masks[i], "depth_z": zs[i], "mean_depth": round(means[i], 4),
                    "area_pct": round(100 * float((labels == i).mean()), 2), "max_parallax_px": round(reach, 2),
                    "hole_pct": round(100 * float((hole > 0).mean()), 2)})
    return {"planes": out, "thresholds": [round(float(t), 4) for t in thresholds], "method": method, "labels": labels,
            "z_ref": z_ref}


# -- per shot ----------------------------------------------------------------------------------------------------

def _source_plate(project_dir: Path, shot_id: str) -> tuple[Path, dict | None]:
    """(plate image, its pan_plate.json or None): the newest pan plate, else the newest clean plate."""
    layers = project_dir / "shots" / shot_id / "layers"
    pan = clean_plate.latest_version(layers, "pan_plate_v")
    if pan and (pan / "pan_plate.png").is_file():
        return pan / "pan_plate.png", json.loads((pan / "pan_plate.json").read_text(encoding="utf-8"))
    plate = clean_plate.latest_plate(project_dir, shot_id)
    if plate is None:
        raise UserError(f"{shot_id} has no plate yet: run `lve panplate` (panning shot) or `lve plate` first")
    return plate, None


def make_depth_planes(project_dir: Path, shot_id: str, planes: int | None = None, feather: int = FEATHER_PX,
                      depth_runner=None, runner=None) -> dict:
    """Write shots/<id>/layers/planes_vNNN/{bg_*.png, bg_*_valid.png, depth.png, depth_planes.json}.

    `depth_runner`: bgr -> depth 0..1 (default: Depth Anything V2 Small). `runner`: the LaMa runner for the fills.
    """
    project_dir = Path(project_dir)
    src, info = _source_plate(project_dir, shot_id)
    plate = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if plate is None:
        raise UserError(f"cannot read {src}")
    h, w = plate.shape[:2]
    if info:
        fw, fh = info["frame_size"]
        travel = float(max(info["size"][0] - fw, info["size"][1] - fh, 0))
        offset = [-info["origin"][0], -info["origin"][1]]
    else:
        travel, offset = w * FALLBACK_PAN_PCT / 100.0, [0.0, 0.0]
    t0 = time.perf_counter()
    depth = (depth_runner or get_runner())(plate).astype(np.float32)
    if depth.shape != (h, w):
        raise UserError("the depth map does not match the plate size")
    result = split(plate, np.clip(depth, 0, 1), travel, planes, feather, runner)
    seconds = round(time.perf_counter() - t0, 2)

    layers_dir = project_dir / "shots" / shot_id / "layers"
    out_dir = layers_dir / f"{SUBDIR}{len(list(layers_dir.glob(SUBDIR + '[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir(parents=True)
    entries = []
    for p in result["planes"]:
        cv2.imwrite(str(out_dir / f"{p['id']}.png"), p["rgba"])
        cv2.imwrite(str(out_dir / f"{p['id']}_valid.png"), p["valid"])
        cv2.imwrite(str(out_dir / f"{p['id']}_hole.png"), p["hole"])
        entries.append({"id": p["id"], "type": "background_plane", "file": f"{p['id']}.png", "depth_z": p["depth_z"],
                        "canvas_offset": [round(float(offset[0]), 3), round(float(offset[1]), 3)],
                        "valid_alpha": f"{p['id']}_valid.png", "mean_depth": p["mean_depth"], "area_pct": p["area_pct"],
                        "max_parallax_px": p["max_parallax_px"], "hole_pct": p["hole_pct"]})
    cv2.imwrite(str(out_dir / "depth.png"), np.rint(np.clip(depth, 0, 1) * 255).astype(np.uint8))
    warnings = []
    if info is None:
        warnings.append(f"no pan plate: parallax assumed {FALLBACK_PAN_PCT:g} % of the plate width")
    if result["method"] == "kmeans":
        warnings.append("the depth histogram has no clear valley (flat cel shading?): planes cut by k-means, check them at Gate 2")
    record = {"shot": shot_id, "source": src.relative_to(project_dir).as_posix(), "model": "Depth Anything V2 Small",
              "size": [w, h], "thresholds": result["thresholds"], "method": result["method"], "travel_px": travel,
              "z_ref": result["z_ref"], "feather_px": feather, "seconds": seconds, "warnings": warnings, "planes": entries}
    (out_dir / "depth_planes.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "layers_depth_planes", shot=shot_id, folder=out_dir.relative_to(project_dir).as_posix(),
                 planes=[e["id"] for e in entries], method=result["method"], seconds=seconds)
    return {**record, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("depthplanes", help="2d: split a shot's plate into 2-3 depth planes and fill what each one hides")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_002")
    p.add_argument("--planes", type=int, help=f"number of planes ({MIN_PLANES}..{HARD_MAX}; default: by depth-histogram valleys, 2-3)")
    p.add_argument("--feather", type=int, default=FEATHER_PX, help="alpha feather in px, 2..4")

    def run(args):
        res = make_depth_planes(resolve_project(args.project), args.shot, args.planes, args.feather)
        print(f"{res['shot']}: {len(res['planes'])} planes by {res['method']} -> {res['folder']}")
        for e in res["planes"]:
            print(f"  {e['id']}: z {e['depth_z']}, {e['area_pct']} % of the plate, hidden-area fill {e['hole_pct']} %, "
                  f"max parallax {e['max_parallax_px']} px")
        for w in res["warnings"]:
            print(f"  warning: {w}")

    p.set_defaults(func=run)
