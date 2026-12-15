"""2b — clean plate: the background behind the cut-out characters (task TASK-015).

Spec: wiki concepts/layer-2-cutouts-and-clean-plate. The hole is every visible pixel of every cutout (alpha above a
floor, so soft edges and hair are included) grown by a few px, plus the project's overlay masks (burned-in logos and
captions). LaMa fills it on CPU. The ONNX export of LaMa (Apache-2.0) is run with onnxruntime instead of IOPaint:
IOPaint pulls in torch and downgrades starlette, which the Gradio GUI needs (see wiki concepts/tool-stack).

LaMa takes 512x512. For each cluster of holes a square crop around it (with context) is resized to 512, filled, resized
back and pasted in only inside the hole: pixels outside the hole stay byte-identical to the source.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from layered_engine import overlays
from layered_engine.errors import UserError
from layered_engine.intake.shots import read_shots
from layered_engine.layers import cutout
from layered_engine.project import append_event, load_project, resolve_project

MODEL_DIR = "lama"
MODEL_FILE = "lama_fp32.onnx"
MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
MODEL_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
SIZE = 512                 # the ONNX export has a fixed 512x512 input

ALPHA_MIN = 0.02           # any visible semi-transparency of a cutout belongs to the hole
DILATE_PX = 6              # grown by a few px so no fringe of the character is left behind
CLUSTER_GAP_PCT = 4.0      # holes closer than this (share of the frame width) are filled together
CONTEXT = 0.5              # context around a cluster, as a share of its size (at least MIN_CONTEXT_PX)
MIN_CONTEXT_PX = 48
FEATHER_PX = 3             # the paste-back edge is blended over this many px, inside the hole
BIG_HOLE_PCT = 35.0        # a hole this large (share of its crop) will not be convincing: warn

_runners: dict[str, object] = {}


# -- model -------------------------------------------------------------------------------------------------------

def model_path() -> Path:
    return cutout.models_dir() / MODEL_DIR / MODEL_FILE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_model(say=print) -> Path:
    """The LaMa weights in the workspace models folder; downloaded once (208 MB) and checked against a SHA-256."""
    path = model_path()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    say(f"downloading LaMa (208 MB, Apache-2.0) from {MODEL_URL}")
    last = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as resp, open(tmp, "wb") as out:
                while block := resp.read(1 << 20):
                    out.write(block)
            if _sha256(tmp) != MODEL_SHA256:
                raise UserError("the downloaded LaMa file does not match its checksum")
            tmp.replace(path)
            return path
        except (OSError, UserError) as exc:                 # dropped connections are common: retry
            last = exc
            tmp.unlink(missing_ok=True)
            say(f"  attempt {attempt} failed: {exc}")
    raise UserError(f"could not download LaMa after 3 attempts ({last}); fetch {MODEL_URL} to {path} by hand")


def get_runner():
    """f(rgb_uint8_512, hole_uint8_512) -> rgb_uint8_512, on the CPU."""
    key = str(model_path())
    if key not in _runners:
        import onnxruntime as ort

        session = ort.InferenceSession(str(ensure_model()), providers=["CPUExecutionProvider"])

        def run(rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
            image = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            mask = (hole > 127).astype(np.float32)[None, None]
            out = session.run(None, {"image": image, "mask": mask})[0][0].transpose(1, 2, 0)
            if out.max() <= 1.5:                              # some exports return 0..1, others 0..255
                out = out * 255.0
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)

        _runners[key] = run
    return _runners[key]


# -- hole --------------------------------------------------------------------------------------------------------

def hole_from_layers(layers_bgra: list[np.ndarray], dilate: int = DILATE_PX) -> np.ndarray:
    """uint8 hole (255 = to fill): every visible pixel of the cutouts, grown by `dilate` px."""
    if not layers_bgra:
        raise UserError("no cutouts to remove")
    h, w = layers_bgra[0].shape[:2]
    hole = np.zeros((h, w), np.uint8)
    for layer in layers_bgra:
        hole[layer[..., 3] > ALPHA_MIN * 255] = 255
    return grow(hole, dilate)


def grow(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)))


def overlay_hole(masks: list[dict], frame: int, width: int, height: int) -> np.ndarray | None:
    """Rectangles of the burned-in logos/captions active on `frame` (same margin the camera check ignores)."""
    keep = overlays.keep_mask(masks, frame, width, height)
    return None if keep is None else (255 - keep)


# -- inpainting --------------------------------------------------------------------------------------------------

def clusters(hole: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, w, h) of the hole groups; holes closer than CLUSTER_GAP_PCT of the width share one box."""
    h, w = hole.shape
    gap = max(int(w * CLUSTER_GAP_PCT / 100 / 2), 1)
    joined = grow(hole, gap)
    n, labels, _, _ = cv2.connectedComponentsWithStats(joined)
    boxes = []
    for i in range(1, n):
        ys, xs = np.nonzero((labels == i) & (hole > 0))
        if len(xs):
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    return boxes


def _square_window(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int]:
    """Centre x, centre y and side of the square crop around a hole box, context included.

    The window slides inside the frame whenever the frame is big enough for it, so the model sees real pixels as
    context instead of a mirrored copy of the frame edge.
    """
    x, y, bw, bh = box
    ctx = max(int(max(bw, bh) * CONTEXT), MIN_CONTEXT_PX)
    side = max(bw, bh) + 2 * ctx
    cx, cy = x + bw // 2, y + bh // 2
    room = min(width, height)
    if max(bw, bh) + 2 * MIN_CONTEXT_PX <= room:
        side = min(side, room)
        cx = int(np.clip(cx, side // 2, width - (side - side // 2)))
        cy = int(np.clip(cy, side // 2, height - (side - side // 2)))
    return cx, cy, side


def inpaint(bgr: np.ndarray, hole: np.ndarray, runner=None) -> tuple[np.ndarray, list[dict]]:
    """The frame with `hole` filled. Returns (plate, per-cluster info). Pixels outside the hole are not touched."""
    runner = runner or get_runner()
    h, w = hole.shape
    plate = bgr.copy()
    info = []
    for box in clusters(hole):
        cx, cy, side = _square_window(box, w, h)
        pad = side // 2 + 2
        big = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        # the mask is mirrored exactly like the image: a mirrored copy of the removed subject must stay masked
        hole_big = cv2.copyMakeBorder(hole, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        x0, y0 = cx + pad - side // 2, cy + pad - side // 2
        crop = big[y0:y0 + side, x0:x0 + side]
        crop_hole = hole_big[y0:y0 + side, x0:x0 + side]
        interp = cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC
        small = cv2.resize(crop, (SIZE, SIZE), interpolation=interp)
        small_hole = (cv2.resize(crop_hole, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
        filled = runner(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), small_hole)
        filled = cv2.cvtColor(filled, cv2.COLOR_RGB2BGR)
        back = cv2.resize(filled, (side, side), interpolation=cv2.INTER_CUBIC if side > SIZE else cv2.INTER_AREA)
        # blend only inside the hole: the feather band sits on its inner edge, outside it the source is untouched
        inner = cv2.erode(crop_hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FEATHER_PX + 1,) * 2))
        weight = cv2.GaussianBlur(inner.astype(np.float32) / 255, (0, 0), FEATHER_PX / 2)
        weight = np.where(crop_hole > 0, np.maximum(weight, (inner > 0).astype(np.float32)), 0.0)
        mixed = weight[..., None] * back.astype(np.float32) + (1 - weight[..., None]) * crop.astype(np.float32)
        patch = np.rint(mixed).astype(np.uint8)
        # paste back, only where the crop lies inside the real frame and only inside the hole
        px0, py0 = max(cx - side // 2, 0), max(cy - side // 2, 0)
        px1, py1 = min(cx - side // 2 + side, w), min(cy - side // 2 + side, h)
        sub = patch[py0 - (cy - side // 2):py1 - (cy - side // 2), px0 - (cx - side // 2):px1 - (cx - side // 2)]
        region_hole = hole[py0:py1, px0:px1] > 0
        target = plate[py0:py1, px0:px1]
        target[region_hole] = sub[region_hole]
        info.append({"box": list(box), "crop_side": int(side),
                     "hole_in_crop_pct": round(100 * float((crop_hole > 0).mean()), 1)})
    return plate, info


# -- per shot ----------------------------------------------------------------------------------------------------

def latest_version(folder: Path, prefix: str = "v") -> Path | None:
    found = sorted(p for p in folder.glob(f"{prefix}[0-9][0-9][0-9]") if p.is_dir())
    return found[-1] if found else None


def latest_plate(project_dir: Path, shot_id: str) -> Path | None:
    """Newest `bg_plate.png` of the shot, or None."""
    folder = latest_version(Path(project_dir) / "shots" / shot_id / "layers", "plate_v")
    return folder / "bg_plate.png" if folder and (folder / "bg_plate.png").is_file() else None


def make_plate(project_dir: Path, shot_id: str, dilate: int = DILATE_PX, cutout_version: str | None = None,
               use_overlays: bool = True, runner=None, only: list[str] | None = None) -> dict:
    """Fill the hole behind the shot's newest cutouts (and its overlay masks) into layers/plate_vNNN/bg_plate.png."""
    project_dir = Path(project_dir)
    layers_dir = project_dir / "shots" / shot_id / "layers"
    cut_dir = layers_dir / cutout_version if cutout_version else latest_version(layers_dir)
    if cut_dir is None or not (cut_dir / "cutout.json").is_file():
        raise UserError(f"{shot_id} has no cutouts yet: run `lve cutout {project_dir.name} {shot_id}` first")
    record = json.loads((cut_dir / "cutout.json").read_text(encoding="utf-8"))
    source = project_dir / record["source"]
    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise UserError(f"cannot read the cutout's source frame {record['source']}")
    chosen = record["characters"]
    if only:
        unknown = sorted(set(only) - {c["id"] for c in chosen})
        if unknown:
            raise UserError(f"{shot_id} {cut_dir.name} has no {', '.join(unknown)}; it has "
                            f"{', '.join(c['id'] for c in chosen) or 'no characters'}")
        chosen = [c for c in chosen if c["id"] in only]
    layers = [cv2.imread(str(project_dir / c["file"]), cv2.IMREAD_UNCHANGED) for c in chosen]
    if not layers:
        raise UserError(f"the newest cutout of {shot_id} ({cut_dir.name}) found no character: nothing to remove")
    hole = hole_from_layers(layers, dilate)
    h, w = hole.shape
    n_overlay = 0
    if use_overlays:
        extra = overlay_hole(load_project(project_dir).get("overlay_masks") or [], record["frame"], w, h)
        if extra is not None:
            n_overlay = len(overlays.active(load_project(project_dir).get("overlay_masks") or [], record["frame"]))
            hole = np.maximum(hole, extra)
    t0 = time.perf_counter()
    plate, info = inpaint(bgr, hole, runner)
    seconds = round(time.perf_counter() - t0, 2)
    out_dir = layers_dir / f"plate_v{len(list(layers_dir.glob('plate_v[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir(parents=True)
    cv2.imwrite(str(out_dir / "bg_plate.png"), plate)
    cv2.imwrite(str(out_dir / "hole_mask.png"), hole)
    warnings = [f"hole {i['box']} fills {i['hole_in_crop_pct']} % of its crop: expect a weak fill (move or split it)"
                for i in info if i["hole_in_crop_pct"] > BIG_HOLE_PCT]
    result = {"shot": shot_id, "frame": record["frame"], "source": record["source"], "cutouts": cut_dir.name, "removed": [c["id"] for c in chosen],
              "model": "LaMa (lama_fp32.onnx, onnxruntime CPU)", "dilate_px": dilate, "overlay_masks_filled": n_overlay,
              "hole_pct": round(100 * float((hole > 0).mean()), 2), "clusters": info, "seconds": seconds,
              "warnings": warnings}
    (out_dir / "plate.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "layers_plate", shot=shot_id, file=(out_dir / "bg_plate.png").relative_to(project_dir).as_posix(),
                 cutouts=cut_dir.name, hole_pct=result["hole_pct"], seconds=seconds)
    return {**result, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("plate", help="2b: fill the background behind a shot's cutouts (LaMa, CPU)")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--dilate", type=int, default=DILATE_PX, help=f"grow the cutouts by N px (default {DILATE_PX})")
    p.add_argument("--cutout", default=None, help="cutout version folder, e.g. v002 (default: newest)")
    p.add_argument("--only", nargs="+", metavar="CHAR", help="remove only these characters, e.g. char_01 (default: all)")
    p.add_argument("--no-overlays", action="store_true", help="do not fill the project's overlay masks")

    def run(args):
        res = make_plate(resolve_project(args.project), args.shot, args.dilate, args.cutout, not args.no_overlays, only=args.only)
        print(f"{res['shot']} frame {res['frame']}: {res['hole_pct']} % filled in {res['seconds']} s -> {res['folder']}/bg_plate.png"
              f" (cutouts {res['cutouts']}, {res['overlay_masks_filled']} overlay mask(s))")
        for w in res["warnings"]:
            print(f"  warning: {w}")

    p.set_defaults(func=run)
