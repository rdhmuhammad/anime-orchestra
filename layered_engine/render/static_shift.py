"""Phase 1 done test: shift each character +-100 px over the clean plate (task TASK-017).

Spec: wiki concepts/mvp-build-order ("zero halo, zero leftover pixels") and patterns/assets/static-shift-test.
Layers come from the shot's validated layers manifest and are composited with plain straight alpha in numpy, in whole
pixels, so a shift is an exact translation and any defect is in the assets, not in the compositor.

Two things are measured, because on real footage there is no ground truth to subtract:
  * leftover: a pixel where the character used to be (the plate there) that looks like the character and does not look
    like the background around it - a remnant the inpainting did not remove.
  * halo: an edge pixel of the shifted character whose colour does not belong to the character - old background
    leaked into the edge, which shows as a fringe once the character stands somewhere else.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.layers.clean_plate import latest_version
from layered_engine.project import append_event, resolve_project

DEFAULT_SHIFTS = [(-100, 0), (100, 0)]
FOOTPRINT_ALPHA = 5          # alpha (0..255) above this counts as "the character was here"
SOLID_ALPHA = 250            # alpha at or above this is the character's own colour
EDGE_LOW, EDGE_HIGH = 12, 243    # alpha range of the soft edge (about 0.05 .. 0.95)
NEAR_PX = 5                  # leftover is looked for this far beyond the footprint too (fringe)
REF_BAND = (8, 40)           # background reference: plate pixels this far beyond the footprint
LOOKS_LIKE_CHARACTER = 14.0  # CIE Lab distance below which a colour counts as one of the character's
UNLIKE_BACKGROUND = 14.0     # ... and above which it is not explained by the surrounding background
LEAN_MEDIAN_MAX = 0.30       # median share edge colours may lean from the character towards the old background
LEAN_MARK = 0.60             # edge pixels leaning more than this are marked red in the 200% crops
DISTINCT_BG = 50.0           # judged only where character and old background differ by this much (Lab)
MIN_JUDGED = 30              # fewer judgeable edge pixels than this: nothing to judge, no halo can show
TILE = 24                    # leftover: background reference is built per tile of this size ...
TILE_REACH = 64              # ... from ring pixels this far around it
MIN_REF_PX = 80
MIN_SPECK_PX = 8             # connected defects smaller than this are noise
SAMPLES = 3000

_rng = np.random.default_rng(7)


# -- compositor ---------------------------------------------------------------------------------------------------

def shift_layer(layer: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """The layer moved by whole pixels on the same canvas; what leaves the frame is dropped, new area is transparent."""
    h, w = layer.shape[:2]
    out = np.zeros_like(layer)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = layer[sy0:sy1, sx0:sx1]
    return out


def over(base_bgr: np.ndarray, layer_bgra: np.ndarray) -> np.ndarray:
    """Straight-alpha 'over': out = a*F + (1-a)*B (uint8 in, uint8 out)."""
    a = layer_bgra[..., 3:4].astype(np.float32) / 255.0
    out = a * layer_bgra[..., :3].astype(np.float32) + (1.0 - a) * base_bgr.astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def composite(plate: np.ndarray, layers: list[np.ndarray]) -> np.ndarray:
    out = plate
    for layer in layers:
        out = over(out, layer)
    return out


# -- measuring ----------------------------------------------------------------------------------------------------

def _lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)


def _sample(colors: np.ndarray) -> np.ndarray:
    if len(colors) > SAMPLES:
        colors = colors[_rng.choice(len(colors), SAMPLES, replace=False)]
    return colors


def _drop_specks(mask: np.ndarray, min_px: int = MIN_SPECK_PX) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(mask.shape, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            keep |= labels == i
    return keep


def _grow(mask: np.ndarray, px: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def _local_background_distance(plate: np.ndarray, zone: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Per zone pixel: Lab distance to the nearest *nearby* background colour (ring pixels within TILE_REACH px).

    A global reference is useless around a big footprint: it contains every colour of the neighbourhood, so almost
    anything looks like background somewhere. Tiles keep the reference to what actually surrounds the pixel.
    """
    h, w = zone.shape
    out = np.full((h, w), np.inf, np.float32)
    ring_y, ring_x = np.nonzero(ring)
    ring_lab = _lab(plate[ring])
    zy, zx = np.nonzero(zone)
    tile_of = (zy // TILE) * ((w + TILE - 1) // TILE) + (zx // TILE)
    for t in np.unique(tile_of):
        sel = tile_of == t
        ty, tx = zy[sel], zx[sel]
        reach = TILE_REACH
        for _ in range(3):                                   # widen until the tile has enough reference pixels
            near = (ring_x >= tx.min() - reach) & (ring_x <= tx.max() + reach) & \
                   (ring_y >= ty.min() - reach) & (ring_y <= ty.max() + reach)
            if near.sum() >= MIN_REF_PX:
                break
            reach *= 2
        ref = ring_lab[near] if near.sum() >= MIN_REF_PX else ring_lab
        d, _ = cKDTree(_sample(ref)).query(_lab(plate[ty, tx]))
        out[ty, tx] = d
    return out


def leftover_pixels(plate: np.ndarray, layer: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """Bool mask of plate pixels where the character used to be that look like it and not like the nearby background.

    `covered` marks pixels something is drawn over in the composite (the shifted character, other layers): not judged.
    """
    footprint = layer[..., 3] > FOOTPRINT_ALPHA
    solid = layer[..., 3] >= SOLID_ALPHA
    if not solid.any():
        return np.zeros(footprint.shape, bool)
    zone = _grow(footprint, NEAR_PX) & ~covered
    ring = _grow(footprint, REF_BAND[1]) & ~_grow(footprint, REF_BAND[0])      # the plate is background everywhere
    if not zone.any() or not ring.any():
        return np.zeros(footprint.shape, bool)
    d_char, _ = cKDTree(_sample(_lab(layer[..., :3][solid]))).query(_lab(plate[zone]))
    d_bg = _local_background_distance(plate, zone, ring)[zone]
    out = np.zeros(footprint.shape, bool)
    out[zone] = (d_char < LOOKS_LIKE_CHARACTER) & (d_bg > UNLIKE_BACKGROUND)
    return _drop_specks(out)


def halo_pixels(layer: np.ndarray, plate: np.ndarray) -> dict:
    """Edge contamination of a layer on its own canvas: {mask, edge_px, judged_px, median_lean}.

    An edge pixel leans when its colour moves from the nearest solid colour of the character towards the plate colour
    at that same spot (the background it was cut from): lean = projection of (edge - character) on (background -
    character). Clean decontaminated edges lean about 0.1; a layer cut straight from the photo about 0.6. Single pixels
    are noisy (hair strands overshoot), so the decision uses the median over the pixels where character and
    background differ enough to tell; `mask` marks the strongly leaning ones for the 200% crops.
    """
    alpha = layer[..., 3]
    solid = alpha >= SOLID_ALPHA
    edge = (alpha >= EDGE_LOW) & (alpha <= EDGE_HIGH)
    none = {"mask": np.zeros(alpha.shape, bool), "edge_px": int(edge.sum()), "judged_px": 0, "median_lean": 0.0}
    if not solid.any() or not edge.any():
        return none
    smooth = cv2.GaussianBlur(layer[..., :3].astype(np.float32) * solid[..., None], (0, 0), 2)
    weight = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 2)
    inner = smooth / np.maximum(weight, 1e-3)[..., None]
    _, labels = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.nonzero(solid)
    lut = np.zeros(labels.max() + 1, np.int64)
    lut[labels[zy, zx]] = zy * alpha.shape[1] + zx                      # label -> the solid pixel that carries it
    f_in = _lab(np.clip(inner.reshape(-1, 3)[lut[labels[edge]]], 0, 255).astype(np.uint8))
    direction = _lab(plate[edge]) - f_in
    dist2 = (direction ** 2).sum(axis=1)
    lean = ((_lab(layer[..., :3][edge]) - f_in) * direction).sum(axis=1) / np.maximum(dist2, 1e-6)
    judged = dist2 > DISTINCT_BG ** 2
    marked = np.zeros(alpha.shape, bool)
    marked[edge] = judged & (lean > LEAN_MARK)
    return {"mask": _drop_specks(marked), "edge_px": int(edge.sum()), "judged_px": int(judged.sum()),
            "median_lean": round(float(np.median(lean[judged])), 3) if judged.sum() else 0.0}


def measure_shift(plate: np.ndarray, layer: np.ndarray, others: list[np.ndarray], dx: int, dy: int) -> dict:
    """Shift one layer by (dx, dy) over the plate (other layers stay put); measure leftover and halo."""
    moved = shift_layer(layer, dx, dy)
    covered = moved[..., 3] > 0
    for o in others:
        covered |= o[..., 3] > 0
    left = leftover_pixels(plate, layer, covered)
    halo = halo_pixels(layer, plate)                       # contamination is a property of the layer's own edge
    marks = shift_layer(halo["mask"].astype(np.uint8)[..., None], dx, dy)[..., 0] > 0     # for the picture: where it lands
    judged = halo["judged_px"] >= MIN_JUDGED
    passed = left.sum() == 0 and (not judged or halo["median_lean"] <= LEAN_MEDIAN_MAX)
    return {"dx": dx, "dy": dy, "leftover_px": int(left.sum()), "edge_px": halo["edge_px"], "judged_px": halo["judged_px"],
            "median_lean": halo["median_lean"], "halo_px": int(marks.sum()), "passed": bool(passed),
            "_leftover": left, "_halo": marks, "_moved": moved}


# -- per shot -----------------------------------------------------------------------------------------------------

def _zoom(img: np.ndarray, box: tuple[int, int, int, int], marks: np.ndarray | None, factor: int = 2) -> np.ndarray:
    x, y, w, h = box
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x - 20, 0), max(y - 20, 0), min(x + w + 20, W), min(y + h + 20, H)
    crop = img[y0:y1, x0:x1].copy()
    if marks is not None:
        m = marks[y0:y1, x0:x1]
        crop[m] = (0, 0, 255)
    return cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def latest_manifest(project_dir: Path, shot_id: str) -> Path:
    folder = latest_version(Path(project_dir) / "shots" / shot_id / "layers", "manifest_v")
    if folder is None or not (folder / "layers_manifest.json").is_file():
        raise UserError(f"{shot_id} has no layers manifest: run `lve manifest {Path(project_dir).name} {shot_id}` first")
    return folder / "layers_manifest.json"


def run_shift_test(project_dir: Path, shot_id: str, shifts: list[tuple[int, int]] | None = None,
                   manifest_file: Path | None = None) -> dict:
    """Run the test on the shot's newest manifest and write shift_test_vNNN/ (report.json + 200% crops)."""
    project_dir = Path(project_dir)
    shifts = shifts or DEFAULT_SHIFTS
    path = Path(manifest_file) if manifest_file else latest_manifest(project_dir, shot_id)
    problems = contracts.validate_layers_manifest(json.loads(path.read_text(encoding="utf-8")), path.parent)
    if problems:
        raise UserError("the manifest is not valid, fix it first:\n  " + "\n  ".join(problems))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    read = lambda rel, flag: cv2.imread(str((path.parent / rel).resolve()), flag)  # noqa: E731
    background = next(m for m in manifest if m["type"] == "background")
    plate = read(background["file"], cv2.IMREAD_COLOR)
    movers = [m for m in manifest if m["type"] in ("character_part", "prop_2d")]
    if not movers:
        raise UserError(f"{shot_id}'s manifest has no character or prop to shift")
    layers = {m["id"]: read(m["file"], cv2.IMREAD_UNCHANGED) for m in movers}
    folder = path.parent.parent
    out_dir = folder / f"shift_test_v{len(list(folder.glob('shift_test_v[0-9][0-9][0-9]'))) + 1:03d}"
    out_dir.mkdir(parents=True)
    t0 = time.perf_counter()
    results = []
    for mid, layer in layers.items():
        others = [layers[o] for o in layers if o != mid]
        for dx, dy in shifts:
            r = measure_shift(plate, layer, others, dx, dy)
            comp = composite(plate, others + [r["_moved"]])
            ys, xs = np.nonzero(layer[..., 3] > FOOTPRINT_ALPHA)
            box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            nbox = (box[0] + dx, box[1] + dy, box[2], box[3])
            sheet_l = _zoom(comp, box, r["_leftover"])                         # where it was: leftovers in red
            sheet_r = _zoom(comp, nbox, r["_halo"])                           # where it is: halo pixels in red
            h = max(sheet_l.shape[0], sheet_r.shape[0])
            pad = lambda a: cv2.copyMakeBorder(a, 0, h - a.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(60, 60, 60))  # noqa: E731
            tag = f"{mid}_dx{dx:+d}_dy{dy:+d}"
            cv2.imwrite(str(out_dir / f"{tag}_full.png"), comp)
            cv2.imwrite(str(out_dir / f"{tag}_zoom200.png"), np.hstack([pad(sheet_l), pad(sheet_r)]))
            r.update(layer=mid, image=f"{tag}_full.png", zoom=f"{tag}_zoom200.png")
            results.append({k: v for k, v in r.items() if not k.startswith("_")})
    report = {"shot": shot_id, "manifest": path.relative_to(project_dir).as_posix(), "shifts": [list(s) for s in shifts],
              "thresholds": {"looks_like_character": LOOKS_LIKE_CHARACTER, "unlike_background": UNLIKE_BACKGROUND,
                             "distinct_bg": DISTINCT_BG, "min_speck_px": MIN_SPECK_PX,
                             "lean_median_max": LEAN_MEDIAN_MAX, "min_judged_px": MIN_JUDGED},
              "seconds": round(time.perf_counter() - t0, 2), "results": results,
              "passed": all(r["passed"] for r in results)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "layers_shift_test", shot=shot_id, folder=out_dir.relative_to(project_dir).as_posix(),
                 passed=report["passed"], leftover_px=sum(r["leftover_px"] for r in results),
                 worst_median_lean=max(r["median_lean"] for r in results))
    return {**report, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("shift-test", help="Phase 1 done test: shift each character over the clean plate, check halo/leftover")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--shift", nargs=2, type=int, action="append", metavar=("DX", "DY"),
                   help="shift in px (repeatable; default -100 0 and 100 0)")
    p.add_argument("--manifest", default=None, help="a layers_manifest.json (default: the shot's newest)")

    def run(args):
        res = run_shift_test(resolve_project(args.project), args.shot, [tuple(s) for s in args.shift] if args.shift else None,
                             Path(args.manifest) if args.manifest else None)
        for r in res["results"]:
            print(f"  {r['layer']:10s} {r['dx']:+4d},{r['dy']:+4d}  leftover {r['leftover_px']:5d} px   edge lean {r['median_lean']:5.2f} "
                  f"(judged {r['judged_px']} of {r['edge_px']} edge px)   {'ok' if r['passed'] else 'FAIL'}")
        print(f"{'PASSED' if res['passed'] else 'FAILED'}  ({res['seconds']} s) -> {res['folder']}/  (200% crops: *_zoom200.png)")
        if not res["passed"]:
            raise UserError("shift test failed: see the zoomed crops (leftover and halo pixels are marked red)")

    p.set_defaults(func=run)
