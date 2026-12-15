"""3e: bake hair / cloth spring chains to secondary_motion.json (task TASK-026, Phase 2b).

Spec: wiki patterns/motion/offset-from-rest-verlet, concepts/secondary-motion, decisions/own-verlet-solver-instead-of-spine.

Only the *offset from the drawn rest pose* is simulated, in the parent part's own pixels (its rest image). The drawn
shape already contains gravity, and at frame 0 the offset is exactly zero, so the render equals the approved frame.

Per chain and per 1/120 s substep (5 per 24 fps frame):
  1. inertia   : each node feels  -inertia * (acceleration of its rest point as carried by the parent), in parent axes
  2. wind      : seeded, slowly varying, x wind_scale (no wall clock anywhere)
  3. verlet    : o' = o + (o - o_prev) * (1 - damping) + a * dt^2
  4. spring    : o' -= stiffness * o'
  5. constraints, a fixed number of passes: bend limit, segment length, capsule colliders; node 0 is pinned to the parent
The parent's motion is sampled from the same splines the renderer uses, at fractional frames, so the substeps are smooth.
The solver is plain IEEE doubles (numpy float64 for the parent sampling, Python floats in the constraint loop), with fixed
iteration counts and no data-dependent early exits: the same `input_hash` always gives byte-identical output.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.motion import spline
from layered_engine.project import append_event, resolve_project

SOLVER = "verlet-offset-v1"
SOLVER_HZ = 120
ITERATIONS = 8
WIND_ACCEL = 2000.0          # px/s^2 at wind_scale 1 and noise 1
WIND_KNOT_HZ = 3.0           # the wind changes direction a few times a second
DECIMALS = 6                 # offsets are written to a millionth of a pixel (keeps the file identical across CPUs)
DEFAULTS = {"stiffness": 0.01, "damping": 0.05, "inertia": 0.8, "max_bend_deg": 60.0, "wind_scale": 0.0, "colliders": []}
MIN_NODES, MAX_NODES = 2, 8


# -- parent motion ------------------------------------------------------------------------------------------------

def _fps(motion: dict) -> float:
    return float(motion["fps"])


def substeps_per_frame(fps: float) -> int:
    n = round(SOLVER_HZ / fps)
    if n < 1 or abs(n * fps - SOLVER_HZ) > 1e-6 * SOLVER_HZ:
        raise UserError(f"the solver runs at {SOLVER_HZ} Hz: that needs a frame rate that divides it (24, 30, 60...), not {fps:g}")
    return n


def parent_matrices(rig_data: dict, motion: dict, char_id: str, parent: str, times) -> np.ndarray:
    """(T, 3, 3): the parent part's rest-image -> frame matrix at fractional frame numbers `times`."""
    from layered_engine.render import articulated

    out = np.empty((len(times), 3, 3))
    for i, (deltas, offset) in enumerate(articulated.pose_for_frames(rig_data, motion, char_id, times)):
        out[i] = articulated.transforms(rig_data["parts"], deltas, offset)[parent]
    return out


def anchor_accelerations(mats: np.ndarray, rest: np.ndarray, dt: float) -> np.ndarray:
    """(T, n, 2): acceleration of each node's rest point carried by the parent, expressed in the parent's own axes.

    The first and last samples have no neighbour on one side: the motion is taken as unaccelerated there (so a clip that
    starts mid-move does not begin with a jolt)."""
    pts = np.concatenate([rest, np.ones((len(rest), 1))], axis=1).T                   # (3, n)
    world = np.einsum("tij,jn->tni", mats, pts)[..., :2]                                # (T, n, 2)
    acc = np.zeros_like(world)
    acc[1:-1] = (world[2:] - 2.0 * world[1:-1] + world[:-2]) / (dt * dt)
    return np.einsum("tji,tnj->tni", mats[:, :2, :2], acc)                              # R^T a


# -- wind -----------------------------------------------------------------------------------------------------------

def _rng_for(seed: int, chain_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{chain_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def wind_noise(seed: int, chain_id: str, steps: int) -> np.ndarray:
    """(steps, 2) smooth noise in [-1, 1]: random knots a few times a second, cosine-eased between them."""
    knot = max(int(round(SOLVER_HZ / WIND_KNOT_HZ)), 1)
    count = steps // knot + 2
    knots = _rng_for(seed, chain_id).uniform(-1.0, 1.0, size=(count, 2))
    s = np.arange(steps)
    i, t = s // knot, (s % knot) / knot
    w = (1.0 - np.cos(np.pi * t)) / 2.0
    return knots[i] * (1.0 - w[:, None]) + knots[i + 1] * w[:, None]


# -- the solver -------------------------------------------------------------------------------------------------------

def _angle(dx: float, dy: float) -> float:
    return math.atan2(dy, dx)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _constrain(px: list, py: list, rest_len: list, rest_dir: list, rest_bend: list, max_bend: float, colliders: list) -> None:
    """One pass of bend limit, segment length and colliders, in place. Node 0 never moves."""
    n = len(px)
    for i in range(n - 1):                              # bend: segment i may turn at most `max_bend` from its rest turn
        if i == 0:
            ref = rest_dir[0]
            turn = _wrap(_angle(px[1] - px[0], py[1] - py[0]) - ref)
        else:
            prev = _angle(px[i] - px[i - 1], py[i] - py[i - 1])
            turn = _wrap(_angle(px[i + 1] - px[i], py[i + 1] - py[i]) - prev - rest_bend[i])
            ref = prev + rest_bend[i]
        if abs(turn) > max_bend:
            length = math.hypot(px[i + 1] - px[i], py[i + 1] - py[i])
            target = ref + math.copysign(max_bend, turn)
            px[i + 1] = px[i] + length * math.cos(target)
            py[i + 1] = py[i] + length * math.sin(target)
    for i in range(n - 1):                              # segment length (position based; node 0 is pinned)
        dx, dy = px[i + 1] - px[i], py[i + 1] - py[i]
        d = math.hypot(dx, dy)
        if d < 1e-12:
            continue
        k = (d - rest_len[i]) / d
        if i == 0:
            px[1] -= dx * k
            py[1] -= dy * k
        else:
            px[i] += dx * k / 2.0
            py[i] += dy * k / 2.0
            px[i + 1] -= dx * k / 2.0
            py[i + 1] -= dy * k / 2.0
    for (ax, ay, bx, by, r) in colliders:               # capsules: push free nodes out along the normal
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby
        for i in range(1, n):
            t = 0.0 if ab2 < 1e-12 else min(max(((px[i] - ax) * abx + (py[i] - ay) * aby) / ab2, 0.0), 1.0)
            cx, cy = ax + t * abx, ay + t * aby
            dx, dy = px[i] - cx, py[i] - cy
            d = math.hypot(dx, dy)
            if d < r:
                if d < 1e-12:
                    dx, dy, d = 0.0, -1.0, 1.0
                px[i] = cx + dx / d * r
                py[i] = cy + dy / d * r


def _reproject(px: list, py: list, rest_len: list) -> None:
    """Last step of a substep: walk down from the pinned node and put every node exactly one rest length from the one
    before it along the direction it already had. A few Gauss-Seidel passes leave a few percent of stretch after a violent
    move; this makes the segments exactly inextensible and leaves every segment's direction (so the bends) as it was."""
    dirs = []
    for i in range(len(px) - 1):                         # directions first, from the positions as they are now
        dx, dy = px[i + 1] - px[i], py[i + 1] - py[i]
        d = math.hypot(dx, dy)
        dirs.append((dx / d, dy / d) if d >= 1e-12 else None)
    for i, direction in enumerate(dirs):
        if direction is not None:
            px[i + 1], py[i + 1] = px[i] + direction[0] * rest_len[i], py[i] + direction[1] * rest_len[i]


def simulate_chain(rest: np.ndarray, params: dict, acc: np.ndarray, wind: np.ndarray, frames: int, per_frame: int) -> np.ndarray:
    """Offsets (frames, n, 2) for one chain. `acc` is (frames*per_frame, n, 2) in parent axes, `wind` (frames*per_frame, 2)."""
    n = len(rest)
    dt = 1.0 / SOLVER_HZ
    rx, ry = [float(v) for v in rest[:, 0]], [float(v) for v in rest[:, 1]]
    rest_len = [math.hypot(rx[i + 1] - rx[i], ry[i + 1] - ry[i]) for i in range(n - 1)]
    rest_dir = [_angle(rx[i + 1] - rx[i], ry[i + 1] - ry[i]) for i in range(n - 1)]
    rest_bend = [0.0] + [_wrap(rest_dir[i] - rest_dir[i - 1]) for i in range(1, n - 1)]
    stiffness, damping = float(params["stiffness"]), float(params["damping"])
    inertia, wind_scale = float(params["inertia"]), float(params["wind_scale"])
    max_bend = math.radians(float(params["max_bend_deg"]))
    colliders = [(*[float(v) for v in c["a"]], *[float(v) for v in c["b"]], float(c["radius"])) for c in params["colliders"]]
    ox, oy = [0.0] * n, [0.0] * n
    qx, qy = [0.0] * n, [0.0] * n                                     # previous offsets
    out = np.zeros((frames, n, 2))
    k = dt * dt
    a_all = -inertia * acc + (wind_scale * WIND_ACCEL) * wind[:, None, :]
    for f in range(1, frames):
        for s in range(per_frame):
            step = (f - 1) * per_frame + s + 1                        # substep index of the *end* of this step (frame 0 is step 0)
            a = a_all[step]
            nx, ny = [0.0] * n, [0.0] * n
            for i in range(1, n):
                nx[i] = ox[i] + (ox[i] - qx[i]) * (1.0 - damping) + float(a[i, 0]) * k
                ny[i] = oy[i] + (oy[i] - qy[i]) * (1.0 - damping) + float(a[i, 1]) * k
                nx[i] -= stiffness * nx[i]
                ny[i] -= stiffness * ny[i]
            px = [rx[i] + nx[i] for i in range(n)]
            py = [ry[i] + ny[i] for i in range(n)]
            for _ in range(ITERATIONS):
                _constrain(px, py, rest_len, rest_dir, rest_bend, max_bend, colliders)
            _reproject(px, py, rest_len)
            qx, qy = ox, oy
            ox = [px[i] - rx[i] for i in range(n)]
            oy = [py[i] - ry[i] for i in range(n)]
            ox[0] = oy[0] = 0.0
        out[f, :, 0], out[f, :, 1] = ox, oy
    return out


# -- chains and the bake --------------------------------------------------------------------------------------------

def normalize_chain(chain_id: str, spec: dict) -> dict:
    """A chain spec with every parameter present: {parent, nodes, stiffness, damping, inertia, max_bend_deg, wind_scale,
    colliders [{a, b, radius}], override_keys [{node, keys: [{f, v: [dx, dy]}]}]}. Raises UserError when it is unusable."""
    where = f"chain {chain_id!r}"
    if not isinstance(spec, dict) or not spec.get("parent"):
        raise UserError(f"{where}: needs a `parent` part (e.g. \"head\")")
    nodes = spec.get("nodes")
    if not isinstance(nodes, list) or not MIN_NODES <= len(nodes) <= MAX_NODES or not all(contracts._pair(p) for p in nodes):
        raise UserError(f"{where}: `nodes` needs {MIN_NODES} to {MAX_NODES} [x, y] points (node 0 sits on the parent's pivot)")
    out = {**DEFAULTS, **{k: v for k, v in spec.items() if k in DEFAULTS or k in ("override_keys",)},
           "parent": spec["parent"], "nodes": [[float(x), float(y)] for x, y in nodes]}
    out["colliders"] = [{"a": [float(c["a"][0]), float(c["a"][1])], "b": [float(c["b"][0]), float(c["b"][1])],
                         "radius": float(c["radius"])} for c in out["colliders"]]
    out.setdefault("override_keys", [])
    probe = {"stiffness": out["stiffness"], "damping": out["damping"], "inertia": out["inertia"],
             "max_bend_deg": out["max_bend_deg"], "wind_scale": out["wind_scale"], "colliders": out["colliders"],
             "nodes": out["nodes"]}
    problems = contracts._validate_chain({"chain": probe, "mesh": {"kind": "rope", "segments": 1}}, where)
    if problems:
        raise UserError("; ".join(problems))
    for seg in range(len(out["nodes"]) - 1):
        if math.dist(out["nodes"][seg], out["nodes"][seg + 1]) < 1e-6:
            raise UserError(f"{where}: nodes {seg} and {seg + 1} are at the same point")
    for ov in out["override_keys"]:
        keys = ov.get("keys") or []
        if not isinstance(ov.get("node"), int) or not 1 <= ov["node"] < len(out["nodes"]) or not keys:
            raise UserError(f"{where}: override_keys need a node (1..{len(out['nodes']) - 1}) and keys")
        for key in keys:
            if not (isinstance(key.get("f"), int) and contracts._pair(key.get("v"))):
                raise UserError(f"{where}: an override key needs a whole frame `f` and an offset `v` [dx, dy]")
        if keys[0]["f"] == 0 and any(abs(c) > 0 for c in keys[0]["v"]):
            raise UserError(f"{where}: an override at frame 0 would move the first frame off the approved one: it must be [0, 0]")
    return out


def _override(offsets: np.ndarray, overrides: list[dict]) -> None:
    """Add the hand-keyed offset curves: Catmull-Rom through the keys, nothing before the first key or after the last."""
    frames = np.arange(len(offsets), dtype=np.float64)
    for ov in overrides:
        keys = sorted(ov["keys"], key=lambda k: k["f"])
        inside = (frames >= keys[0]["f"]) & (frames <= keys[-1]["f"])
        for axis in (0, 1):
            values = spline.evaluate([{"f": k["f"], "v": k["v"][axis]} for k in keys], frames)
            offsets[:, ov["node"], axis] += np.where(inside, values, 0.0)


def input_hash(motion: dict, char_id: str, rig_data: dict, chains: dict, seed: int) -> str:
    """sha256 over everything the bake depends on: the parent motion, the rig's pivots and rest, chain params, seed, solver."""
    channels = motion["characters"][char_id]["channels"]
    used = sorted({p for c in chains.values() for p in _ancestry(c["parent"], rig_data)})
    wanted = {n: channels[n] for n in channels if n in used or n in ("root_x", "root_y")}
    body = {"solver": SOLVER, "hz": SOLVER_HZ, "iterations": ITERATIONS, "wind_accel": WIND_ACCEL, "wind_knot_hz": WIND_KNOT_HZ,
            "decimals": DECIMALS, "fps": motion["fps"], "duration_frames": motion["duration_frames"], "seed": seed,
            "channels": wanted,
            "rig": {"size": list(rig_data["size"]), "rest_root": rig_data["doc"]["rest_root"],
                    "parts": {p: {"pivot_xy": rig_data["parts"][p]["pivot_xy"], "parent": rig_data["parts"][p]["parent"],
                                  "rest_angle_deg": rig_data["parts"][p]["rest_angle_deg"]} for p in sorted(used)}},
            "chains": {cid: chains[cid] for cid in sorted(chains)}}
    return "sha256:" + hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _ancestry(part: str, rig_data: dict) -> list[str]:
    out = []
    while part is not None:
        out.append(part)
        part = rig_data["parts"][part]["parent"]
    return out


def bake(rig_data: dict, motion: dict, char_id: str, chains: dict, seed: int = 1729) -> dict:
    """The secondary_motion.json document for every chain (all hanging off parts of `char_id`)."""
    contracts.check(contracts.validate_motion_keyframes(motion))
    if char_id not in motion["characters"]:
        raise UserError(f"the motion has no character {char_id} (it has {', '.join(motion['characters'])})")
    if not chains:
        raise UserError("no chains to bake")
    fps = _fps(motion)
    per_frame = substeps_per_frame(fps)
    frames = int(motion["duration_frames"])
    chains = {cid: normalize_chain(cid, spec) for cid, spec in chains.items()}
    for cid, c in chains.items():
        if c["parent"] not in rig_data["parts"]:
            raise UserError(f"chain {cid!r}: the parent part {c['parent']!r} is not in the rig "
                            f"({', '.join(sorted(rig_data['parts']))})")
    times = np.arange(frames * per_frame) / per_frame                     # substep k is at frame k / per_frame
    mats_by_parent = {p: parent_matrices(rig_data, motion, char_id, p, times) for p in sorted({c["parent"] for c in chains.values()})}
    doc_chains = {}
    for cid in sorted(chains):
        c = chains[cid]
        rest = np.array(c["nodes"], dtype=np.float64)
        acc = anchor_accelerations(mats_by_parent[c["parent"]], rest, 1.0 / SOLVER_HZ)
        offsets = simulate_chain(rest, c, acc, wind_noise(seed, cid, len(times)), frames, per_frame)
        _override(offsets, c["override_keys"])
        offsets[0] = 0.0                                                   # the first frame is the approved frame, exactly
        offsets = np.round(offsets, DECIMALS) + 0.0                        # + 0.0 turns -0.0 into 0.0
        doc_chains[cid] = {"parent": c["parent"], "rest": c["nodes"], "offsets": offsets.tolist()}
    return {"version": 1, "fps": fps, "frames": frames, "substeps": per_frame, "iterations": ITERATIONS, "precision": "float64",
            "solver": SOLVER, "seed": seed, "character": char_id, "input_hash": input_hash(motion, char_id, rig_data, chains, seed),
            "params": {cid: {k: v for k, v in chains[cid].items() if k not in ("nodes", "parent")} for cid in sorted(chains)},
            "chains": doc_chains}


def dumps(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


# -- checks -----------------------------------------------------------------------------------------------------------

def report_for(doc: dict, quiet_frames: int = 24) -> dict:
    """Facts about a bake the gate shows: frame-0 offsets, the largest offset, and how far it has settled at the end."""
    chains = {}
    for cid, c in doc["chains"].items():
        off = np.array(c["offsets"], dtype=np.float64)
        mag = np.hypot(off[..., 0], off[..., 1])
        chains[cid] = {"frame0_max_px": float(mag[0].max()), "max_offset_px": round(float(mag.max()), 3),
                       "peak_frame": int(np.argmax(mag.max(axis=1))), "final_offset_px": round(float(mag[-quiet_frames:].max()), 4)}
    return chains


def segment_error(doc: dict) -> float:
    """Largest relative change of any segment length over the whole bake (the solver keeps these inextensible)."""
    worst = 0.0
    for c in doc["chains"].values():
        rest = np.array(c["rest"])
        pos = rest[None] + np.array(c["offsets"])
        lengths = np.hypot(*np.diff(pos, axis=1).transpose(2, 0, 1))
        base = np.hypot(*np.diff(rest, axis=0).T)
        worst = max(worst, float((np.abs(lengths - base) / base).max()))
    return worst


# -- project level --------------------------------------------------------------------------------------------------

def chains_from_manifest(project_dir: Path, shot_id: str, char_id: str) -> dict:
    """`secondary` layers of the shot's newest manifest as chain specs (nodes, parameters, parent part name)."""
    from layered_engine.layers.clean_plate import latest_version

    folder = latest_version(Path(project_dir) / "shots" / shot_id / "layers", "manifest_v")
    if folder is None or not (folder / "layers_manifest.json").is_file():
        raise UserError(f"{shot_id} has no layers manifest: write chains by hand and pass them with --chains FILE")
    layers = json.loads((folder / "layers_manifest.json").read_text(encoding="utf-8"))
    prefix = f"{char_id}_"
    out = {}
    for layer in layers:
        if layer.get("type") != "secondary":
            continue
        parent = layer["parent_id"]
        out[layer["id"]] = {**layer["chain"], "parent": parent[len(prefix):] if parent.startswith(prefix) else parent}
    if not out:
        raise UserError(f"{folder.name} has no secondary layers: describe the chains in a file and pass --chains FILE")
    return out


def bake_project(project_dir: Path, shot_id: str, chains: dict | None = None, motion_file: Path | None = None,
                 seed: int = 1729) -> dict:
    """Bake the shot's chains next to its motion: shots/<id>/motion/secondary_vNNN/secondary_motion.json (+ report.json)."""
    from layered_engine.layers.clean_plate import latest_version
    from layered_engine.layers.parts import latest_parts
    from layered_engine.render import articulated

    project_dir = Path(project_dir)
    rig_data = articulated.load_rig(latest_parts(project_dir, shot_id))
    path = Path(motion_file) if motion_file else articulated.latest_motion(project_dir, shot_id)
    motion = json.loads(path.read_text(encoding="utf-8"))
    char_id = rig_data["doc"]["character"]
    chains = chains if chains is not None else chains_from_manifest(project_dir, shot_id, char_id)
    t0 = time.perf_counter()
    doc = bake(rig_data, motion, char_id, chains, seed)
    seconds = round(time.perf_counter() - t0, 2)
    contracts.check(contracts.validate_secondary_motion(doc))
    root = project_dir / "shots" / shot_id / "motion"
    root.mkdir(parents=True, exist_ok=True)
    last = latest_version(root, "secondary_v")
    if last is not None and (last / "secondary_motion.json").is_file() \
            and json.loads((last / "secondary_motion.json").read_text(encoding="utf-8")).get("input_hash") == doc["input_hash"]:
        out_dir = last                                                    # same inputs: the same bake, nothing new to keep
        fresh = False
    else:
        out_dir = root / f"secondary_v{len(list(root.glob('secondary_v[0-9][0-9][0-9]'))) + 1:03d}"
        out_dir.mkdir()
        (out_dir / "secondary_motion.json").write_text(dumps(doc), encoding="utf-8")
        fresh = True
    report = {"shot": shot_id, "character": char_id, "input_hash": doc["input_hash"], "seconds": seconds,
              "chains": report_for(doc), "max_segment_stretch": round(segment_error(doc), 9), "new_version": fresh}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if fresh:
        append_event(project_dir, "motion_secondary", shot=shot_id, folder=out_dir.relative_to(project_dir).as_posix(),
                     chains=sorted(doc["chains"]), input_hash=doc["input_hash"], seconds=seconds)
    return {**report, "folder": out_dir.relative_to(project_dir).as_posix()}


def add_cli(sub) -> None:
    p = sub.add_parser("secondary", help="3e: bake hair/cloth spring chains to secondary_motion.json (deterministic)")
    p.add_argument("project")
    p.add_argument("shot", help="shot id, e.g. shot_001")
    p.add_argument("--chains", default=None, help="JSON file {chain_id: {parent, nodes, stiffness, ...}} "
                   "(default: the secondary layers of the shot's newest manifest)")
    p.add_argument("--motion", default=None, help="a motion_keyframes.json (default: the shot's newest)")
    p.add_argument("--seed", type=int, default=1729, help="wind seed")

    def run(args):
        chains = json.loads(Path(args.chains).read_text(encoding="utf-8")) if args.chains else None
        res = bake_project(resolve_project(args.project), args.shot, chains, Path(args.motion) if args.motion else None, args.seed)
        print(f"{res['shot']} {res['character']}: {len(res['chains'])} chain(s) baked in {res['seconds']} s -> "
              f"{res['folder']}/secondary_motion.json{'' if res['new_version'] else '  (unchanged: same input_hash)'}")
        for cid, c in res["chains"].items():
            print(f"  {cid:24s} frame 0 offset {c['frame0_max_px']:g} px, peak {c['max_offset_px']} px at frame {c['peak_frame']}, "
                  f"last second {c['final_offset_px']} px")
        print(f"input_hash {res['input_hash']}")

    p.set_defaults(func=run)
