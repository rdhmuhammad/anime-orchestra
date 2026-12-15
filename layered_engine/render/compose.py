"""Layer 4 — the z-order compositor (task TASK-032).

Spec: wiki concepts/layer-4-composite-and-encode, patterns/rendering/shot-compositor.

One `ShotComposer` per shot stacks everything the shot has under the shot's single camera, far to near:

  * the background planes (depth planes, or the pan plate / clean plate alone), moved by `plane_matrix`;
  * the characters of the newest layers manifest: every `character_part` image at its rest pose, drawn at the
    reference depth `z_ref` (the character stands on the reference plane). Posing them from motion keyframes
    (`render.articulated`) is not wired in: a character is a still card in the compositor;
  * the 3D prop passes and their shadows (`props/render_vNNN/3d_*.png`, `shadow_*.png`) at each prop's depth;
  * the FX passes (`fx/render_vNNN/fx_*.png`) at their depth.

Passes that were rendered to disk by `lve prop` / `lve fx` are only read here, never written again. Nothing the
compositor produces is stored: `LayeredFrames` is a `FrameSource` for `encode.encode_chunk`, so frames go straight
into FFmpeg's pipe, one shot at a time. Gate 3 tweaks (retimed camera, z-order, shadow blur, shader intensity) lie over
the base files, the same way the runners apply them.

Pixels the layers do not cover are never left black: the farthest plane repeats its rim (`camera.render_frame`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from layered_engine import media
from layered_engine.errors import UserError
from layered_engine.gates import common
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate
from layered_engine.project import append_event, load_project, now_iso
from layered_engine.render import camera, fx_runner, three_runner

CARD_Z_NUDGE = 1e-3          # a character card sits just in front of a plane at the same depth


# -- loading ---------------------------------------------------------------------------------------------------------

def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest_manifest_dir(project_dir: Path, shot_id: str) -> Path | None:
    return clean_plate.latest_version(Path(project_dir) / "shots" / shot_id / "layers", "manifest_v")


def character_layers(project_dir: Path, shot_id: str, size: tuple[int, int]) -> list[dict]:
    """The newest manifest's character parts as plane dicts at frame-0 coordinates, scaled to `size` (the camera's pixels)."""
    folder = latest_manifest_dir(project_dir, shot_id)
    if folder is None or not (folder / "layers_manifest.json").is_file():
        return []
    manifest = _json(folder / "layers_manifest.json")
    out = []
    for m in sorted((m for m in manifest if m["type"] == "character_part"), key=lambda m: m["z_index"]):
        rgba = cv2.imread(str((folder / m["file"]).resolve()), cv2.IMREAD_UNCHANGED)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise UserError(f"{shot_id}: character layer {m['id']} ({m['file']}) is not a readable RGBA image")
        if (rgba.shape[1], rgba.shape[0]) != tuple(size):
            rgba = cv2.resize(rgba, size, interpolation=cv2.INTER_AREA)
        out.append({"id": m["id"], "rgba": rgba, "offset": [0.0, 0.0], "z_index": m["z_index"],
                    "library": m.get("library")})
    return out


def _numbered(folder: Path, prefix: str, i: int) -> Path:
    return folder / f"{prefix}_{i:04d}.png"


def _read_pass(path: Path, size: tuple[int, int]) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim != 3 or img.shape[2] != 4:
        raise UserError(f"{path.name} is not an RGBA pass")
    if (img.shape[1], img.shape[0]) != tuple(size):
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def over(base_bgr: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    return three_runner.over(base_bgr, rgba)


# -- one shot ----------------------------------------------------------------------------------------------------------

class ShotComposer:
    """Renders any frame of one shot (frame numbers counted from the shot's first frame)."""

    def __init__(self, project_dir: Path, shot_id: str, out_size: tuple[int, int] | None = None, with_passes: bool = True):
        from layered_engine.gates import gate3

        self.project_dir = Path(project_dir)
        self.shot_id = shot_id
        shot_dir = self.project_dir / "shots" / shot_id
        tl_path = shot_dir / "timeline.json"
        if not tl_path.is_file():
            raise UserError(f"{shot_id} has no timeline.json: run `lve camera-test {self.project_dir.name} {shot_id}` first")
        tweaks = gate3.latest_tweaks(self.project_dir, shot_id)
        self.timeline = gate3.apply_timeline(_json(tl_path), tweaks)
        self.size = (int(self.timeline["width"]), int(self.timeline["height"]))
        self.out_size = tuple(out_size) if out_size else self.size
        self.total = int(self.timeline["total_frames"])
        self.z_ref = float(self.timeline.get("z_ref", 1.0))
        self.track = camera.evaluate(self.timeline["camera"]["keys"], np.arange(self.total))
        loaded = camera.load_planes(self.project_dir, shot_id)
        self.planes = loaded["planes"]
        if loaded["frame_size"] is None:                     # the clean plate alone: made at storyboard resolution, the camera counts proxy pixels
            for p in self.planes:
                if (p["rgba"].shape[1], p["rgba"].shape[0]) != self.size:
                    p["rgba"] = cv2.resize(p["rgba"], self.size, interpolation=cv2.INTER_AREA)
        self.cards = character_layers(self.project_dir, shot_id, self.size)
        self.fx_dir = self.prop_dir = None
        self.fx_layers: list[dict] = []
        self.props: list[dict] = []
        self.shadow_ids: list[str] = []
        self.tweaks = tweaks
        if with_passes:
            self._find_passes(shot_dir)

    # passes written earlier by `lve fx` / `lve prop`
    def _find_passes(self, shot_dir: Path) -> None:
        fx = common.latest_folder(shot_dir / "fx", "render_v") if (shot_dir / "fx").is_dir() else None
        if fx and (fx / "fx_scene.json").is_file():
            scene = _json(fx / "fx_scene.json")
            from layered_engine.gates import gate3

            scene = gate3.apply_fx_scene(scene, self.tweaks)
            self.fx_dir = fx
            for lay in scene["layers"]:
                self.fx_layers.append({"id": lay["id"], "depth": fx_runner.depth_range(lay)[0]})
        pr = common.latest_folder(shot_dir / "props", "render_v") if (shot_dir / "props").is_dir() else None
        if pr and (pr / "3d_scene.json").is_file():
            from layered_engine.gates import gate3

            scene = gate3.apply_3d_scene(_json(pr / "3d_scene.json"), self.tweaks)
            match = scene["camera_match"]
            k = three_runner.f_px_for(self.size[0]) / self.z_ref
            self.prop_dir = pr
            for p in scene["props"]:
                states = three_runner.prop_states(p, self.total, -float(match["camera_height"]), k)
                self.props.append({"id": p["id"], "states": states})

    # depth ordering ----------------------------------------------------------------------------------------------------
    def passes_at(self, i: int) -> list[tuple[np.ndarray, float]]:
        """(RGBA screen-space pass, depth_z) for frame `i`: FX layers, then each visible prop with its shadow just behind it."""
        out: list[tuple[np.ndarray, float]] = []
        if self.fx_dir is not None:
            for lay in self.fx_layers:
                img = _read_pass(_numbered(self.fx_dir, f"fx_{lay['id']}", i), self.size)
                if img is not None:
                    out.append((img, lay["depth"]))
        if self.prop_dir is not None:
            for p in self.props:
                st = p["states"][i]
                if not st["visible"]:
                    continue
                shadow = _read_pass(_numbered(self.prop_dir, f"shadow_{p['id']}", i), self.size)
                prop = _read_pass(_numbered(self.prop_dir, f"3d_{p['id']}", i), self.size)
                if shadow is not None:
                    out.append((shadow, st["depth_z"] + CARD_Z_NUDGE))
                if prop is not None:
                    out.append((prop, st["depth_z"]))
        return out

    def stack(self) -> list[dict]:
        """Planes and character cards, far to near. A card at the same depth as a plane is drawn in front of it."""
        items = list(self.planes)
        for c in self.cards:
            items.append({"id": c["id"], "z": self.z_ref - CARD_Z_NUDGE, "offset": c["offset"], "rgba": c["rgba"], "card": True,
                          "order": c["z_index"]})
        return sorted(items, key=lambda p: (-p["z"], p.get("order", 0)))

    def render(self, i: int) -> np.ndarray:
        """BGR frame `i` of the shot at `out_size`."""
        if not 0 <= i < self.total:
            raise UserError(f"{self.shot_id} has {self.total} frames in its timeline, frame {i} is outside")
        cam = camera.cam_at(self.track, i)
        planes = self.stack()
        base, _ = camera.render_frame(planes[:1], cam, self.size, self.z_ref)
        rest = planes[1:]
        out = base
        for rgba, depth in sorted(self.passes_at(i), key=lambda p: -p[1]):
            behind = [p for p in rest if p["z"] > depth]
            rest = [p for p in rest if p["z"] <= depth]
            if behind:
                fg, alpha = camera.render_frame(behind, cam, self.size, self.z_ref, extend_first=False)
                out = over(out, np.dstack([fg, alpha]))
            out = over(out, rgba)
        if rest:
            fg, alpha = camera.render_frame(rest, cam, self.size, self.z_ref, extend_first=False)
            out = over(out, np.dstack([fg, alpha]))
        if self.out_size != self.size:
            out = cv2.resize(out, self.out_size, interpolation=cv2.INTER_AREA)
        return out

    def frames(self, first: int, last: int) -> Iterator[np.ndarray]:
        for i in range(first, last + 1):
            yield self.render(i)

    def describe(self) -> dict:
        return {"shot": self.shot_id, "planes": [p["id"] for p in self.planes], "characters": [c["id"] for c in self.cards],
                "reused": sorted({c["library"]["name"] + "@" + c["library"]["version"] for c in self.cards if c.get("library")}),
                "fx": [f["id"] for f in self.fx_layers], "props": [p["id"] for p in self.props], "size": list(self.size)}


# -- frame source for the encode ----------------------------------------------------------------------------------------

class LayeredFrames:
    """`encode.FrameSource`: renders each piece of a chunk from its shot's layers.

    A piece of a split shot (`shot_007a`) is rendered from the whole shot's layers at its own frames. Only one shot's layers
    are in memory at a time. With `require_approval` (the default) every shot in the chunk must have Gate 2 and Gate 3 approved
    and unchanged, because the encode is the master.
    """

    name = "layered"
    layered = True

    def __init__(self, project_dir: Path, require_approval: bool = True, with_passes: bool = True):
        from layered_engine.render import encode

        self.project_dir = Path(project_dir)
        self.size = encode.output_size(self.project_dir)
        self.require_approval = require_approval
        self.with_passes = with_passes
        self.shots = {s["id"]: s for s in read_shots(self.project_dir)["shots"]}
        self.used: dict[str, dict] = {}

    def _shot_of(self, piece: dict) -> dict:
        sid = piece.get("split_of") or piece["id"]
        shot = self.shots.get(sid)
        if shot is None:
            raise UserError(f"the plan names {sid} but intake/shots.json has no such shot")
        return shot

    def check_approved(self, shot_id: str) -> None:
        from layered_engine.gates import gate2, gate3

        problems = [f"Gate {n} {st}" for n, st in ((2, gate2.status(self.project_dir, shot_id)), (3, gate3.status(self.project_dir, shot_id)))
                    if st != "approved"]
        if problems:
            raise UserError(f"{shot_id} is not ready to render ({'; '.join(problems)}): approve its gates first, "
                            f"or pass require_approval=False for a draft")

    def __call__(self, piece: dict) -> Iterator[np.ndarray]:
        shot = self._shot_of(piece)
        if self.require_approval:
            self.check_approved(shot["id"])
        first, last = piece["start_f"] - shot["start_f"], piece["end_f"] - shot["start_f"]
        composer = ShotComposer(self.project_dir, shot["id"], self.size, self.with_passes)
        if last >= composer.total:
            raise UserError(f"{shot['id']}: the timeline has {composer.total} frames but {piece['id']} needs frame {last}: "
                            f"run `lve camera-test` again for the current shot")
        self.used[piece["id"]] = composer.describe()
        return composer.frames(first, last)



# -- the preview Gate 3 reviews --------------------------------------------------------------------------------------------

def make_preview(project_dir: Path, shot_id: str, height: int = 240, fps: float = 12.0, note: str = "") -> dict:
    """shots/<id>/preview/comp_vNNN/preview.mp4: the composite of the shot's layers, low-res and at `fps` (every n-th frame)."""
    project_dir = Path(project_dir)
    proj_fps = float(load_project(project_dir)["fps"])
    probe = ShotComposer(project_dir, shot_id)
    h = min(height, probe.size[1]) // 2 * 2
    w = round(probe.size[0] * h / probe.size[1]) // 2 * 2
    composer = ShotComposer(project_dir, shot_id, (w, h))
    step = max(1, round(proj_fps / fps))
    folder = common.new_folder(project_dir / "shots" / shot_id / "preview", "comp_v")
    n = 0
    with media.VideoWriter(folder / "preview.mp4", w, h, proj_fps / step, crf=23) as writer:
        for i in range(0, composer.total, step):
            writer.write(composer.render(i))
            n += 1
    record = {"shot": shot_id, "size": [w, h], "fps": proj_fps / step, "frames": n, "step": step, "layers": composer.describe(),
              "time": now_iso(), "note": note}
    (folder / "preview.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    append_event(project_dir, "compose_preview", shot=shot_id, folder=common.rel(project_dir, folder), frames=n, note=note)
    return {**record, "folder": common.rel(project_dir, folder), "file": common.rel(project_dir, folder / "preview.mp4")}
