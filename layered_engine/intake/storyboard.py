"""0d — storyboard frame picking (task TASK-008).

Spec: wiki patterns/intake/storyboard-frame-picking, decisions/one-storyboard-frame-per-shot.
One frame per accepted shot: the sharpest (variance of the Laplacian on the proxy) among the shot's first
`search_frames` frames, ties → earliest. Only that frame is pulled at full resolution, plus a small JPEG thumbnail
for the gate GUI and the LLM. View keys (landmark triggers) come in later phases.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from layered_engine import media
from layered_engine.contracts import selected as is_selected  # accepted, or rejected + overridden at Gate 0
from layered_engine.intake.normalize import source_frame
from layered_engine.intake.shots import SHOTS_NAME, read_shots, write_shots
from layered_engine.project import append_event, load_project, resolve_project


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_sharpest(scores: list[float]) -> int:
    """Index of the highest score; ties go to the earliest frame."""
    best = max(scores)
    return next(i for i, s in enumerate(scores) if s == best)


def thumbnail(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def pick_storyboards(project_dir: Path, only: set[str] | None = None) -> dict:
    """Pick one frame per selected shot. `only` limits the work (and the frames read) to those shot ids."""
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    cfg = proj["intake"]["storyboard"]
    doc = read_shots(project_dir)
    selected = [s for s in doc["shots"] if is_selected(s) and (only is None or s["id"] in only)]

    # candidate frames per shot, scored in one sequential pass over the proxy
    candidates = {s["id"]: list(range(s["start_f"], min(s["start_f"] + cfg["search_frames"], s["end_f"] + 1)))
                  for s in selected}
    wanted = {f: sid for sid, frames in candidates.items() for f in frames}
    scores: dict[int, float] = {}
    first, last = min(wanted, default=0), max(wanted, default=-1)
    if wanted:
        for f, gray in enumerate(media.iter_frames(project_dir / proj["proxy"]["file"], gray=True, start=first,
                                                   stop=last + 1), start=first):
            if f in wanted:
                scores[f] = sharpness(gray)

    written = []
    for shot in doc["shots"]:
        if only is not None and shot["id"] not in only:
            continue                      # untouched: keeps its frame, files and hand-picked choice
        if not is_selected(shot):
            shot.pop("storyboard", None)
            continue
        if any(e.get("chosen_by") == "user" for e in shot.get("storyboard") or []):
            continue  # a frame picked by hand at Gate 0 wins over the automatic pick
        frames = [f for f in candidates[shot["id"]] if f in scores]
        f = frames[pick_sharpest([scores[x] for x in frames])]
        sb_dir = project_dir / "shots" / shot["id"] / "storyboard"
        sb_dir.mkdir(parents=True, exist_ok=True)
        approved = any((project_dir / "shots" / shot["id"] / "gates").glob("gate_0_v*.json"))
        if not approved:  # before Gate 0 nothing here is approved yet, so stale picks may go
            for old in list(sb_dir.glob("f*.png")) + list(sb_dir.glob("f*_thumb.jpg")):
                if not old.name.startswith(f"f{f:04d}"):
                    old.unlink()
        name = f"f{f:04d}"
        png, thumb = sb_dir / f"{name}.png", sb_dir / f"{name}_thumb.jpg"
        if not png.is_file():
            full = source_frame(project_dir, f)
            cv2.imwrite(str(png), full)
            cv2.imwrite(str(thumb), thumbnail(full, cfg["thumb_size"]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        rel = lambda p: p.relative_to(project_dir).as_posix()  # noqa: E731
        shot["storyboard"] = [{"f": f, "file": rel(png), "thumb": rel(thumb), "kind": "shot_start",
                               "sharpness": round(scores[f], 1)}]
        written.append(rel(png))
    write_shots(project_dir, doc)
    append_event(project_dir, "intake_storyboard", files=[SHOTS_NAME, *written], shots=len(written),
                 **({"only": sorted(only)} if only is not None else {}))
    return doc


def add_cli(steps) -> None:
    p = steps.add_parser("storyboard", help="0d: pick one storyboard frame per accepted shot (full-res PNG)")
    p.add_argument("project")

    def run(args):
        doc = pick_storyboards(resolve_project(args.project))
        for s in doc["shots"]:
            if s.get("storyboard"):
                sb = s["storyboard"][0]
                print(f"  {s['id']}: frame {sb['f']} -> {sb['file']}")

    p.set_defaults(func=run)
