"""Gate 0 — review and approve the intake (task TASK-011). UI-free so it can be tested and scripted.

Spec: wiki concepts/approval-gates, decisions/gradio-gate-gui, patterns/workspace/project-layout-and-history.
Every action appends to history.jsonl. Approval writes a new versioned record per selected shot
(`shots/<id>/gates/gate_0_vNNN.json`) and one for the plan (`intake/gate_0_vNNN.json`); records are never overwritten.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2

from layered_engine import contracts, overlays
from layered_engine.errors import UserError
from layered_engine.intake import camera_check, chunks, holds, movers
from layered_engine.intake.normalize import source_frame
from layered_engine.intake.shots import SHOTS_NAME, read_shots, write_shots
from layered_engine.intake.storyboard import thumbnail, pick_storyboards
from layered_engine.project import append_event, load_project, now_iso, save_project

OVERRIDE_WARNING = ("Overriding sends a shot the intake rejected ({reason}) into Layer 1. The engine assumes a static "
                    "background and at most a slow pan; expect plate gaps, drift or extra manual work for this shot.")


def _shot(doc: dict, shot_id: str) -> dict:
    for s in doc["shots"]:
        if s["id"] == shot_id:
            return s
    raise UserError(f"unknown shot {shot_id}")


def _next_version(folder: Path, stem: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    n = len(list(folder.glob(f"{stem}_v*.json"))) + 1
    return folder / f"{stem}_v{n:03d}.json"


def latest_approval(project_dir: Path) -> dict | None:
    files = sorted((Path(project_dir) / "intake").glob("gate_0_v*.json"))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def plan_hash(project_dir: Path) -> str:
    h = hashlib.sha256()
    for name in (SHOTS_NAME, chunks.QUEUE_NAME):
        h.update((Path(project_dir) / name).read_bytes())
    return f"sha256:{h.hexdigest()}"


def is_approved(project_dir: Path) -> bool:
    """Approved and unchanged since: the latest approval matches the current shots.json + queue.json."""
    rec = latest_approval(project_dir)
    return bool(rec) and rec["plan_hash"] == plan_hash(project_dir)


def read_queue(project_dir: Path) -> dict:
    return json.loads((Path(project_dir) / chunks.QUEUE_NAME).read_text(encoding="utf-8"))


def override_rejection(project_dir: Path, shot_id: str, note: str = "") -> str:
    """Let a rejected shot through. Returns the warning to show the user."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    shot = _shot(doc, shot_id)
    if shot["status"] != "rejected":
        raise UserError(f"{shot_id} is not rejected")
    shot["override"] = True
    shot["override_note"] = note
    write_shots(project_dir, doc)
    movers.detect(project_dir, only={shot_id})   # rejected shots are not checked for big movers until now
    pick_storyboards(project_dir)          # an overridden shot needs a storyboard frame
    chunks.build_queue(project_dir)
    warning = OVERRIDE_WARNING.format(reason=shot["reason"])
    append_event(project_dir, "gate_0_override", shot=shot_id, reason=shot["reason"], note=note, warning=warning)
    return warning


def undo_override(project_dir: Path, shot_id: str, note: str = "") -> None:
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    shot = _shot(doc, shot_id)
    if not shot.pop("override", None):
        raise UserError(f"{shot_id} has no override")
    shot.pop("override_note", None)
    shot.pop("storyboard", None)
    shot.pop("big_movers", None)
    write_shots(project_dir, doc)
    chunks.build_queue(project_dir)
    append_event(project_dir, "gate_0_undo_override", shot=shot_id, note=note)


def set_storyboard_frame(project_dir: Path, shot_id: str, frame: int, note: str = "") -> dict:
    """Replace the shot's storyboard frame with `frame` (project timeline). Earlier files are kept."""
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    doc = read_shots(project_dir)
    shot = _shot(doc, shot_id)
    if not contracts.selected(shot):
        raise UserError(f"{shot_id} is rejected; override it first")
    if not shot["start_f"] <= frame <= shot["end_f"]:
        raise UserError(f"frame {frame} is outside {shot_id} ({shot['start_f']}-{shot['end_f']})")
    sb_dir = project_dir / "shots" / shot_id / "storyboard"
    sb_dir.mkdir(parents=True, exist_ok=True)
    png, thumb = sb_dir / f"f{frame:04d}.png", sb_dir / f"f{frame:04d}_thumb.jpg"
    if not png.is_file():
        full = source_frame(project_dir, frame)
        cv2.imwrite(str(png), full)
        cv2.imwrite(str(thumb), thumbnail(full, proj["intake"]["storyboard"]["thumb_size"]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    previous = (shot.get("storyboard") or [{}])[0].get("f")
    entry = {"f": frame, "file": png.relative_to(project_dir).as_posix(),
             "thumb": thumb.relative_to(project_dir).as_posix(), "kind": "shot_start", "chosen_by": "user"}
    shot["storyboard"] = [entry]
    write_shots(project_dir, doc)
    append_event(project_dir, "gate_0_storyboard", shot=shot_id, previous=previous, frame=frame,
                 files=[entry["file"]], note=note)
    return entry


def set_chunk_budget(project_dir: Path, max_frames: int, max_shots: int, note: str = "") -> dict:
    project_dir = Path(project_dir)
    if max_frames <= 2 * 12 or max_shots < 1:
        raise UserError("chunk budget too small (need > 24 frames and >= 1 shot)")
    proj = load_project(project_dir)
    old = dict(proj["chunk_budget"])
    proj["chunk_budget"].update({"max_frames": int(max_frames), "max_shots": int(max_shots)})
    save_project(project_dir, proj)
    queue = chunks.build_queue(project_dir)
    append_event(project_dir, "gate_0_budget", previous=old, budget=proj["chunk_budget"],
                 chunks=len(queue["chunks"]), note=note)
    return queue


def _reanalyse(project_dir: Path) -> dict[str, str]:
    """Re-run the camera check with the current overlay masks and rebuild storyboards and queue.

    Overrides survive on shots that are still rejected; a shot that now passes loses its (needless) override.
    Returns {shot_id: "old -> new"} for shots whose status changed.
    """
    before = {s["id"]: s["status"] for s in read_shots(project_dir)["shots"]}
    doc = camera_check.check_shots(project_dir)
    changed = {}
    for s in doc["shots"]:
        if s["status"] != before[s["id"]]:
            changed[s["id"]] = f"{before[s['id']]} -> {s['status']}"
        if s["status"] == "accepted" and s.pop("override", None):
            s.pop("override_note", None)
    write_shots(project_dir, doc)
    movers.detect(project_dir)
    pick_storyboards(project_dir)
    chunks.build_queue(project_dir)
    return changed


MIN_EDIT_FRAMES = 2     # a shot made by a cut edit must keep at least this many frames


def _next_shot_id(doc: dict) -> str:
    return f"shot_{max(int(s['id'][5:]) for s in doc['shots']) + 1:03d}"


def _cut_entry(doc: dict, frame: int) -> dict | None:
    return next((c for c in doc.get("cuts", []) if c["f"] == frame), None)


def _restart_analysis(project_dir: Path, doc: dict, affected: list[str], old_status: dict[str, str],
                      inherit: dict[str, str]) -> dict:
    """After a cut edit: re-analyse only `affected` shots (camera check, holds, storyboard), rebuild the queue.

    `old_status` has the statuses the affected shots had before the edit. `inherit` maps affected shot ids to the
    override note they inherit (absent = no override); an inherited override only sticks while the shot is still
    rejected. Hand-picked storyboard frames stay when they still lie inside the shot.
    Returns {"changed": {shot_id: "old -> new"}, "picks_dropped": [shot ids]}.
    """
    picks_dropped = []
    for s in doc["shots"]:
        if s["id"] not in affected:
            continue
        for key in ("camera", "bg_residual_pct", "holds", "reason", "override", "override_note", "big_movers"):
            s.pop(key, None)
        s["status"] = "pending"
        kept = [e for e in s.get("storyboard") or [] if e.get("chosen_by") == "user"
                and s["start_f"] <= e["f"] <= s["end_f"] and e["file"].startswith(f"shots/{s['id']}/storyboard/")]
        if s.get("storyboard") and not kept and any(e.get("chosen_by") == "user" for e in s["storyboard"]):
            picks_dropped.append(s["id"])
        if kept:
            s["storyboard"] = kept
        else:
            s.pop("storyboard", None)
    write_shots(project_dir, doc)
    only = set(affected)
    camera_check.check_shots(project_dir, only=only)
    holds.compute_holds(project_dir, only=only)
    doc = read_shots(project_dir)
    for s in doc["shots"]:
        if s["id"] in inherit and s["status"] == "rejected":
            s["override"], s["override_note"] = True, inherit[s["id"]]
    write_shots(project_dir, doc)
    movers.detect(project_dir, only=only)
    pick_storyboards(project_dir, only=only)
    chunks.build_queue(project_dir)
    changed = {}
    for s in read_shots(project_dir)["shots"]:
        if s["id"] in affected:
            before = old_status.get(s["id"], "new")
            if before != s["status"]:
                changed[s["id"]] = f"{before} -> {s['status']}"
    return {"changed": changed, "picks_dropped": picks_dropped}


def _log_cut_edit(project_dir: Path, action: str, note: str, **details) -> None:
    append_event(project_dir, "gate_0_cut_edit", action=action, note=note, files=[SHOTS_NAME, chunks.QUEUE_NAME],
                 **details)


def move_cut(project_dir: Path, shot_id: str, new_start: int, note: str = "") -> dict:
    """Move the cut in front of `shot_id` so the shot starts at `new_start`; the shot before it grows or shrinks."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    i = next((n for n, s in enumerate(doc["shots"]) if s["id"] == shot_id), None)
    if i is None:
        raise UserError(f"unknown shot {shot_id}")
    if i == 0:
        raise UserError(f"{shot_id} is the first shot: there is no cut in front of it to move")
    prev, shot = doc["shots"][i - 1], doc["shots"][i]
    new_start = int(new_start)
    if new_start == shot["start_f"]:
        raise UserError(f"the cut is already at frame {new_start}")
    if not prev["start_f"] + MIN_EDIT_FRAMES <= new_start <= shot["end_f"] - MIN_EDIT_FRAMES + 1:
        raise UserError(f"the cut must stay between frames {prev['start_f'] + MIN_EDIT_FRAMES} and "
                        f"{shot['end_f'] - MIN_EDIT_FRAMES + 1} so that both shots keep at least "
                        f"{MIN_EDIT_FRAMES} frames")
    status = {s["id"]: s["status"] for s in (prev, shot)}
    inherit = {s["id"]: s.get("override_note", "") for s in (prev, shot) if s.get("override")}
    old = shot["start_f"]
    cut = _cut_entry(doc, old)
    if cut:
        cut.update({"f": new_start, "hash_confirmed": False, "edited": True})
    else:
        doc.setdefault("cuts", []).append({"f": new_start, "hash_confirmed": False, "edited": True})
    doc["cuts"].sort(key=lambda c: c["f"])
    prev["end_f"], shot["start_f"] = new_start - 1, new_start
    result = _restart_analysis(project_dir, doc, [prev["id"], shot_id], status, inherit)
    _log_cut_edit(project_dir, "move", note, shot=shot_id, previous=old, frame=new_start,
                  affected=[prev["id"], shot_id], **result)
    return {"affected": [prev["id"], shot_id], **result}


def merge_shots(project_dir: Path, shot_id: str, note: str = "") -> dict:
    """Remove the cut in front of `shot_id`: it joins the shot before it, which keeps its id."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    i = next((n for n, s in enumerate(doc["shots"]) if s["id"] == shot_id), None)
    if i is None:
        raise UserError(f"unknown shot {shot_id}")
    if i == 0:
        raise UserError(f"{shot_id} is the first shot: there is no previous shot to merge it into")
    prev, shot = doc["shots"][i - 1], doc["shots"][i]
    status = {prev["id"]: prev["status"]}
    notes = [s.get("override_note", "") for s in (prev, shot) if s.get("override")]
    inherit = {prev["id"]: " / ".join(n for n in notes if n)} if notes else {}
    cut_f = shot["start_f"]
    doc["cuts"] = [c for c in doc.get("cuts", []) if c["f"] != cut_f]
    prev["end_f"] = shot["end_f"]
    doc["shots"].pop(i)
    result = _restart_analysis(project_dir, doc, [prev["id"]], status, inherit)
    _log_cut_edit(project_dir, "merge", note, shot=shot_id, into=prev["id"], removed_cut=cut_f,
                  affected=[prev["id"]], **result)
    return {"affected": [prev["id"]], "merged_into": prev["id"], **result}


def split_shot(project_dir: Path, shot_id: str, at_frame: int, note: str = "") -> dict:
    """Cut `shot_id` in two: frames from `at_frame` on become a new shot (next free id)."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    shot = _shot(doc, shot_id)
    at = int(at_frame)
    if not shot["start_f"] + MIN_EDIT_FRAMES <= at <= shot["end_f"] - MIN_EDIT_FRAMES + 1:
        raise UserError(f"split {shot_id} between frames {shot['start_f'] + MIN_EDIT_FRAMES} and "
                        f"{shot['end_f'] - MIN_EDIT_FRAMES + 1} so that both parts keep at least "
                        f"{MIN_EDIT_FRAMES} frames")
    new_id = _next_shot_id(doc)
    status = {shot_id: shot["status"]}
    inherit = {shot_id: shot.get("override_note", ""), new_id: shot.get("override_note", "")} if shot.get("override") else {}
    new = {"id": new_id, "start_f": at, "end_f": shot["end_f"], "status": "pending"}
    shot["end_f"] = at - 1
    doc["shots"].insert(doc["shots"].index(shot) + 1, new)
    doc.setdefault("cuts", []).append({"f": at, "hash_confirmed": False, "edited": True})
    doc["cuts"].sort(key=lambda c: c["f"])
    result = _restart_analysis(project_dir, doc, [shot_id, new_id], status, inherit)
    _log_cut_edit(project_dir, "split", note, shot=shot_id, new_shot=new_id, frame=at,
                  affected=[shot_id, new_id], **result)
    return {"affected": [shot_id, new_id], "new_shot": new_id, **result}


def add_overlay_mask(project_dir: Path, x: float, y: float, w: float, h: float, frames: list[int] | None = None,
                     label: str = "", note: str = "") -> dict:
    """Declare a burned-in logo/caption rectangle (fractions of the frame) and re-run the camera check."""
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    masks = proj.get("overlay_masks") or []
    mask = overlays.validate({"x": x, "y": y, "w": w, "h": h, "frames": frames, "label": label})
    mask["id"] = overlays.next_id(masks)
    proj["overlay_masks"] = masks + [mask]
    save_project(project_dir, proj)
    changed = _reanalyse(project_dir)
    append_event(project_dir, "gate_0_overlay_mask", action="add", mask=mask, changed=changed, note=note)
    return {"mask": mask, "changed": changed}


def remove_overlay_mask(project_dir: Path, mask_id: str, note: str = "") -> dict:
    project_dir = Path(project_dir)
    proj = load_project(project_dir)
    masks = proj.get("overlay_masks") or []
    gone = next((m for m in masks if m["id"] == mask_id), None)
    if gone is None:
        raise UserError(f"unknown overlay mask {mask_id}")
    proj["overlay_masks"] = [m for m in masks if m["id"] != mask_id]
    save_project(project_dir, proj)
    changed = _reanalyse(project_dir)
    append_event(project_dir, "gate_0_overlay_mask", action="remove", mask=gone, changed=changed, note=note)
    return {"mask": gone, "changed": changed}


def approve(project_dir: Path, note: str = "") -> dict:
    """Validate, then record the approval. The first queued chunk becomes in_progress."""
    project_dir = Path(project_dir)
    doc = read_shots(project_dir)
    queue = read_queue(project_dir)
    contracts.check(contracts.validate_shots(doc) + contracts.validate_queue(queue, doc))
    if not queue["chunks"]:
        raise UserError("nothing to approve: no shot was accepted")
    for c in queue["chunks"]:
        c["status"] = "queued"
    queue["chunks"][0]["status"] = "in_progress"
    (project_dir / chunks.QUEUE_NAME).write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
    phash = plan_hash(project_dir)
    time = now_iso()
    files = []
    for s in doc["shots"]:
        if not contracts.selected(s):
            continue
        rec = {"gate": 0, "time": time, "shot": s["id"], "start_f": s["start_f"], "end_f": s["end_f"],
               "storyboard": s["storyboard"], "camera": s["camera"], "big_movers": s.get("big_movers", []),
               "override": bool(s.get("override")),
               "plan_hash": phash, "note": note}
        path = _next_version(project_dir / "shots" / s["id"] / "gates", "gate_0")
        path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        files.append(path.relative_to(project_dir).as_posix())
    plan = {"gate": 0, "time": time, "plan_hash": phash, "chunks": queue["chunks"], "note": note,
            "rejected": [{"id": s["id"], "reason": s["reason"]} for s in doc["shots"]
                         if s["status"] == "rejected" and not s.get("override")],
            "overridden": [s["id"] for s in doc["shots"] if s.get("override")]}
    plan_path = _next_version(project_dir / "intake", "gate_0")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    files.append(plan_path.relative_to(project_dir).as_posix())
    append_event(project_dir, "gate_0_approved", inputs_hash=phash, files=files, note=note,
                 chunks=len(queue["chunks"]))
    return plan
