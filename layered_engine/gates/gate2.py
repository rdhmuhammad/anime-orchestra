"""Gate 2 — approve the cutouts, the clean plate and the layers manifest of a shot (task TASK-030). UI-free.

Spec: wiki concepts/approval-gates, concepts/layer-2-cutouts-and-clean-plate, patterns/contracts/layers-manifest.

`checks()` reads what the earlier steps already measured and lists it as pass / fail / missing / n/a / manual:

    cutouts       the newest cutout found at least one character
    plate         the hard contract: a clean plate made from *these* cutouts and with *every* character removed
    manifest      valid, and built from the newest plate and cutouts (not an older version)
    coverage      the camera coverage test of `lve camera-test` (hard fail; n/a for a locked-off shot)
    shift_test    leftover/halo test of the static shift (a failure blocks; never run only warns)
    joint_gaps    the +-45 degree joint gap test of the part split
    swing, sheets secondary-part swing test and hand/expression sheet alignment: not built yet, shown as "manual" when the
                  manifest has such layers so nobody assumes they were checked

A failed check, or a missing one the contract requires, blocks approval. The edits Gate 2 allows each write a new version
(`vNNN`, `plate_vNNN`, `manifest_vNNN`) and leave the old ones as they are. Approval records the sha256 of every file it
covers in `gates/gate_2_vNNN.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

from layered_engine.errors import UserError
from layered_engine.gates import common, gate1
from layered_engine.intake.shots import read_shots
from layered_engine.layers import clean_plate, cutout, manifest
from layered_engine.project import append_event, now_iso
from layered_engine.render import camera

GATE = 2
PASS, FAIL, MISSING, NA, MANUAL = "pass", "fail", "missing", "n/a", "manual"


def layers_dir(project_dir: Path, shot_id: str) -> Path:
    return Path(project_dir) / "shots" / shot_id / "layers"


def _json(path: Path | None) -> dict | list | None:
    if path is None or not Path(path).is_file():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def versions(project_dir: Path, shot_id: str) -> dict:
    """The newest folder of each kind (or None)."""
    root = layers_dir(project_dir, shot_id)
    return {"cutouts": common.latest_folder(root, "v"), "plate": common.latest_folder(root, "plate_v"),
            "parts": common.latest_folder(root, "parts_v"), "manifest": common.latest_folder(root, "manifest_v"),
            "camera_test": common.latest_folder(root, camera.SUBDIR),
            "shift_test": common.latest_folder(root, "shift_test_v")}


def _check(cid: str, label: str, state: str, detail: str, required: bool = True) -> dict:
    return {"id": cid, "label": label, "state": state, "detail": detail, "required": required}


def _manifest_layers(folder: Path | None):
    doc = _json(folder / manifest.MANIFEST_NAME) if folder else None
    return doc if isinstance(doc, list) else None


def checks(project_dir: Path, shot_id: str) -> list[dict]:
    project_dir = Path(project_dir)
    shot = next((s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id), None)
    if shot is None:
        raise UserError(f"unknown shot {shot_id}")
    v = versions(project_dir, shot_id)
    out = []

    cut = _json(v["cutouts"] / "cutout.json") if v["cutouts"] else None
    if cut is None:
        out.append(_check("cutouts", "Cutouts", MISSING, f"no cutouts yet: run `lve cutout {project_dir.name} {shot_id}`"))
    elif not cut["characters"]:
        out.append(_check("cutouts", "Cutouts", FAIL, f"{v['cutouts'].name} found no character: " + "; ".join(cut.get("warnings") or ["mark the figure with a box"])))
    else:
        out.append(_check("cutouts", "Cutouts", PASS, f"{v['cutouts'].name}: " + ", ".join(c["id"] for c in cut["characters"])))

    plate = _json(v["plate"] / "plate.json") if v["plate"] else None
    if plate is None:
        out.append(_check("plate", "Clean plate behind every character", MISSING, f"no clean plate yet: run `lve plate {project_dir.name} {shot_id}`"))
    elif cut is None or not cut["characters"]:
        out.append(_check("plate", "Clean plate behind every character", FAIL, f"{v['plate'].name} has no valid cutouts to match"))
    elif plate.get("cutouts") != v["cutouts"].name:
        out.append(_check("plate", "Clean plate behind every character", FAIL,
                          f"{v['plate'].name} was made from {plate.get('cutouts')}, the newest cutouts are {v['cutouts'].name}: make the plate again"))
    else:
        left = [c["id"] for c in cut["characters"] if c["id"] not in plate.get("removed", [])]
        out.append(_check("plate", "Clean plate behind every character", FAIL if left else PASS,
                          f"{', '.join(left)} still in {v['plate'].name}" if left else
                          f"{v['plate'].name}: {', '.join(plate['removed'])} removed, hole {plate['hole_pct']} % of the frame"
                          + (f"; {len(plate['warnings'])} warning(s)" if plate.get("warnings") else "")))

    layers = _manifest_layers(v["manifest"])
    parts_doc = _json(v["parts"] / "parts.json") if v["parts"] else None
    if layers is None:
        out.append(_check("manifest", "Layers manifest", MISSING, f"no manifest yet: write one here, or run `lve manifest {project_dir.name} {shot_id}`"))
    else:
        problems = manifest.check_file(v["manifest"] / manifest.MANIFEST_NAME)
        base = v["manifest"]
        stale = []
        if v["plate"]:
            bg = next((m for m in layers if m["type"] == "background"), None)
            if bg is None or (base / bg["file"]).resolve() != (v["plate"] / "bg_plate.png").resolve():
                stale.append(f"its background is not {v['plate'].name}")
        allowed = {v["cutouts"].name if v["cutouts"] else None}
        if parts_doc and v["cutouts"] and parts_doc.get("cutout") == v["cutouts"].name:
            allowed.add(v["parts"].name)
        for m in layers:
            if m.get("library"):                  # library art sits next to the manifest (library.reuse); its provenance is in the layer
                continue
            if m["type"] == "character_part" and "file" in m and (base / m["file"]).resolve().parent.name not in allowed:
                stale.append(f"{m['id']} comes from {(base / m['file']).resolve().parent.name}, not {' or '.join(sorted(a for a in allowed if a))}")
                break
        if problems:
            out.append(_check("manifest", "Layers manifest", FAIL, f"{v['manifest'].name} is not valid: {problems[0]}"))
        elif stale:
            out.append(_check("manifest", "Layers manifest", FAIL, f"{v['manifest'].name} is out of date ({stale[0]}): write it again"))
        else:
            out.append(_check("manifest", "Layers manifest", PASS, f"{v['manifest'].name}: {len(layers)} layer(s), files checked"))

    cov = _json(v["camera_test"] / "report.json") if v["camera_test"] else None
    still = (shot.get("camera") or {}).get("move", "hold") == "hold"
    if cov is None:
        out.append(_check("coverage", "Camera coverage test", NA if still else MISSING,
                          "the camera does not move: nothing to cover" if still else
                          f"not run yet: `lve camera-test {project_dir.name} {shot_id}` (a hard fail at this gate)", required=not still))
    else:
        c = cov["coverage"]
        out.append(_check("coverage", "Camera coverage test", PASS if cov["coverage"]["passed"] else FAIL,
                          f"{v['camera_test'].name}: " + (f"all {c['frames']} frames covered" if c["passed"] else
                          f"{len(c['failing_frames'])} of {c['frames']} frames show uncovered pixels (first at frame {c['failing_frames'][0]['frame']})")))

    shift = _json(v["shift_test"] / "report.json") if v["shift_test"] else None
    if shift is None:
        out.append(_check("shift_test", "Static shift test (halo, leftovers)", MISSING, f"not run yet: `lve shift-test {project_dir.name} {shot_id}`", required=False))
    else:
        bad = [r for r in shift["results"] if not r["passed"]]
        out.append(_check("shift_test", "Static shift test (halo, leftovers)", FAIL if bad else PASS,
                          f"{v['shift_test'].name}: " + (f"{len(bad)} of {len(shift['results'])} shifts leave halo or leftovers" if bad else
                                                         f"{len(shift['results'])} shifts clean"), required=False))

    gap = (parts_doc or {}).get("gap_test")
    if parts_doc is None:
        out.append(_check("joint_gaps", "Joint gap test (+-45 degrees)", NA, "the character is not split into parts", required=False))
    else:
        out.append(_check("joint_gaps", "Joint gap test (+-45 degrees)", PASS if gap and gap["passed"] else FAIL,
                          f"{v['parts'].name}: " + ("no gap at any joint" if gap and gap["passed"] else "a joint opens a gap when rotated"), required=False))

    kinds = {m["type"] for m in layers or []}
    out.append(_check("swing", "Secondary-part swing test", MANUAL if "secondary" in kinds else NA,
                      "the swing test is not built yet: rotate each secondary part by hand and look for holes in its parent"
                      if "secondary" in kinds else "no secondary parts", required=False))
    out.append(_check("sheets", "Hand and expression sheet alignment", MANUAL if "sprite_swap" in kinds else NA,
                      "sheet alignment is not measured yet: onion-skin each variant over the frame-0 sprite by eye"
                      if "sprite_swap" in kinds else "no sprite sheets", required=False))
    return out


def blockers(checklist: list[dict]) -> list[str]:
    return [f"{c['label']}: {c['detail']}" for c in checklist
            if c["state"] == FAIL or (c["state"] == MISSING and c["required"])]


# -- the edits Gate 2 allows (each writes a new version) ---------------------------------------------------------------

def recut(project_dir: Path, shot_id: str, boxes: list[tuple[int, int, int, int]] | None = None, model: str = "birefnet",
          note: str = "") -> dict:
    """Mask refinement by box: cut the figure(s) inside `boxes` (x, y, w, h in frame pixels) into a new `vNNN`.

    The clean plate and the manifest of the older cutouts no longer match; they have to be made again.
    """
    res = cutout.cut_shot(Path(project_dir), shot_id, model, None, [tuple(int(v) for v in b) for b in boxes] if boxes else None)
    append_event(project_dir, "gate_2_recut", shot=shot_id, folder=res["folder"], boxes=[list(b) for b in boxes or []], model=model,
                 characters=len(res["characters"]), note=note)
    return res


def replate(project_dir: Path, shot_id: str, dilate: int = clean_plate.DILATE_PX, runner=None, note: str = "") -> dict:
    """Re-inpaint the background behind the newest cutouts into a new `plate_vNNN`."""
    res = clean_plate.make_plate(Path(project_dir), shot_id, dilate=dilate, runner=runner)
    append_event(project_dir, "gate_2_replate", shot=shot_id, folder=res["folder"], dilate_px=dilate, hole_pct=res["hole_pct"], note=note)
    return res


def make_manifest(project_dir: Path, shot_id: str, note: str = "") -> dict:
    """Write the next `manifest_vNNN` from the newest cutouts and plate (the split parts, when there are some)."""
    project_dir = Path(project_dir)
    v = versions(project_dir, shot_id)
    parts = _json(v["parts"] / "parts.json") if v["parts"] else None
    if parts and v["cutouts"] and parts.get("cutout") == v["cutouts"].name:
        from layered_engine.layers import parts as parts_module

        res = parts_module.write_parts_manifest(project_dir, shot_id)
    else:
        res = manifest.write_manifest(project_dir, shot_id)
    append_event(project_dir, "gate_2_manifest", shot=shot_id, file=res["file"], layers=[m["id"] for m in res["layers"]], note=note)
    return res


# -- approval --------------------------------------------------------------------------------------------------------

def _covered_files(project_dir: Path, shot_id: str) -> tuple[list[str], dict]:
    v = versions(project_dir, shot_id)
    layers = _manifest_layers(v["manifest"]) or []
    files = [common.rel(project_dir, v["manifest"] / manifest.MANIFEST_NAME)] if v["manifest"] else []
    for m in layers:
        for name in (m.get("file"), m.get("valid_alpha")):
            if name and v["manifest"]:
                files.append(common.rel(project_dir, (v["manifest"] / name).resolve()))
    for key, name in (("cutouts", "cutout.json"), ("plate", "plate.json"), ("parts", "parts.json")):
        if v[key]:
            files.append(common.rel(project_dir, v[key] / name))
    for key in ("camera_test", "shift_test"):
        if v[key] and (v[key] / "report.json").is_file():
            files.append(common.rel(project_dir, v[key] / "report.json"))
    return files, {k: (p.name if p else None) for k, p in v.items()}


def status(project_dir: Path, shot_id: str) -> str:
    """"approved", "changed" (a covered file changed, or a newer cutout/plate/manifest/test exists) or "not approved"."""
    state = common.record_status(project_dir, shot_id, GATE)
    if state != "approved":
        return state
    rec = common.latest_record(project_dir, shot_id, GATE)
    return "approved" if _covered_files(project_dir, shot_id)[1] == rec["versions"] else "changed"


def approve(project_dir: Path, shot_id: str, note: str = "") -> dict:
    project_dir = Path(project_dir)
    if gate1.status(project_dir, shot_id) != "approved":
        raise UserError(f"Gate 1 is not approved for {shot_id} (or changed since): approve the first frame before the cutouts")
    checklist = checks(project_dir, shot_id)
    problems = blockers(checklist)
    if problems:
        raise UserError("Gate 2 cannot be approved yet:\n  " + "\n  ".join(problems))
    rels, names = _covered_files(project_dir, shot_id)
    files = common.hash_files(project_dir, rels)
    record = {"gate": GATE, "time": now_iso(), "shot": shot_id, "versions": names,
              "checks": [{k: c[k] for k in ("id", "state", "detail")} for c in checklist], "files": files, "note": note}
    path = common.write_new_json(common.gates_dir(project_dir, shot_id), "gate_2", record)
    manifest_file = next(r for r in rels if r.endswith(manifest.MANIFEST_NAME))
    append_event(project_dir, "gate_2_approved", shot=shot_id, versions=names, inputs_hash=f"sha256:{files[manifest_file]}",
                 files=[common.rel(project_dir, path), manifest_file], note=note)
    return record
