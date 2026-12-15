"""Gates 1-3 as tabs of the gate screen (task TASK-030). All state lives in the project files; the logic is in gates/gate1-3.py.

Spec: wiki concepts/approval-gates, decisions/gradio-gate-gui. Gate 0's tab is gui/gate0_app.py, which calls `build_tabs`
inside its Blocks. Every button calls one function of the UI-free gate modules, which logs to history.jsonl and writes a
new version instead of changing an approved file; a refused action shows its reason and changes nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from layered_engine import contracts
from layered_engine.errors import UserError
from layered_engine.gates import common, gate1, gate2, gate3
from layered_engine.intake.shots import read_shots
from layered_engine.layers import cutout as cutout_module
from layered_engine.look import stylize

PREVIEW_WIDTH = 640
ICONS = {"pass": "✅ pass", "fail": "❌ fail", "missing": "⛔ missing", "n/a": "— n/a", "manual": "👁 look yourself"}
CHECK_HEADERS = ["check", "result", "detail"]


def _rgb(img: np.ndarray | None, width: int = PREVIEW_WIDTH) -> np.ndarray | None:
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:                      # straight alpha over mid-grey
        a = img[..., 3:4].astype(np.float32) / 255
        img = (img[..., :3] * a + 128 * (1 - a)).astype(np.uint8)
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def selected_ids(project_dir: Path) -> list[str]:
    return [s["id"] for s in read_shots(project_dir)["shots"] if contracts.selected(s) and s.get("storyboard")]


def status_text(project_dir: Path, shot_id: str, gate: int, state: str) -> str:
    if state == "approved":
        return common.status_line(project_dir, shot_id, gate)
    return "⚠️ Changed since the last approval — approve again." if state == "changed" else "⏳ Not approved yet."


def check_rows(checklist: list[dict]) -> list[list]:
    return [[c["label"] + ("" if c["required"] else " (advisory)"), ICONS[c["state"]], c["detail"]] for c in checklist]


def blockers_text(problems: list[str]) -> str:
    return "**Blocks approval:**\n" + "\n".join(f"- {p}" for p in problems) if problems else "_Nothing blocks approval._"


# -- Gate 1 -----------------------------------------------------------------------------------------------------------

def _tab_gate1(project_dir: Path, ids: list[str]):
    with gr.Tab("Gate 1 · first frame"):
        gr.Markdown("Pick the frame that becomes the shot's look, declare how far the camera may move (Layer 2 sizes its plates "
                    "from it, Gate 3 keeps the move inside it), then approve. Edits make a new candidate; nothing is overwritten.")
        shot = gr.Dropdown(ids, value=ids[0], label="Shot")
        status = gr.Markdown()
        with gr.Row():
            with gr.Column():
                cand = gr.Radio([], label="Candidate for the first frame")
                image = gr.Image(label="Candidate", interactive=False)
            with gr.Column():
                info = gr.Markdown()
                move = gr.Dropdown(list(contracts.CAMERA_MOVES), label="Camera move", value="hold")
                with gr.Row():
                    ox, oy = gr.Number(label="max offset x (px of this frame)", value=0), gr.Number(label="max offset y (px)", value=0)
                suggest = gr.Button("Use the intake's measurement")
                note = gr.Textbox(label="Note (saved with the next action)")
                approve = gr.Button("Approve Gate 1", variant="primary")
        with gr.Accordion("Edits: re-roll, repaint, inpaint a region", open=False):
            with gr.Row():
                backend = gr.Radio(["cartoon", "fastsd"], value="cartoon", label="Stylizer (cartoon = model-free stand-in)")
                command = gr.Textbox(label="FastSD command (or LVE_FASTSD_CMD)")
            with gr.Row():
                checkpoint, licence = gr.Textbox(label="Checkpoint"), gr.Textbox(label="Its licence")
            prompt = gr.Textbox(label="Prompt", value=stylize.DEFAULT_PROMPT)
            with gr.Row():
                strength = gr.Slider(0.1, 1.0, value=stylize.DEFAULT_STRENGTH, step=0.05, label="Strength")
                steps = gr.Slider(1, 8, value=stylize.DEFAULT_STEPS, step=1, label="Steps")
            reroll = gr.Button("Re-roll with this prompt")
            gr.Markdown("**Paint over:** edit a copy of the candidate above (same size) in any paint program, upload it, keep it.")
            upload = gr.Image(label="Repainted frame", type="numpy", image_mode="RGB")
            paint = gr.Button("Keep this repaint as a candidate")
            gr.Markdown("**Inpaint a region** of the candidate above (pixels of that image): LaMa fills the rectangle.")
            with gr.Row():
                rx, ry = gr.Number(label="x", value=0, precision=0), gr.Number(label="y", value=0, precision=0)
                rw, rh = gr.Number(label="width", value=100, precision=0), gr.Number(label="height", value=60, precision=0)
            inpaint = gr.Button("Inpaint this region")

        outs = [status, cand, image, info, move, ox, oy]

        def refresh(shot_id, message=None, keep=None):
            cands = gate1.candidates(project_dir, shot_id)
            rec = common.latest_record(project_dir, shot_id, 1)
            chosen = keep if keep in [c["id"] for c in cands] else (rec["candidate"]["id"] if rec else cands[-1]["id"])
            intent = rec["camera_intent"] if rec else gate1.default_camera_intent(project_dir, shot_id)
            img = gate1.read_candidate(project_dir, shot_id, chosen)
            c = gate1.candidate(project_dir, shot_id, chosen)
            text = (message + "\n\n" if message else "") + status_text(project_dir, shot_id, 1, gate1.status(project_dir, shot_id))
            shot_doc = next(s for s in read_shots(project_dir)["shots"] if s["id"] == shot_id)
            cam = shot_doc.get("camera", {})
            details = (f"**{c['label']}** · {img.shape[1]}x{img.shape[0]}\n\nIntake measured camera **{cam.get('move')}**, pan "
                       f"{cam.get('pan_pct')} % of the frame, zoom {cam.get('scale_pct')} %. The offsets below are pixels of the "
                       "frame you approve; a move may be at most 10 % of its size.")
            return (text, gr.update(choices=[(x["label"], x["id"]) for x in cands], value=chosen), _rgb(img), details,
                    intent["move"], intent["max_offset_px"][0], intent["max_offset_px"][1])

        def act(fn, clears_note=True):
            def run(shot_id, current, *args):
                try:
                    msg = fn(shot_id, current, *args) or ""
                    keep = current
                    if isinstance(msg, tuple):
                        msg, keep = msg
                    return (*refresh(shot_id, msg, keep), "" if clears_note else gr.update())
                except UserError as exc:
                    return (*refresh(shot_id, f"❌ {exc}", current), gr.update())
            return run

        shot.change(lambda s: refresh(s), [shot], outs)
        cand.change(lambda s, c: _rgb(gate1.read_candidate(project_dir, s, c)) if c else None, [shot, cand], [image])
        suggest.click(lambda s: (lambda i: (i["move"], i["max_offset_px"][0], i["max_offset_px"][1]))(gate1.default_camera_intent(project_dir, s)),
                      [shot], [move, ox, oy])
        acted = outs + [note]

        def do_approve(s, c, mv, x, y, n):
            gate1.approve(project_dir, s, c, {"move": mv, "max_offset_px": [x or 0, y or 0], "max_scale": 1.0}, n)
            return f"✅ Gate 1 approved for {s}: {c} locked"

        def do_reroll(s, c, b, cmd, ck, lic, pr, st, steps_, n):
            res = gate1.reroll(project_dir, s, stylize.make_backend(b, cmd or None), ck or None, lic or None, None, pr, float(st), int(steps_), n)
            return f"✔ new candidate {Path(res['folder']).name} in {res['seconds']} s", Path(res["folder"]).name

        def do_paint(s, c, img, n):
            if img is None:
                raise UserError("upload the repainted frame first")
            res = gate1.paint_over(project_dir, s, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), c, n)
            return f"✔ new candidate {res['id']}", res["id"]

        def do_inpaint(s, c, x, y, w, h, n):
            res = gate1.inpaint_region(project_dir, s, (int(x or 0), int(y or 0), int(w or 0), int(h or 0)), c, note=n)
            return f"✔ new candidate {res['id']}", res["id"]

        approve.click(act(do_approve), [shot, cand, move, ox, oy, note], acted)
        reroll.click(act(do_reroll), [shot, cand, backend, command, checkpoint, licence, prompt, strength, steps, note], acted)
        paint.click(act(do_paint), [shot, cand, upload, note], acted)
        inpaint.click(act(do_inpaint), [shot, cand, rx, ry, rw, rh, note], acted)
    return refresh, outs


# -- Gate 2 -----------------------------------------------------------------------------------------------------------

def cutout_sheet(project_dir: Path, shot_id: str) -> list[np.ndarray]:
    """The newest cutouts and the newest plate, ready to look at (cutouts over grey, so halos and strands show)."""
    v = gate2.versions(project_dir, shot_id)
    images = []
    if v["cutouts"]:
        doc = json.loads((v["cutouts"] / "cutout.json").read_text(encoding="utf-8"))
        for c in doc["characters"]:
            layer = cv2.imread(str(project_dir / c["file"]), cv2.IMREAD_UNCHANGED)
            if layer is not None:
                x, y, w, h = c["bbox"]
                images.append(_rgb(layer[y:y + h, x:x + w]))
    if v["plate"] and (v["plate"] / "bg_plate.png").is_file():
        images.append(_rgb(cv2.imread(str(v["plate"] / "bg_plate.png"))))
    return [i for i in images if i is not None]


def _tab_gate2(project_dir: Path, ids: list[str]):
    with gr.Tab("Gate 2 · cutouts & plate"):
        gr.Markdown("Check the cutouts (straight alpha over grey: look for halos and strands), the clean plate behind them and the "
                    "tests below. A failed or missing hard check blocks approval. Edits make new versions.")
        shot = gr.Dropdown(ids, value=ids[0], label="Shot")
        status = gr.Markdown()
        table = gr.Dataframe(headers=CHECK_HEADERS, interactive=False, wrap=True)
        blockers = gr.Markdown()
        gallery = gr.Gallery(label="Cutouts, then the clean plate", columns=3, height=320)
        note = gr.Textbox(label="Note (saved with the next action)")
        approve = gr.Button("Approve Gate 2", variant="primary")
        with gr.Accordion("Edits", open=False):
            gr.Markdown("**Cut again** with a box around the figure (pixels of the storyboard frame), then make the plate and the "
                        "manifest again. Leave the box at 0 to cut with the model alone.")
            with gr.Row():
                bx, by = gr.Number(label="x", value=0, precision=0), gr.Number(label="y", value=0, precision=0)
                bw, bh = gr.Number(label="width", value=0, precision=0), gr.Number(label="height", value=0, precision=0)
                model = gr.Dropdown(sorted(cutout_module.MODELS), value="birefnet", label="Model")
            recut = gr.Button("Cut again")
            dilate = gr.Number(label="Hole growth (px)", value=6, precision=0)
            replate = gr.Button("Re-inpaint the clean plate")
            manifest = gr.Button("Write the layers manifest")

        outs = [status, table, blockers, gallery]

        def refresh(shot_id, message=None):
            checklist = gate2.checks(project_dir, shot_id)
            text = (message + "\n\n" if message else "") + status_text(project_dir, shot_id, 2, gate2.status(project_dir, shot_id))
            return text, check_rows(checklist), blockers_text(gate2.blockers(checklist)), cutout_sheet(project_dir, shot_id)

        def act(fn):
            def run(shot_id, *args):
                try:
                    return (*refresh(shot_id, fn(shot_id, *args)), "")
                except UserError as exc:
                    return (*refresh(shot_id, f"❌ {exc}"), gr.update())
            return run

        acted = outs + [note]
        shot.change(lambda s: refresh(s), [shot], outs)
        approve.click(act(lambda s, n: (gate2.approve(project_dir, s, n), f"✅ Gate 2 approved for {s}")[1]), [shot, note], acted)

        def do_recut(s, x, y, w, h, m, n):
            box = [(int(x), int(y), int(w), int(h))] if (w or 0) > 0 and (h or 0) > 0 else None
            res = gate2.recut(project_dir, s, box, m, n)
            return f"✔ {Path(res['folder']).name}: {len(res['characters'])} character(s). Make the plate and the manifest again."

        recut.click(act(do_recut), [shot, bx, by, bw, bh, model, note], acted)
        replate.click(act(lambda s, d, n: f"✔ {Path(gate2.replate(project_dir, s, int(d or 0), note=n)['folder']).name} written"),
                      [shot, dilate, note], acted)
        manifest.click(act(lambda s, n: f"✔ {gate2.make_manifest(project_dir, s, n)['file']} written"), [shot, note], acted)
    return refresh, outs


# -- Gate 3 -----------------------------------------------------------------------------------------------------------

def _tab_gate3(project_dir: Path, ids: list[str]):
    with gr.Tab("Gate 3 · motion preview"):
        gr.Markdown("Watch the 12 fps proxy, read the checks, tweak what is off. Tweaks are saved as versions next to the shot and "
                    "laid over the base files by the renderers; the camera may be retimed only inside the envelope you declared at Gate 1.")
        shot = gr.Dropdown(ids, value=ids[0], label="Shot")
        status = gr.Markdown()
        table = gr.Dataframe(headers=CHECK_HEADERS, interactive=False, wrap=True)
        blockers = gr.Markdown()
        with gr.Row():
            source = gr.Dropdown(["rig", "props", "fx"], value="rig", label="Make the proxy from")
            make_proxy = gr.Button("Make the 12 fps proxy")
        video = gr.Video(label="Proxy preview (12 fps, low resolution)", interactive=False)
        tweaks = gr.JSON(label="Current tweaks")
        note = gr.Textbox(label="Note (saved with the next action)")
        approve = gr.Button("Approve Gate 3", variant="primary")
        with gr.Accordion("Tweaks", open=False):
            with gr.Row():
                track, z = gr.Textbox(label="Track id"), gr.Number(label="z-index", value=0, precision=0)
                set_z = gr.Button("Set z-index")
            with gr.Row():
                blur = gr.Number(label="Shadow blur radius (px)", value=7.0)
                set_blur = gr.Button("Set shadow blur")
            with gr.Row():
                fx_layer, fx_scale = gr.Textbox(label="FX layer id"), gr.Number(label="Intensity x (0-2)", value=1.0)
                set_fx = gr.Button("Set FX intensity")
            with gr.Row():
                offset = gr.Number(label="lipsync_offset_frames", value=0, precision=0)
                set_offset = gr.Button("Set lip-sync offset")
            keys = gr.Textbox(label="Camera keys (JSON list of {f, cam_x, cam_y, cam_z, zoom, roll_deg})", lines=5)
            set_keys = gr.Button("Retime the camera")
            with gr.Row():
                chain = gr.Textbox(label="Secondary chain id")
                stiff, damp, inert = (gr.Number(label="stiffness", value=0.01), gr.Number(label="damping", value=0.05),
                                      gr.Number(label="inertia", value=0.8))
            with gr.Row():
                set_chain = gr.Button("Set chain parameters")
                rebake = gr.Button("Re-bake secondary motion")
            reset = gr.Button("Remove every tweak", variant="stop")

        outs = [status, table, blockers, video, tweaks, keys]

        def refresh(shot_id, message=None):
            checklist = gate3.checks(project_dir, shot_id)
            text = (message + "\n\n" if message else "") + status_text(project_dir, shot_id, 3, gate3.status(project_dir, shot_id))
            proxy = gate3.latest_proxy(project_dir, shot_id)
            tl = gate3._timeline(project_dir, shot_id)
            current = gate3.latest_tweaks(project_dir, shot_id)
            shown = gate3.apply_timeline(tl, current)["camera"]["keys"] if tl else []
            return (text, check_rows(checklist), blockers_text(gate3.blockers(checklist)), str(proxy) if proxy else None,
                    current, json.dumps(shown, indent=1) if shown else "")

        def act(fn):
            def run(shot_id, *args):
                try:
                    return (*refresh(shot_id, fn(shot_id, *args)), "")
                except UserError as exc:
                    return (*refresh(shot_id, f"❌ {exc}"), gr.update())
                except json.JSONDecodeError as exc:
                    return (*refresh(shot_id, f"❌ the camera keys are not valid JSON: {exc}"), gr.update())
            return run

        acted = outs + [note]

        def tweak(label, shot_id, note_text, **changes):
            gate3.set_tweaks(project_dir, shot_id, note=note_text, **changes)
            return f"✔ {label}"

        shot.change(lambda s: refresh(s), [shot], outs)
        approve.click(act(lambda s, n: (gate3.approve(project_dir, s, n), f"✅ Gate 3 approved for {s}")[1]), [shot, note], acted)
        make_proxy.click(act(lambda s, k, n: f"✔ {Path(gate3.make_proxy(project_dir, s, k, n)['folder']).name} made"), [shot, source, note], acted)
        set_z.click(act(lambda s, t, v, n: tweak("z-index set", s, n, z_index={t: int(v or 0)})), [shot, track, z, note], acted)
        set_blur.click(act(lambda s, b, n: tweak("shadow blur set", s, n, shadow_blur_radius=float(b or 0))), [shot, blur, note], acted)
        set_fx.click(act(lambda s, l, v, n: tweak("FX intensity set", s, n, fx_intensity={l: float(v if v is not None else 1)})),
                     [shot, fx_layer, fx_scale, note], acted)
        set_offset.click(act(lambda s, o, n: tweak("lip-sync offset set", s, n, lipsync_offset_frames=int(o or 0))), [shot, offset, note], acted)
        set_keys.click(act(lambda s, k, n: tweak("camera retimed", s, n, camera_keys=json.loads(k))), [shot, keys, note], acted)
        set_chain.click(act(lambda s, c, a, b, d, n: tweak("chain parameters set", s, n, secondary={c: {
            "stiffness": float(a), "damping": float(b), "inertia": float(d)}})), [shot, chain, stiff, damp, inert, note], acted)
        rebake.click(act(lambda s, n: f"✔ {Path(gate3.rebake_secondary(project_dir, s, n)['folder']).name}"), [shot, note], acted)
        reset.click(act(lambda s, n: (gate3.set_tweaks(project_dir, s, n, **{k: None for k in gate3.latest_tweaks(project_dir, s)}), "✔ every tweak removed")[1]),
                    [shot, note], acted)
    return refresh, outs


def build_tabs(project_dir: Path, app: gr.Blocks) -> None:
    """Add the Gate 1-3 tabs to the Blocks being built (`app`), and fill them when the page loads."""
    project_dir = Path(project_dir)
    ids = selected_ids(project_dir)
    if not ids:
        with gr.Tab("Gates 1-3"):
            gr.Markdown("No shot is going on yet: approve or override shots at Gate 0 first.")
        return
    for tab in (_tab_gate1, _tab_gate2, _tab_gate3):
        refresh, outs = tab(project_dir, ids)
        app.load(lambda r=refresh: r(ids[0]), None, outs)
