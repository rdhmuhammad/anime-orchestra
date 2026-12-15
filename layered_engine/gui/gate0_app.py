"""Gate 0 review screen (Gradio, localhost only). All state lives in the project files; see gates/gate0.py.

Spec: wiki concepts/approval-gates, decisions/gradio-gate-gui.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # local tool: no usage analytics

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from layered_engine import contracts, overlays  # noqa: E402
from layered_engine.errors import UserError  # noqa: E402
from layered_engine.gates import gate0  # noqa: E402
from layered_engine.gui import gates_app  # noqa: E402
from layered_engine.intake.shots import SHOTS_NAME, read_shots  # noqa: E402
from layered_engine.project import load_project  # noqa: E402

MASK_HEADERS = ["id", "x %", "y %", "width %", "height %", "frames", "label"]
TABLE_HEADERS = ["shot", "frames", "status", "camera", "pan %", "bg moving %", "holds", "big mover", "storyboard",
                 "reason / note"]
PREVIEW_WIDTH = 640


def _rgb(img: np.ndarray, width: int = PREVIEW_WIDTH) -> np.ndarray:
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def display_size(project_dir: Path) -> tuple[int, int]:
    """Size of the preview image the browser shows (what click positions refer to)."""
    p = load_project(project_dir)["proxy"]
    w = min(p["width"], PREVIEW_WIDTH)
    return w, round(p["height"] * w / p["width"])


def proxy_frame(project_dir: Path, f: int, masks: bool = True) -> np.ndarray | None:
    """Proxy frame `f` for the preview, with the active overlay masks shaded red."""
    proj = load_project(project_dir)
    cap = cv2.VideoCapture(str(project_dir / proj["proxy"]["file"]))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok:
            return None
        if masks:
            img = overlays.draw(img, proj.get("overlay_masks") or [], int(f))
            img = draw_movers(img, project_dir, int(f))
        return _rgb(img)
    finally:
        cap.release()


def mover_text(shot: dict) -> str:
    return ", ".join(f"f{m['start_f']}–{m['end_f']} ({m['peak_area_pct']:.0f}%)" for m in shot.get("big_movers") or []) or "—"


def table_rows(doc: dict) -> list[list]:
    rows = []
    for s in doc["shots"]:
        cam = s.get("camera", {})
        status = s["status"] + (" (override)" if s.get("override") else "")
        sb = (s.get("storyboard") or [{}])[0]
        sb_text = f"f{sb['f']}" + (" (picked)" if sb.get("chosen_by") == "user" else "") if sb else "—"
        rows.append([s["id"], f"{s['start_f']}–{s['end_f']}", status, cam.get("move", "?"),
                     f"{max(cam.get('pan_pct', [0, 0])):.1f}", f"{s.get('bg_residual_pct', 0):.1f}",
                     s.get("holds", "?"), mover_text(s), sb_text, s.get("override_note") or s.get("reason", "")])
    return rows


def draw_movers(img: np.ndarray, project_dir: Path, f: int) -> np.ndarray:
    """Outline the big mover(s) on frame `f` (nearest stored path point, within one path step)."""
    h, w = img.shape[:2]
    for shot in read_shots(project_dir)["shots"]:
        for m in shot.get("big_movers") or []:
            if not m["start_f"] <= f <= m["end_f"]:
                continue
            p = min(m["path"], key=lambda q: abs(q["f"] - f))
            x0, y0 = int(p["x"] * w), int(p["y"] * h)
            cv2.rectangle(img, (x0, y0), (x0 + int(p["w"] * w), y0 + int(p["h"] * h)), (0, 200, 0), 2)
            cv2.putText(img, m["id"], (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
    return img


def mask_rows(project_dir: Path) -> list[list]:
    rows = []
    for m in load_project(project_dir).get("overlay_masks") or []:
        frames = "all frames" if m["frames"] is None else f"{m['frames'][0]}–{m['frames'][1]}"
        rows.append([m["id"], *(f"{m[k] * 100:.1f}" for k in ("x", "y", "w", "h")), frames, m["label"]])
    return rows


def plan_markdown(project_dir: Path) -> str:
    doc = read_shots(project_dir)
    queue = gate0.read_queue(project_dir)
    sel = sum(1 for s in doc["shots"] if contracts.selected(s))
    lines = [f"**{len(doc['shots'])} shots** — {sel} going on, {len(doc['shots']) - sel} rejected · "
             f"{doc['frames']} frames @ {doc['fps']} fps · {len(doc.get('flashes', []))} flash(es) ignored",
             "", "**Chunk plan** (budget {max_frames} frames / {max_shots} shots):".format(**queue["budget"])]
    lines += [f"- `{c['id']}` {c['frames']} frames, {c['status']}: {', '.join(c['shots'])}" for c in queue["chunks"]]
    if not queue["chunks"]:
        lines.append("- _no shot accepted — override a rejection to continue_")
    approval = gate0.latest_approval(project_dir)
    if gate0.is_approved(project_dir):
        lines += ["", f"✅ **Approved** {approval['time']}" + (f" — {approval['note']}" if approval.get("note") else "")]
    elif approval:
        lines += ["", "⚠️ Changed since the last approval — approve again."]
    else:
        lines += ["", "⏳ Not approved yet."]
    return "\n".join(lines)


def shot_details(project_dir: Path, shot_id: str):
    """Info markdown, storyboard image, slider update, preview image for one shot."""
    doc = read_shots(project_dir)
    shot = next(s for s in doc["shots"] if s["id"] == shot_id)
    cam = shot.get("camera", {})
    info = [f"### {shot_id} · frames {shot['start_f']}–{shot['end_f']} · {shot['status']}"
            + (" (overridden)" if shot.get("override") else ""),
            f"Camera **{cam.get('move')}** · pan {cam.get('pan_pct')} % · zoom {cam.get('scale_pct')} % · "
            f"rotation {cam.get('rot_deg')}° · background moving {shot.get('bg_residual_pct')} % · holds {shot.get('holds')}"]
    if shot.get("reason"):
        info.append(f"**Rejected because:** {shot['reason']}")
    for m in shot.get("big_movers") or []:
        info.append(f"**Big mover {m['id']}:** frames {m['start_f']}–{m['end_f']}, up to {m['peak_area_pct']} % of the "
                    f"frame, travels {m['travel_pct']} % — outlined green on the preview. Candidate for a 3D prop "
                    "(vehicle, box, trolley); the shot is not rejected for it.")
    sb = (shot.get("storyboard") or [None])[0]
    sb_img = _rgb(cv2.imread(str(project_dir / sb["file"]))) if sb else None
    value = sb["f"] if sb else shot["start_f"]
    slider = gr.Slider(minimum=shot["start_f"], maximum=max(shot["end_f"], shot["start_f"] + 1), value=value,
                       step=1, interactive=contracts.selected(shot))
    return "\n\n".join(info), sb_img, slider, proxy_frame(project_dir, value)


def build_app(project_dir: str | Path) -> gr.Blocks:
    project_dir = Path(project_dir)
    if not (project_dir / SHOTS_NAME).is_file() or not (project_dir / "intake" / "queue.json").is_file():
        raise UserError(f"no intake results in {project_dir} — run `lve intake run {project_dir}` first")
    name = load_project(project_dir)["name"]
    first = read_shots(project_dir)["shots"][0]["id"]

    def everything(shot_id: str, message: str | None = None):
        """All screen outputs for the current files. `message` None leaves the status line alone."""
        doc = read_shots(project_dir)
        ids = [s["id"] for s in doc["shots"]]
        if shot_id not in ids:               # the shot was merged away or the screen is stale
            shot_id = ids[0]
        info, sb_img, slider, preview = shot_details(project_dir, shot_id)
        rows = mask_rows(project_dir)
        return (gr.update() if message is None else message, plan_markdown(project_dir), table_rows(doc), info,
                sb_img, slider, preview, rows, gr.update(choices=[r[0] for r in rows], value=None),
                gr.update(choices=ids, value=shot_id))

    def guarded(action):
        """Run a Gate 0 action. It returns a message, or (message, shot id to show next)."""
        def run(shot_id, *args):
            try:
                out = action(shot_id, *args) or ""
            except UserError as exc:
                return (*everything(shot_id, f"❌ {exc}"), gr.update())  # keep the note so it can be retried
            msg, focus = out if isinstance(out, tuple) else (out, shot_id)
            return (*everything(focus, msg), "")  # a note belongs to one action: clear it
        return run

    with gr.Blocks(title=f"Gates · {name}") as app:
        gr.Markdown(f"# Approval gates · `{name}`\nGate 0 checks the intake; Gates 1-3 check each shot's first frame, "
                    "cutouts and plate, and motion preview, in that order. Every action is logged to `history.jsonl`; "
                    "approved files are never overwritten.")
        with gr.Tabs():
            with gr.Tab("Gate 0 · intake"):
                status = gr.Markdown()
                plan = gr.Markdown()
                table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, wrap=True)
                with gr.Row():
                    shot_dd = gr.Dropdown([s["id"] for s in read_shots(project_dir)["shots"]], value=first, label="Shot")
                    note = gr.Textbox(label="Note (saved with the next action)", placeholder="why you made this change")
                info = gr.Markdown()
                with gr.Row():
                    with gr.Column():
                        sb_img = gr.Image(label="Current storyboard frame (full resolution)", interactive=False)
                    with gr.Column():
                        preview = gr.Image(label="Preview frame (analysis proxy)", interactive=False)
                        frame = gr.Slider(label="Frame", step=1)
                        use_frame = gr.Button("Use this frame as the storyboard frame")
                with gr.Row():
                    override = gr.Button("Override rejection", variant="stop")
                    undo = gr.Button("Undo override")
                with gr.Accordion("Overlay masks (logos, captions burned into the picture)", open=False):
                    gr.Markdown("Masked areas are ignored by the camera check. Click **two opposite corners** on the preview "
                                "frame above, or type the numbers (percent of the frame). Leave the frame range empty if the "
                                "overlay is there the whole clip; a logo that moves needs one mask per position.")
                    mask_table = gr.Dataframe(headers=MASK_HEADERS, interactive=False)
                    with gr.Row():
                        mx, my = gr.Number(label="x %", value=0), gr.Number(label="y %", value=88)
                        mw, mh = gr.Number(label="width %", value=20), gr.Number(label="height %", value=10)
                    with gr.Row():
                        mf0, mf1 = gr.Number(label="from frame (optional)", precision=0), gr.Number(label="to frame", precision=0)
                        mlabel = gr.Textbox(label="Label", placeholder="e.g. TikTok logo")
                    add_mask = gr.Button("Add mask and re-check the shots")
                    with gr.Row():
                        mask_dd = gr.Dropdown([], label="Existing mask")
                        remove_mask = gr.Button("Remove mask and re-check")
                with gr.Accordion("Cuts (move, split, merge)", open=False):
                    gr.Markdown("Scrub the **Frame** slider to the right frame (it fills the box below), then: *Move* puts the "
                                "cut in front of the selected shot there, *Split* starts a new shot at that frame, *Merge* "
                                "removes the cut in front of the selected shot. Only the shots that change are re-analysed; "
                                "the approval is cleared.")
                    cut_frame = gr.Number(label="Frame for the edit", precision=0)
                    with gr.Row():
                        move_cut = gr.Button("Move this shot's start cut to the frame")
                        split = gr.Button("Split this shot: new shot starts at the frame")
                        merge = gr.Button("Merge this shot into the previous one")
                with gr.Accordion("Chunk budget", open=False):
                    with gr.Row():
                        max_frames = gr.Number(label="Max frames per chunk", precision=0)
                        max_shots = gr.Number(label="Max shots per chunk", precision=0)
                        replan = gr.Button("Re-plan chunks")
                approve = gr.Button("Approve Gate 0", variant="primary")

                outputs = [status, plan, table, info, sb_img, frame, preview, mask_table, mask_dd, shot_dd]
                corner = gr.State(None)
                acted = outputs + [note]

                def load(shot_id):
                    budget = load_project(project_dir)["chunk_budget"]
                    return (*everything(shot_id), budget["max_frames"], budget["max_shots"])

                app.load(load, [shot_dd], outputs + [max_frames, max_shots])
                shot_dd.change(lambda s: everything(s), [shot_dd], outputs)
                frame.release(lambda f: (proxy_frame(project_dir, f), int(f)), [frame], [preview, cut_frame])
                cut_frame.submit(lambda f: proxy_frame(project_dir, int(f or 0)), [cut_frame], [preview])
                use_frame.click(guarded(lambda s, f, n: (gate0.set_storyboard_frame(project_dir, s, int(f), n),
                                                         f"✔ {s}: storyboard frame set to {int(f)}")[1]),
                                [shot_dd, frame, note], acted)
                override.click(guarded(lambda s, n: "⚠️ " + gate0.override_rejection(project_dir, s, n)),
                               [shot_dd, note], acted)
                undo.click(guarded(lambda s, n: (gate0.undo_override(project_dir, s, n), f"✔ {s}: override removed")[1]),
                           [shot_dd, note], acted)
                replan.click(guarded(lambda s, mf, ms, n: (gate0.set_chunk_budget(project_dir, int(mf), int(ms), n),
                                                           "✔ Chunks re-planned")[1]),
                             [shot_dd, max_frames, max_shots, note], acted)
                def _edit_message(verb: str, res: dict) -> str:
                    text = f"✔ {verb}. Re-analysed {', '.join(res['affected'])}."
                    if res["changed"]:
                        text += " Status changes: " + ", ".join(f"{k} {v}" for k, v in res["changed"].items()) + "."
                    if res["picks_dropped"]:
                        text += f" The frame you picked for {', '.join(res['picks_dropped'])} is no longer inside it: re-picked."
                    return text + " Approve again."

                def do_move(shot_id, f, n):
                    res = gate0.move_cut(project_dir, shot_id, int(f if f is not None else -1), n)
                    return _edit_message(f"Cut in front of {shot_id} moved to frame {int(f)}", res), shot_id

                def do_split(shot_id, f, n):
                    res = gate0.split_shot(project_dir, shot_id, int(f if f is not None else -1), n)
                    return _edit_message(f"{shot_id} split: {res['new_shot']} starts at frame {int(f)}", res), shot_id

                def do_merge(shot_id, n):
                    res = gate0.merge_shots(project_dir, shot_id, n)
                    return _edit_message(f"{shot_id} merged into {res['merged_into']}", res), res["merged_into"]

                move_cut.click(guarded(do_move), [shot_dd, cut_frame, note], acted)
                split.click(guarded(do_split), [shot_dd, cut_frame, note], acted)
                merge.click(guarded(do_merge), [shot_dd, note], acted)

                def percent_rect(a, b):
                    """Two clicked points (pixels of the preview) -> x, y, w, h in percent of the frame."""
                    pw, ph = display_size(project_dir)
                    x0, x1 = sorted((a[0], b[0]))
                    y0, y1 = sorted((a[1], b[1]))
                    return [round(100 * v, 1) for v in (x0 / pw, y0 / ph, max(x1 - x0, 1) / pw, max(y1 - y0, 1) / ph)]

                def pick_corner(first, evt: gr.SelectData):
                    point = list(evt.index)
                    if first is None:
                        return point, "Mask: first corner set, now click the opposite corner.", *[gr.update()] * 4
                    return None, "Mask: rectangle filled in below, add a label and press *Add mask*.", *percent_rect(first, point)

                preview.select(pick_corner, [corner], [corner, status, mx, my, mw, mh])

                def new_mask(shot_id, x, y, w, h, f0, f1, label, n):
                    frames = [int(f0), int(f1)] if f0 is not None and f1 is not None else None
                    res = gate0.add_overlay_mask(project_dir, (x or 0) / 100, (y or 0) / 100, (w or 0) / 100, (h or 0) / 100,
                                                 frames, label or "", n)
                    return f"✔ {res['mask']['id']} added. " + _changes(res["changed"])

                def _changes(changed):
                    return ("Status changes: " + ", ".join(f"{k} {v}" for k, v in changed.items())) if changed else \
                        "No shot changed status. Approve again."

                add_mask.click(guarded(new_mask), [shot_dd, mx, my, mw, mh, mf0, mf1, mlabel, note], acted)
                remove_mask.click(guarded(lambda s, mid, n: (lambda r: f"✔ {mid} removed. " + _changes(r["changed"]))(
                    gate0.remove_overlay_mask(project_dir, mid or "", n))), [shot_dd, mask_dd, note], acted)
                approve.click(guarded(lambda s, n: (gate0.approve(project_dir, n),
                                                    "✅ Gate 0 approved — the first chunk is ready for Layer 1")[1]),
                              [shot_dd, note], acted)
            gates_app.build_tabs(project_dir, app)
    return app


def launch(project_dir: Path, port: int, open_browser: bool) -> None:
    build_app(project_dir).launch(server_name="127.0.0.1", server_port=port, inbrowser=open_browser,
                                  allowed_paths=[str(Path(project_dir).resolve())])   # the proxy videos are served from the project
