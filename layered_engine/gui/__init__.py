"""Local web GUIs for the approval gates (Gradio)."""


def register(sub) -> None:
    p = sub.add_parser("gui", help="Open the gate review screen for a project (localhost)")
    p.add_argument("project")
    p.add_argument("--port", type=int, default=None, help="default: gui_port from the workspace config (7860)")
    p.add_argument("--no-browser", action="store_true")

    def run(args):
        from layered_engine import workspace
        from layered_engine.gui.gate0_app import launch
        from layered_engine.project import resolve_project

        port = args.port
        if port is None:
            try:
                port = workspace.load_config(workspace.resolve_workspace())["gui_port"]
            except Exception:
                port = workspace.DEFAULT_CONFIG["gui_port"]
        launch(resolve_project(args.project), port, not args.no_browser)

    p.set_defaults(func=run)
