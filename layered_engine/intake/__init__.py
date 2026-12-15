"""Layer 0 — video intake. Spec: wiki concepts/layer-0-video-intake."""


def register(sub) -> None:
    from layered_engine.intake import normalize

    intake = sub.add_parser("intake", help="Layer 0: normalize, detect shots, check camera, plan chunks")
    steps = intake.add_subparsers(dest="intake_command", metavar="<step>", required=True)
    from layered_engine.intake import camera_check, chunks, holds, movers, pipeline, shots, storyboard

    for module in (normalize, shots, camera_check, movers, holds, storyboard, chunks, pipeline):
        module.add_cli(steps)
