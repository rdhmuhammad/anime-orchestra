"""Layer 3 — motion extraction, secondary motion and sprite-swap tracks. Spec: wiki concepts/layer-3a-motion-extraction."""


def register(sub) -> None:
    from layered_engine.motion import face_hand, pose, secondary

    pose.add_cli(sub)
    secondary.add_cli(sub)
    face_hand.add_cli(sub)
