"""Layer 1 — look lock. Spec: wiki concepts/layer-1-look-lock."""


def register(sub) -> None:
    from layered_engine.look import stylize

    stylize.add_cli(sub)
