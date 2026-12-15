"""Rendering (Layer 3b and Layer 4 pieces that exist so far). Spec: wiki concepts/layer-4-composite-and-encode."""


def register(sub) -> None:
    from layered_engine.render import articulated, camera, encode, fx_runner, phase4, static_shift, three_runner

    static_shift.add_cli(sub)
    camera.add_cli(sub)
    articulated.add_cli(sub)
    three_runner.add_cli(sub)
    fx_runner.add_cli(sub)
    encode.add_cli(sub)
    phase4.add_cli(sub)
