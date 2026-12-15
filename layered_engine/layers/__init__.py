"""Layer 2 — cutouts, clean plate and rig parts. Spec: wiki concepts/layer-2-cutouts-and-clean-plate."""


def register(sub) -> None:
    from layered_engine.layers import clean_plate, cutout, depth_planes, manifest, pan_plate, parts

    cutout.add_cli(sub)
    pan_plate.add_cli(sub)
    depth_planes.add_cli(sub)
    clean_plate.add_cli(sub)
    manifest.add_cli(sub)
    parts.add_cli(sub)
