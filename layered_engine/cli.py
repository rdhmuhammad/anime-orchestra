"""`lve` command line. Each subcommand is registered by the module that implements it."""

from __future__ import annotations

import argparse
import sys

from layered_engine import __version__
from layered_engine.errors import UserError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lve", description="Layered AI video & animation engine")
    parser.add_argument("--version", action="version", version=f"lve {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    from layered_engine import gui, intake, layers, library, look, motion, project, render, workspace
    from layered_engine.testing import synth

    for module in (workspace, project, synth, intake, look, layers, library, motion, render, gui):
        module.register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252: keep "—" and "°" readable
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

