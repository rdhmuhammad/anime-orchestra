---
code: TASK-001
title: Set up the Python project and tooling
status: done
priority: P0
phase: phase-0
depends: []
docs: [concepts/tool-stack, decisions/free-local-only-stack, concepts/hardware-target]
files: [pyproject.toml, layered_engine/__init__.py, layered_engine/cli.py, tests/]
created: 2026-12-14
updated: 2026-12-14
---

# TASK-001 · Set up the Python project and tooling

**Summary**: Create the `layered_engine` Python package with a uv-managed Python 3.13 environment, pytest, and a `lve` command-line entry point.

## Acceptance Criteria
- [x] `uv sync` creates `.venv` on Python 3.13 with numpy, opencv-python-headless, scenedetect, pytest
- [x] `lve --help` (or `python -m layered_engine --help`) lists the commands
- [x] `pytest` runs and passes
- [x] Every dependency is MIT / BSD / Apache-2.0 (checked and noted in pyproject comments)

## Flow
1. Read the linked docs: [[concepts/tool-stack]], [[decisions/free-local-only-stack]], [[concepts/hardware-target]].
2. Create `pyproject.toml` (hatchling), package skeleton, `cli.py` with argparse subcommands.
3. Pin Python 3.13 (MediaPipe and other wheels lag behind 3.14).
4. Add a smoke test.

## Log
- 2026-12-14: Created from [[sources/layered-ai-video-engine-report-v3]].
- 2026-12-14: Implemented. uv venv on Python 3.13.x; `lve --help` lists workspace/project/synth/intake; pytest green. Transitive deps from scenedetect 0.7.4: click (BSD-3), tqdm (MPL-2.0 + MIT), platformdirs (MIT), and the non-headless opencv-python wheel.
- 2026-12-14: in-progress → done. pytest: 22 passed (tests/test_cli.py, test_workspace.py, test_synth_and_normalize.py)
