# Layered AI Video & Animation Engine

A reference video goes in; the engine locks the look once per shot, cuts it into assets, and renders motion
deterministically — free, local, CPU-only (target: ThinkPad E14).

- **Specs & decisions:** `resource/document/wiki/index.md` (LLM Wiki — start at `concepts/pipeline-overview`).
- **Work:** `resource/document/wiki/tasks/backlog.md`.

## Setup

```powershell
uv sync                      # Python 3.13 venv with the engine + pytest
uv run lve --help
uv run pytest
```

FFmpeg and ffprobe must be on PATH.

**Windows, deep folders:** `onnxruntime` (used by the cutout step) fails to load from a very long environment path
("The filename or extension is too long"). Put the environment somewhere short, e.g.
`$env:UV_PROJECT_ENVIRONMENT = "$HOME\.venvs\lve"` before `uv sync` / `uv run`.

## Phase 0 workflow

```powershell
uv run lve workspace init ~/AnimeEngine          # once
uv run lve project new clip.mp4 --name my-scene
uv run lve intake run 2026-12-14_my-scene         # normalize, shots, camera check, holds, storyboards, chunks
uv run lve gui 2026-12-14_my-scene                # Gate 0 review at http://127.0.0.1:7860
```

## Phase 1 workflow (cutouts and clean plate)

```powershell
uv run lve cutout 2026-12-14_my-scene shot_001                       # one straight-alpha RGBA PNG per character
uv run lve cutout 2026-12-14_my-scene shot_001 --box 580 370 150 245  # cut the figure inside a box the model missed
uv run lve plate 2026-12-14_my-scene shot_001                         # fill the background behind the cutouts and logos
uv run lve plate 2026-12-14_my-scene shot_001 --only char_01          # remove only some characters
uv run lve manifest 2026-12-14_my-scene shot_001 --only char_01       # layers_manifest.json: plate + cutouts, validated
uv run lve shift-test 2026-12-14_my-scene shot_001                    # Phase 1 done test: shift +-100 px, check halo/leftover
```

Default model: BiRefNet lite (about 224 MB, downloaded once from the rembg GitHub release into `<workspace>/models/`;
about 16 s per frame on CPU). `--model anime` (`isnet-anime`, 176 MB, 2.5 s) only handles crisp cel-style drawings.
Output goes to `shots/shot_001/layers/v001/` (a redo writes `v002`, never over an earlier version).

The plate (`shots/shot_001/layers/plate_v001/bg_plate.png`) uses LaMa as an ONNX file (208 MB, Apache-2.0), downloaded once from
Hugging Face into `<workspace>/models/lama/` and checksum-verified; about 8 s per hole group on CPU.

## Querying the code (Graphify)

[Graphify](https://github.com/Graphify-Labs/graphify) (Apache-2.0) turns the code into a graph of files, functions and calls
that can be asked who calls what, instead of grepping. It is installed as its own tool, not into the project environment,
and used offline: code is parsed locally (tree-sitter), nothing is sent anywhere.

```powershell
uv tool install graphifyy                         # once (needs Python 3.11.5+); gives `graphify`
$env:GRAPHIFY_BACKEND = "none"                    # no LLM backend can be used, even by mistake
graphify extract . --code-only                    # build graphify-out/graph.json (about 700 nodes, a few seconds)
graphify cluster-only .                           # communities + GRAPH_REPORT.md + graph.html
graphify update .                                 # refresh after code changes (no LLM)
graphify explain "make_plate"                     # a function, its callers and callees with file:line
graphify affected "append_event"                  # what breaks if this changes
graphify path "run_shift_test" "build_manifest"   # how two things connect
graphify god-nodes                                # the most connected hubs
graphify query "how is the clean plate made"      # broad traversal (noisy: raise or narrow with --budget)
```

`--code-only` skips the wiki pages: documents are sent to an LLM provider, so they are left out on purpose. Each query is
appended to `~/.cache/graphify-queries.log` on this machine (set `GRAPHIFY_QUERY_LOG_DISABLE=1` to stop that).
`graphify-out/` is git-ignored.

**Claude Code hook (installed 2026-12-15, project scope).** `graphify claude install` added a `## graphify` section to
`CLAUDE.md` and PreToolUse hooks to `.claude/settings.json`: before Claude greps or reads source, a reminder points it at
`graphify query/explain/path` first and asks it to run `graphify update .` after code changes. It only nudges (exit 0);
strict mode, which can deny a read, is off (`GRAPHIFY_HOOK_STRICT=1` would turn it on). To remove everything:
`graphify claude uninstall`. The hook calls `graphify.EXE` from `~/.local/bin`, so it needs `uv tool install graphifyy` on
each machine.

