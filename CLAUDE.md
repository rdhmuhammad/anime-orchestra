# Project Instructions

<!-- llm-wiki:start -->
## LLM Wiki — project knowledge & tasks

Knowledge lives in an LLM Wiki (Karpathy pattern) at `resource/document/`. Skill: `llm-wiki`.

- `resource/document/raw/` — source documents. **Immutable: never edit.**
- `resource/document/wiki/index.md` — read this first to find pages. `resource/document/wiki/log.md` — append-only change log.
- `resource/document/wiki/sources|concepts|decisions|patterns/<module>/` — agent-maintained pages
  (`# Title`, `**Summary**:`, `**Sources**:`, `**Last updated**:`, `---`, body, `## Related pages`).
- `resource/document/wiki/tasks/task-NNN-*.md` — tasks; `docs:` names the wiki pages each task implements.
  `resource/document/wiki/tasks/backlog.md` and the `## Tasks` blocks on pages are generated — don't hand-edit them.

Rules:
1. Before designing or coding, read `index.md`, then the pages (and the task's `docs:`) that cover the work.
2. Every wiki change updates `index.md` and appends to `log.md`. Names lowercase-hyphenated; links path-qualified
   (`[[concepts/x]]`); no broken links.
3. When work changes the design (a tuned threshold, a new field, a rejected approach), update the wiki page too.
4. Task status only through the script, with evidence for `done`:
   `python "$HOME/.claude/skills/llm-wiki/scripts/backlog.py" --root resource/document set TASK-001 in-progress|done|blocked --note "..."`
   Other commands: `new`, `next`, `list`, `show`, `sync`.
5. Lint after wiki edits and fix every error: `python "$HOME/.claude/skills/llm-wiki/scripts/lint_wiki.py" --root resource/document`
<!-- llm-wiki:end -->

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
