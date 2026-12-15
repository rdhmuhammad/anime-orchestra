# Decision: The LLM orchestrates; local tools make pixels

**Summary**: The agentic LLM plans, reviews JSON summaries and thumbnails, writes contracts and drives local tools, but never generates raster images and never reads frames one by one.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(d) Orchestrator, §(i.6), §(j.3)
**Last updated**: 2026-12-14

---

## Context

Claude cannot create raster images, and reading every frame would blow up context.

## Decision

Local tools produce all pixels. Each layer writes a compact JSON summary; the LLM reads `shots.json`, small storyboard thumbnails and summaries, so its context scales with shots, not frames.

## Alternatives rejected

- LLM as image generator — impossible.
- LLM reviewing raw frames — context explodes.

## Consequences

- Every layer must emit a machine-readable summary small enough for the LLM.
- Thumbnails are generated for gates and review.

## Related pages

- [[concepts/pipeline-overview]]
- [[decisions/chunk-by-shots]]
- [[decisions/free-local-only-stack]]
