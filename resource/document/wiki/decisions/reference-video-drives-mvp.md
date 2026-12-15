# Decision: The reference video drives the MVP

**Summary**: A user-supplied reference video (anime, live-action or key animation) supplies both the storyboard frames (the look) and the motion; Layer 1 no longer starts from a text prompt alone.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(0), §(a), §(i.4)
**Last updated**: 2026-12-14

---

## Context

In v1/v2 Layer 1 generated a first frame from a prompt and motion came from a separate clip.

## Decision

Add Layer 0 intake ([[concepts/layer-0-video-intake]]): the video is normalized, cut into shots, and each shot's storyboard frame feeds Layer 1, while the same video feeds Layer 3a as the motion source.

## Alternatives rejected

- Prompt-only first frames — weaker control, more generation on a CPU laptop.

## Consequences

- Most images come from the video itself; image generation is only for stylizing live-action, colouring key animation and drawing sheets.
- Three input paths with different strengths ([[concepts/input-paths]]).

## Related pages

- [[concepts/layer-0-video-intake]]
- [[concepts/input-paths]]
- [[concepts/pipeline-overview]]
