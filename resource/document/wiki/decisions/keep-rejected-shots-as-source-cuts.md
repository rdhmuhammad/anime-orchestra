# Decision: Keep rejected shots as plain source cuts

**Summary**: Shots the intake rejects stay in the final edit as untouched source footage, so the video keeps its length, timing and audio sync; only accepted shots are transformed.
**Sources**: `raw/concepts/layered_ai_video_engine_report_v3.md` §(g); user answer 2026-12-14 (TASK-013)
**Last updated**: 2026-12-14

---

## Context
Intake rejects shots with fast pans, heavy zoom/rotation or a moving background ([[decisions/reject-heavy-camera-and-moving-backgrounds]]). The edit still has to play as one film (open question 4).

## Decision
`project.json` setting `rejected_shots: "keep_source"` (the default). Rejected shots remain in `shots.json` with `status: rejected`, are not queued as chunks, and Layer 4 joins the original frames of those shots, resampled to project fps, between the rendered chunks. `skip` stays possible as a setting, but is not the default.

## Alternatives rejected
- Dropping rejected shots: output becomes shorter and the source audio no longer lines up.

## Consequences
- Layer 4 ([[concepts/layer-4-composite-and-encode]]) needs a "pass-through source shot" path; the style jump at a cut is acceptable (it is already a cut).
- The Gate 0 table shows what will pass through unchanged.

## Related pages

- [[concepts/open-questions]]
- [[concepts/layer-4-composite-and-encode]]
- [[patterns/intake/chunk-planner]]
- [[decisions/reject-heavy-camera-and-moving-backgrounds]]
