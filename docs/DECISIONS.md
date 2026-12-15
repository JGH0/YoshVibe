# YoshVibe Architecture Decisions

This file records the current decisions so implementation does not accidentally re-open settled questions.

| Topic | Decision |
|---|---|
| Product name | YoshVibe |
| CLI name | `yvibe` |
| Interface | Terminal-first |
| Agent roles | Conductor, Manager, Worker |
| Human interface | Conductor only |
| Dispatch authority | Conductor only |
| Context ownership | Conductor exclusively |
| Manager access | Curated context only; no independent tools or repository access |
| Worker access in v1 | Literal, materialised context only; no general repository access |
| Plan count | Manager chooses zero, one, or multiple based on genuinely viable approaches |
| Human approval | Mandatory for every initial executable plan and every materially revised plan |
| Plan approval scope | Bound to a specific plan ID and version |
| Worker execution | Sequential in v1 |
| Verification | Deterministic checks first; Manager judgment when needed |
| Session history | Append-only event log plus summary and structured state |
| Project state | Per-project `.yvibe/` directory |
| Git defaults | Sessions/cache ignored; config and skills shareable by default |

## Deferred decisions

These are deliberately not required to begin the first implementation:
- Parallel Workers and conflict isolation (worktrees/locks).
- Worker read-only scoped repository tools.
- Advanced skill discovery and lifecycle.
- Dynamic model routing beyond configured model hints.
- Sophisticated token-budget optimisation.

## Recommended v1 defaults

- One configured default Conductor model and optional fallback.
- One configured Manager model.
- One or more configured Worker models.
- Sequential Worker execution.
- Literal context materialisation.
- JSON Schema validation at every agent boundary.
- Append-only JSONL event log.
- Explicit approval record before dispatch.
- Deterministic checks before model-based verification.
