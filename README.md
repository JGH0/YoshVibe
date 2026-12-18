# YoshVibe (yvibe)

YoshVibe is a terminal-first, hierarchical multi-agent development framework. It separates context ownership, planning, and implementation so that each model receives only the information and authority it needs.

## Core model

- **Conductor** — the sole human interface, coordinator, tool operator, and owner of all context.
- **Manager** — a strong planning and reasoning model. It receives curated context from the Conductor and proposes one or more viable plans.
- **Workers** — implementation models that execute narrowly scoped tasks assigned by the Conductor.
- **Human** — approves every executable high-level plan and resolves questions of intent, permission, or otherwise unresolvable ambiguity.

The Conductor is the single source of truth for conversation history, project context, system instructions, session state, tool results, and agent communications. The Manager and Workers never independently search the repository or retrieve context.

## Non-negotiable workflow

1. The user submits a task to the Conductor.
2. The Conductor gathers and packages relevant context.
3. The Manager returns zero, one, or multiple viable plans.
4. The Conductor presents the plans to the human.
5. The human approves one specific plan version, requests changes, or rejects it.
6. Only after approval does the Conductor execute the plan by dispatching Worker tasks.
7. The Conductor verifies results and handles retries/escalations.
8. A materially revised plan requires a new human approval.
9. The Conductor records the session and reports the outcome.

**No executable plan may run without explicit human approval.** Plan approval does not grant unrelated permissions or override tool/scope restrictions.

## Repository contents

- `src/` — Rust implementation of the contracts, validation, state machines, persistence, context packaging, Manager adapters, provider/model configuration, and Conductor planning workflow.
- `src/chat/` — full-screen chat interface (ratatui) and its background planning engine.
- `src/bin/yvibe.rs` — `yvibe` chat, `yvibe plan`, and `yvibe show` terminal commands.
- `tests/` — contract, state-machine, event-log, context, and Conductor workflow tests.
- `docs/ARCHITECTURE.md` — system architecture and role boundaries.
- `docs/WORKFLOW.md` — task lifecycle, approval, and escalation rules.
- `docs/CONTEXT.md` — context ownership and retrieval rules.
- `docs/DECISIONS.md` — settled decisions and v1 defaults.
- `spec/CONTRACTS.md` — message contracts and field semantics.
- `spec/STATE_MACHINE.md` — session and step state transitions.
- `spec/schemas/` — JSON Schema definitions for machine validation.
- `examples/` — representative message payloads.

## Status and implementation approach

Phases 1–6 are implemented in Rust. Phase 1 provides runtime types mirroring the schemas, two-layer validation (JSON Schema plus semantic rules), an append-only JSONL event log, structured session state, and checked session/step state machines. Phase 2 adds Conductor context packaging, Manager adapters, OpenAI-compatible providers, role-based model chains with fallbacks, and plan approval/change/rejection. Phase 3 adds Worker adapters, literal context materialisation, allow/deny edit-scope enforcement, single-step dispatch, WorkerResult validation, deterministic verification commands, and persistent execution evidence. Phase 4 adds deterministic topological step ordering, sequential execution of ready steps, bounded retries that carry previous failure evidence, and Manager escalation when retries are exhausted. Phase 5 adds evidence-bearing replanning with mandatory reapproval, preservation of valid completed work, pause/resume with pending human questions, and restoration from `summary.md` plus structured state and event-log references. Phase 6 adds per-role/session token and cost tracking, context-package size measurement against a full-repository baseline, prompt-injection trust-boundary defenses and adversarial tests, and audit output for plan approvals/decisions and scope enforcement. Run `cargo test` to exercise all suites.

```sh
# Requires a local Ollama server and the model named above.

# Full-screen chat interface (default when run in a terminal)
cargo run --bin yvibe -- chat --project /path/to/repo

# Resume an existing session
cargo run --bin yvibe -- chat --project /path/to/repo --session <session-id>

# One-shot interactive planning; approving executes ready steps in dependency order
cargo run --bin yvibe -- plan --project /path/to/repo --task "Add a feature"

# Planning only, without dispatching a Worker
cargo run --bin yvibe -- plan --project /path/to/repo --task "Add a feature" --dry-run

# Inspect a stored session (state, usage, context sizes, audit, events)
cargo run --bin yvibe -- show --project /path/to/repo <session-id>

# Plan-decision and scope-enforcement audit output
cargo run --bin yvibe -- audit --project /path/to/repo <session-id>
cargo run --bin yvibe -- audit --project /path/to/repo --json <session-id>
```

Inside the chat, describe the task. When plans arrive, type a plan number to approve one, type feedback to request a revision, or use `/reject <reason>`. `/help` lists all commands; `/new` starts another task and `/quit` exits. The Manager runs on a background thread so the chat stays responsive while the local model is thinking.

## Models and providers

`/models` configures the model chain for each role (Conductor, Manager, Worker). The first model is the primary; later models are fallbacks that are tried when a call fails or returns an unusable plan. Use `/connect` to add OpenRouter, DeepSeek, Google AI (Gemini), a custom OpenAI-compatible endpoint, or another Ollama host.

```text
/models   choose Conductor, Manager, and Worker models, with fallbacks
/connect  add a provider and API key
/cap      set output-token and context-window caps
/compact  compact chat history (keep first 2, last 3 messages)
```

- Provider and model choices are shareable and saved to `.yvibe/config.json`.
- API keys are stored outside the repository in `$XDG_CONFIG_HOME/yvibe/credentials.json` (mode `0600`), or read from the provider's environment variable such as `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, or `GEMINI_API_KEY`.
- The Manager chain is used by both `yvibe chat` and `yvibe plan`.
- Worker chains are tried in order when an approved step is dispatched.
- Conductor models are reserved for future context packaging and coordination features.

## Chat sessions

Each chat session is stored as a separate JSON file in `.yvibe/chats/<session-id>.json`. Sessions can be deleted individually without affecting others. Use `/compaction` to summarize older messages and reduce token usage.

## Right context panel

The chat interface includes a right-side panel showing:
- Chat title and session ID
- Model chains for all three roles
- Token usage by role (input/output tokens, call count, estimated cost)
- Total tokens and cost
- Curated context tokens versus full-repository baseline and savings percentage
- Context window usage percentage with a visual progress bar

`sessions/<id>/summary.md` and `yvibe show` also include usage, context-package sizes, and audit output. `yvibe audit` emits plan approvals/changes/rejections and every allowed or denied scope-enforcement decision with event references.

Approving a plan executes ready steps sequentially in deterministic dependency order (v1). For each step the Conductor materialises only the step's literal context, rejects edits outside the approved allow/deny scope, applies the Worker's structured file changes, and runs the step's deterministic verification command. A step is never marked complete until verification exits 0. Failed attempts are retried up to the step's `max_retries`, with the previous failure and verification evidence included in the next dispatch; exhausted retries or blocked Workers record an Escalation and move the session to `REPLANNING`. From `REPLANNING`, the Manager receives the recorded execution evidence and can propose a revised plan, which still requires explicit human approval; unchanged completed steps are preserved and not re-dispatched. Paused sessions can be resumed, pending human questions block resume until answered, and each session writes `summary.md` alongside structured state and the append-only event log for restoration. Parallel execution, advanced skill loading, and broader Worker tool access are deferred.

## Terminology

- **Plan proposal**: the Manager's unapproved planning result.
- **Approved plan**: one specific plan from a proposal, approved by the human.
- **Plan version**: immutable version of a plan proposal/plan. Approval is tied to its exact identifier and version.
- **Material context**: repository/session information explicitly selected by the Conductor and sent to an agent.
- **Material change**: a change to the goal, approach, step structure, scope, dependencies, or meaningful assumptions that changes what will be executed. Such a change requires reapproval.
