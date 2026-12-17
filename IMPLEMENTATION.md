# YoshVibe Implementation Roadmap

## Phase 1 — contracts and persistence (implemented)

- [x] Define runtime types from `spec/schemas/`.
- [x] Validate every incoming/outgoing agent message.
- [x] Implement append-only session event log.
- [x] Implement session state and stable task/plan/step identifiers.
- [x] Add tests for invalid messages and invalid state transitions.

Module map:

- `src/model.rs` — contract types and semantic rules.
- `src/contract.rs` — embedded JSON Schema validation (draft 2020-12, formats checked).
- `src/event_log.rs` — append-only JSONL event log.
- `src/session.rs` — structured state persistence and deterministic event IDs.
- `src/state.rs` — session and step state machines.
- `src/project.rs` — per-project `.yvibe/` layout.
- `tests/` — schema, semantic, state-machine, and persistence tests.

Known schema gaps still open before Phase 2/3 (from the spec review):

- The Manager cannot formally request additional context; `PlanningResult` has no context-request field.
- `WorkerResult` carries no `attempt` or `session_id`, so it cannot be correlated to a dispatch.
- Verification is a free-text criterion, not a structured deterministic command.
- Dispatches record no resolved-context hash.
- `WorkerResult` reports a free-text diff, not a machine-checkable file-change list.

## Phase 2 — Manager planning, without execution (implemented)

- [x] Implement model adapter for the Manager.
- [x] Implement Conductor context package generation.
- [x] Support zero, one, and multiple proposed plans.
- [x] Validate plan structure, dependency references, and dependency cycles.
- [x] Present proposals in the terminal.
- [x] Implement approve / request changes / reject.
- [x] Persist approval against exact plan ID and version.
- [x] Ensure dry-run mode never dispatches Workers.

Phase 2 modules:

- `src/manager.rs` — model-agnostic `ManagerAdapter` trait, an Ollama
  `/api/chat` adapter (default model `flint-1.1:latest`), an OpenAI-compatible
  `/chat/completions` adapter, and a `ModelRouter` that tries the configured
  primary and fallback models in order. All adapters use schema-guided JSON with
  bounded repair attempts and local re-validation.
- `src/provider.rs` — shareable `.yvibe/config.json` (providers and per-role
  model chains) and user-only API credentials. Provider presets cover OpenRouter,
  DeepSeek, Google AI (Gemini), custom OpenAI-compatible endpoints, and local
  Ollama.
- `src/context.rs` — bounded, deterministic context packages: filtered file
  tree, task-referenced and explicit files, manifests, symlink/escape checks,
  binary skipping, and size budgets.
- `src/conductor.rs` — planning, exact plan/version approval, change requests
  with feedback carried into the next plan request, rejection, and the dry-run
  dispatch guard.
- `src/chat/` — full-screen chat interface and its background engine. The UI
  owns conversation scrollback, a message box, status/spinner, and resume via
  `--session`; the engine owns the Conductor so slow model calls never block
  the terminal.
- `src/render.rs` — shared plain-text rendering of planning results for both
  the chat UI and the one-shot CLI.
- `src/bin/yvibe.rs` — default `yvibe` chat, `yvibe plan` (one-shot interactive
  review/approval), and `yvibe show` (inspect a stored session).
- `tests/conductor.rs`, `tests/context.rs` — workflow and context tests.

Chat commands: `/approve [n]`, `/changes [n] <feedback>`, `/reject [n]
<reason>`, `/retry`, `/plan`, `/models`, `/connect`, `/compaction`, `/status`, `/new`, `/quit`.
With one plan, plain text is treated as a change request; a bare plan number
approves that plan.

`/models` opens a modal for the Conductor, Manager, and Worker roles. Each role
has an ordered chain: the first model is primary and the rest are fallbacks.
Add models from any connected provider, promote a fallback with Enter or `p`,
and remove with `d`. `/connect` adds a provider (OpenRouter, DeepSeek, Google AI,
custom OpenAI-compatible, or Ollama) and stores its API key outside the
repository. Provider/model choices persist in `.yvibe/config.json`; keys live
in `$XDG_CONFIG_HOME/yvibe/credentials.json` (mode `0600`) or in the provider's
environment variable. The router falls back when a model is unreachable or
returns an unusable result.

`/compaction` compacts the chat history by summarizing older messages while
keeping the first N and last M messages (default: first 2, last 3). The
compacted session is saved to `.yvibe/chats/<session-id>.json`.

The default output cap is 8192 tokens per attempt. Reasoning models such as
Flint can spend a large part of that budget on reasoning before emitting the
JSON answer; override with `/cap` in chat (persisted to `.yvibe/config.json`
under `caps`), or with `--num-predict` / `YVIBE_MANAGER_NUM_PREDICT`.

Typing `/` in the message box opens a command autocomplete popup: Up/Down select,
Tab completes, Enter runs or completes, and Esc dismisses. Simple identity and
greeting questions are answered locally by the Conductor without calling the
Manager. While work is in flight, the chat shows activity lines such as
"asking manager for a concrete plan…".

Configuration is via `.yvibe/config.json`, `OLLAMA_HOST`/`YVIBE_OLLAMA_HOST`,
`YVIBE_MANAGER_MODEL`, and the other `YVIBE_MANAGER_*` variables listed in
`yvibe plan --help`. Explicit `--model`/`--host` flags override the local
Ollama entry for one run. Worker execution is still deferred to Phase 3.

## Phase 3 — one Worker, one step

- [ ] Implement Worker model adapter.
- [ ] Materialise literal context references.
- [ ] Enforce allow/deny edit scope.
- [ ] Dispatch a single approved step.
- [ ] Parse and validate WorkerResult.
- [ ] Run one deterministic verification command.
- [ ] Do not mark success until verification passes.

## Phase 4 — sequential multi-step execution

- [ ] Topologically order steps.
- [ ] Execute only ready steps.
- [ ] Persist every dispatch/result/state transition.
- [ ] Implement bounded retries.
- [ ] Include failure evidence in retries.
- [ ] Escalate exhausted failures to Manager.

## Phase 5 — replanning and resume

- [ ] Send execution evidence to Manager.
- [ ] Require human approval for materially revised plans.
- [ ] Preserve completed work where still valid.
- [ ] Implement pause/resume and pending human questions.
- [ ] Restore from summary + structured state + event log references.

## Phase 6 — quality and cost controls

- [ ] Track token usage and cost by role and session.
- [ ] Track context-package sizes.
- [ ] Measure whether context curation saves tokens overall.
- [ ] Add adversarial tests for prompt injection in repository/tool content.
- [ ] Add audit output for plan approvals and scope enforcement.

## Deferred

- [ ] Parallel Workers with isolated worktrees or equivalent conflict control.
- [ ] General read-only repository tools for Workers.
- [ ] Advanced skill system.
- [ ] Dynamic model routing and model fallback policies.
