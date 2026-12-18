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

## Phase 3 — one Worker, one step (implemented)

- [x] Implement Worker model adapter.
- [x] Materialise literal context references.
- [x] Enforce allow/deny edit scope.
- [x] Dispatch a single approved step.
- [x] Parse and validate WorkerResult.
- [x] Run one deterministic verification command.
- [x] Do not mark success until verification passes.

Phase 3 modules and contract updates:

- `src/worker.rs` — model-agnostic `WorkerAdapter`, Ollama and
  OpenAI-compatible Workers, and a `WorkerRouter` over the configured Worker
  model chain. Responses are schema-guided JSON with bounded repair attempts.
- `src/materialize.rs` — literal materialisation of file (with optional line
  range), symbol, note, and session-artifact references, with symlink/path
  escape checks and a stable SHA-256 context hash recorded per dispatch.
- `src/scope.rs` — segment-aware allow/deny glob matching; all Worker file
  changes are validated before any file is written. Paths are repository
  relative and symlink escapes are rejected.
- `src/verify.rs` — runs exactly one deterministic shell command in the
  repository root with a timeout and bounded output tail.
- `src/conductor.rs` — `execute_next_step` / `execute_step` dispatch one ready
  step from the exact approved plan version, persist step states, record
  context/dispatch/result/verification events, apply scoped changes, and only
  mark the step complete when verification exits 0. Failures pause the session
  with concrete evidence instead of marking success.
- Schema updates: `PlanningResult` steps accept a structured
  `verification_command`; `WorkerResult` carries optional `session_id`,
  `attempt`, and a machine-checkable `changes` list of full-file updates or
  deletions. Legacy fields remain valid.
- `yvibe plan` executes the approved step by default (`--dry-run` preserves
  planning-only mode); the chat interface dispatches and reports the result
  after approval.
- `tests/execution.rs` — Worker dispatch, scope enforcement, context
  materialisation, WorkerResult validation, and verification tests.

## Phase 4 — sequential multi-step execution (implemented)

- [x] Topologically order steps.
- [x] Execute only ready steps.
- [x] Persist every dispatch/result/state transition.
- [x] Implement bounded retries.
- [x] Include failure evidence in retries.
- [x] Escalate exhausted failures to Manager.

Phase 4 additions:

- `src/model.rs` — `ordered_steps` returns a deterministic topological
  ordering, with independent steps keeping their planned order.
- `src/conductor.rs` — `execute_ready_steps` runs ready steps sequentially in
  dependency order and stops on the first pause or escalation. Each step gets
  at most `1 + max_retries` Worker attempts. Failed attempts record
  `FAILED -> RETRYING -> DISPATCHED` state transitions, and the next dispatch
  includes a materialised note with the previous errors, verification command,
  exit code, and output tail.
- Exhausted retries and blocked Workers record a validated `Escalation`
  (kind `replan`, with per-attempt evidence) and move the step and session to
  `REPLANNING` instead of marking success.
- `src/bin/yvibe.rs` and `src/chat/engine.rs` execute the whole ready sequence
  after approval and render each step's outcome.
- `tests/execution.rs` — topological ordering, dependency gating, bounded
  retries with Worker/verification evidence, escalation evidence, and stopping
  downstream steps after failure.

## Phase 5 — replanning and resume (implemented)

- [x] Send execution evidence to Manager.
- [x] Require human approval for materially revised plans.
- [x] Preserve completed work where still valid.
- [x] Implement pause/resume and pending human questions.
- [x] Restore from summary + structured state + event log references.

Phase 5 additions:

- `src/session.rs` — `prior_attempts` summarises Worker results, verification
  outcomes, and escalations with source event IDs for `PlanRequest`; sessions
  maintain `summary.md` with state, active plan, step status, pending question,
  recent event references, and structured-state pointers.
- `src/conductor.rs` — `plan` accepts `REPLANNING`, sends execution evidence to
  the Manager, and still routes revised plans through explicit human approval.
  Approval preserves completed steps that are unchanged (including dependency
  validity) and records a preservation event; changed or new steps start
  pending. `pause`, `resume`, `ask_human`, and `answer_human` handle pending
  human questions and resumable pauses; Worker `needs_human` results create a
  `HumanQuestion` and resume with the answer in dispatch context.
- `src/state.rs` — `AWAITING_HUMAN` can resume to `EXECUTING` after a pending
  question is answered.
- `src/chat/engine.rs` and `src/chat/ui.rs` — `/resume`, human-question
  answering, replanning from `REPLANNING`, restored summary display on resume,
  and pending-question/escalation status.
- `tests/replanning.rs` — evidence-bearing replanning, approval gating,
  completed-step preservation, human question pause/resume, manual pause/resume,
  and summary/state restoration.

## Phase 6 — quality and cost controls (implemented)

- [x] Track token usage and cost by role and session.
- [x] Track context-package sizes.
- [x] Measure whether context curation saves tokens overall.
- [x] Add adversarial tests for prompt injection in repository/tool content.
- [x] Add audit output for plan approvals and scope enforcement.

Phase 6 additions:

- `src/usage.rs` — `CallUsage`, `UsageSummary` by role, context-package
  measurements with full-repository baseline tokens and savings percentages.
  Model adapters report provider token counts when available (Ollama
  `prompt_eval_count`/`eval_count` and OpenAI-compatible `usage`) and fall back
  to deterministic byte estimates. `ModelRouter`/`WorkerRouter` attribute
  tokens, models, and preset-based costs per role.
- `src/audit.rs` — stable human-readable and JSON audit entries derived from
  plan-decision events and scope-enforcement data attached to verification
  results.
- `src/session.rs` — per-session usage and context measurements persisted in
  `state.json`, rendered in `summary.md`, plus usage/context/audit query APIs.
- `src/conductor.rs` — records Manager and Worker usage, measures manager
  packages and worker dispatches against a full-repository baseline, and
  records per-change allowed/denied scope decisions (including rejected
  changes with no files written).
- `src/manager.rs` and `src/worker.rs` — tracked adapter methods, actual token
  extraction from provider responses, and explicit trust-boundary framing with
  escaped delimiters around untrusted repository/tool context.
- `src/bin/yvibe.rs` — `yvibe show` prints usage, context-size savings, and
  audit output; `yvibe audit [--json] SESSION_ID` emits the audit report.
- `tests/phase6.rs` — token/cost tracking and persistence, estimated fallback
  usage, provider pricing, context size/savings measurement, repository and
  verification-output prompt-injection adversarial tests, and audit output
  tests.

## Deferred

- [ ] Parallel Workers with isolated worktrees or equivalent conflict control.
- [ ] General read-only repository tools for Workers.
- [ ] Advanced skill system.
- [ ] Dynamic model routing and model fallback policies.
