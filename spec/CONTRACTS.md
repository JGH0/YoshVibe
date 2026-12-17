# YoshVibe Message Contracts

All inter-agent messages are structured data validated before use. The JSON Schemas in `schemas/` define the machine-validated shape. This document explains semantics.

## 1. Task — Human to Conductor

The raw user request is preserved. The Conductor adds task/session/repository metadata and attachments.

## 2. PlanRequest — Conductor to Manager

The Conductor provides:
- Task identity and goal.
- Curated context package.
- Constraints.
- Prior attempts and relevant decisions.

The Manager receives no tools or implicit repository access.

## 3. PlanningResult — Manager to Conductor

`plans` may contain:
- Zero plans: no reliable executable approach.
- One plan: one sensible viable approach.
- Multiple plans: multiple meaningfully different viable approaches.

Do not create artificial alternatives. Each plan must be independently understandable and executable after approval.

The result may include a recommendation, but the human chooses. If `plans` is empty, `blocker` must explain why and `missing_information` should identify what is needed.

## 4. Plan

A plan has a stable ID and version. It includes:
- Goal and approach.
- Ordered steps and dependencies.
- Worker task and model hint per step.
- Context references.
- Completion criteria.
- Verification mode and criterion.
- Edit scope.
- Retry limit.
- Assumptions, risks, advantages, disadvantages, and open questions.

Every step must have a checkable completion criterion and should include a
structured deterministic `verification_command`. A verification mode requiring
Manager judgment must state what judgment is required.

## 5. PlanApproval — Human via Conductor

Approval identifies the exact plan ID and version. It also records the decision and timestamp. Only an `approved` decision authorizes execution, and only for that exact version.

A request for changes or rejection is not approval.

## 6. WorkerDispatch — Conductor to Worker

Contains the approved step task, materialised context, completion criterion, allowed/denied edit scope, attempt number, and plan version. The Worker must not infer permission beyond this scope.

## 7. WorkerResult — Worker to Conductor

A Worker reports one of:
- `success`
- `failed`
- `needs_context`
- `needs_human`
- `blocked`

Results should carry the dispatch's `session_id` and `attempt` for correlation. A
successful result supplies its file changes in the structured `changes` list
(each item is a repository-relative path with complete new contents, or null
content to delete). Those paths are checked against the approved allow/deny
edit scope before the Conductor writes anything. `needs_human` is routed
through the Conductor. The Worker never contacts the human directly.

## 8. Escalation — Conductor to Manager

Used for replanning, additional context reasoning, verification judgment, or invalidated assumptions. Evidence should be concrete: failed checks, Worker results, changed outputs, and relevant context.

## 9. HumanQuestion — Conductor to Human

The Conductor asks only questions requiring human intent, permission, preference, or missing information that cannot be reliably derived. Include why the answer matters and whether execution is blocked.

## 10. Validation rules

- Reject malformed messages.
- Reject unknown step dependencies and dependency cycles.
- Reject plans with missing task, context references, completion criteria, or verification criteria.
- Reject approval records that do not match the current plan ID and version.
- Reject Worker dispatches without a matching approved plan.
- Reject edits outside the approved scope.
- Do not treat a Worker `success` status as proof that completion criteria passed.
