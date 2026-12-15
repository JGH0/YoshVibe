# YoshVibe Architecture

## 1. Purpose

YoshVibe (`yvibe`) is a terminal-based multi-agent development framework. Its architecture aims to reduce model-token expenditure without sacrificing control or implementation reliability.

The central design principle is **centralised context ownership with specialised agents**.

## 2. System overview

```text
                         HUMAN
                           |
                     task / approval
                           |
                           v
                  +------------------+
                  |     CONDUCTOR    |
                  | context owner    |
                  | tool coordinator |
                  | human interface  |
                  +------------------+
                     |            ^
          curated    |            | results / requests
          context    v            |
                  +------------------+
                  |      MANAGER     |
                  | planning/reasoning|
                  +------------------+
                           |
                    proposed plan(s)
                           |
                           v
                  CONDUCTOR presents
                  proposal to HUMAN
                           |
                    approved plan
                           |
                           v
                  +------------------+
                  |     CONDUCTOR    |
                  +------------------+
                     |            ^
              scoped |            | result/diff/error
               task  v            |
                  +------------------+
                  |      WORKER      |
                  | implementation   |
                  +------------------+
```

Only the Conductor communicates with the human and dispatches Workers. The Manager communicates only with the Conductor. Workers communicate only with the Conductor.

## 3. Roles

### 3.1 Conductor

The Conductor is the central coordinator and the sole owner of context.

Responsibilities:

- Receive user tasks and maintain the human-facing conversation.
- Maintain the authoritative session/event history.
- Own project context, system prompts, configuration, tool outputs, and agent messages.
- Search, read, index, and retrieve repository/session information through tools.
- Select and package context for the Manager and Workers.
- Ask the Manager for plans, additional reasoning, verification judgment, or replanning.
- Present proposed plans to the human and collect explicit approval.
- Dispatch Worker tasks only after approval.
- Enforce tool permissions, edit scopes, and execution constraints.
- Run deterministic checks and route failures.
- Persist state and provide summaries.

The Conductor may use a cheap model for language-driven routing, but deterministic operations should be implemented as ordinary code wherever practical.

The Conductor must not silently invent or materially redesign the Manager's approved plan. It may perform routine coordination and implementation details already covered by the approved plan.

### 3.2 Manager

The Manager is the strong planning and reasoning model.

Responsibilities:

- Analyse the task using only context supplied by the Conductor.
- Propose one or more genuinely viable implementation plans.
- Specify ordered/dependent steps, Worker tasks, required context references, completion criteria, verification requirements, assumptions, risks, and trade-offs.
- Request additional context when the supplied information is insufficient.
- Replan when execution evidence invalidates the approved approach.
- Provide deeper verification judgment when deterministic checks are insufficient.

Restrictions:

- No direct human communication.
- No direct repository, filesystem, shell, or external-tool access.
- No independent context retrieval.
- No code implementation.
- No Worker dispatch.
- No authority to approve its own plan.

The Manager determines the number of plans to return. It must not manufacture alternatives merely to provide a choice. If there is one sensible approach, return one plan. If there are multiple meaningfully different viable approaches, return multiple. If no reliable executable plan can be produced, return no plans and explain the blocker.

### 3.3 Worker

A Worker implements one narrowly scoped task.

Responsibilities:

- Work on the task and supplied context.
- Respect its assigned edit scope and constraints.
- Return a structured result, including changes, checks, errors, and context needs.

Restrictions:

- No direct human communication.
- No direct Manager communication.
- No dispatching or delegation.
- No independent high-level planning.
- No changes outside the assigned scope.
- No independent repository/context retrieval in v1.

A Worker may identify a better approach or a conflict, but must report it to the Conductor rather than changing the approved plan autonomously.

## 4. Human authority

The human is the decision-maker for the implementation direction.

Every initial executable plan must be presented to the human and explicitly approved before execution. If the Manager proposes multiple plans, the human selects and approves one. If the human requests changes, the Conductor forwards that feedback to the Manager and presents the revised proposal for approval.

Approval is bound to a specific plan ID and version. Approval of a plan does not grant permissions beyond the configured tool policy or the approved edit scope.

A materially revised plan must be approved again. Routine implementation choices already covered by the approved plan do not require repeated approval.

## 5. Communication topology

Permitted communication:

- Human ↔ Conductor
- Conductor ↔ Manager
- Conductor ↔ Worker

Forbidden direct communication:

- Human ↔ Manager
- Human ↔ Worker
- Manager ↔ Worker
- Worker ↔ Worker

All agent messages are mediated and recorded by the Conductor.

## 6. Model assignment

Model names are configuration, not architecture. DeepSeek Pro/Flash are examples, not hard-coded dependencies.

- Conductor: economical model suitable for coordination and context handling.
- Manager: strongest available reasoning/planning model.
- Worker: intermediate model suitable for scoped implementation.

The Manager may recommend a Worker model tier per step. The Conductor resolves that hint against configured models and policy.
