# YoshVibe Workflow and Approval Rules

## 1. Lifecycle

### Stage A — receive task

The Conductor receives the user's raw request, active repository root, session identifier, attachments, and applicable configuration.

It creates or updates the session and records the raw user request.

### Stage B — gather and package context

The Conductor owns context retrieval. It may use repository indexes, file reads, symbol searches, session summaries, tool outputs, and prior attempts.

It creates a bounded context package for the Manager. The package should include the task, constraints, relevant project facts, relevant prior decisions, and references to material the Manager may need.

The Conductor does not dump the entire repository or entire raw transcript by default.

### Stage C — request planning

The Conductor sends a structured PlanRequest to the Manager.

The Manager may return:
- One plan, if one sensible approach exists.
- Multiple plans, if multiple meaningfully different viable approaches exist.
- No plans, if it cannot responsibly produce an executable plan.

Each plan must contain actionable steps, explicit context references, dependencies, completion criteria, verification instructions, assumptions, risks, and trade-offs.

### Stage D — human plan review

The Conductor presents the planning result to the human.

The human may:
- Approve one specific plan.
- Request modifications.
- Reject the proposal.
- Provide additional information.

No Worker may be dispatched before an explicit approval of a specific plan ID and version.

If the Manager returns no plans, the Conductor explains the blocker and asks the human for the missing information or decision. It must not create an executable plan from an unreliable proposal.

Rejected plans and rejection reasons remain in the session history.

### Stage E — execute approved plan

The Conductor validates the selected plan and approval record. It then processes steps in dependency order.

For each ready step:
1. Resolve and materialise the step's context references.
2. Validate the Worker task and edit scope.
3. Select a configured Worker model, respecting the Manager's model hint subject to policy.
4. Dispatch the Worker.
5. Receive and validate the WorkerResult.
6. Run required deterministic checks.
7. Mark the step complete, retry it, or escalate.

V1 executes Workers sequentially. A step may start only when all dependencies are complete.

### Stage F — finish or replan

When all steps are complete and required verification passes, the Conductor reports completion.

If execution evidence invalidates an assumption or requires a material change in approach, the Conductor asks the Manager to replan. The new proposal returns to the human approval stage. The system must not continue under an unapproved material change.

### Stage G — persist

The Conductor appends events to the session log and updates the session summary and latest plan state. The event log is append-only; derived summaries and snapshots may be rewritten.

## 2. Approval rules

Approval is mandatory for:
- Every initial executable plan.
- Every materially revised plan.
- Choosing between multiple proposed plans.

Approval is not required again for:
- Routine implementation details already covered by the approved plan.
- A retry that stays within the approved task, scope, and constraints.
- Additional context retrieval that does not change the plan.

Approval does not override:
- Tool allowlists.
- Filesystem or command restrictions.
- Edit scopes.
- Explicit user constraints.
- Separate confirmation requirements for sensitive/destructive actions.

## 3. Escalation policy

| Trigger | Conductor action |
|---|---|
| Worker reports a transient failure | Retry within the configured retry limit, including the error evidence. |
| Retry limit exhausted | Ask Manager to replan. |
| Mechanical verification fails | Treat as implementation failure; retry if allowed, otherwise ask Manager to replan. |
| Worker needs context | Check supplied references; retrieve and provide missing context if appropriate. Ask Manager if the missing context changes the plan. |
| Plan assumption is contradicted | Stop affected downstream work and ask Manager to replan. |
| Worker is blocked | Ask Manager to replan or identify the blocker. |
| Question concerns user intent, permission, or product preference | Ask the human. |
| Manager cannot produce a reliable plan | Pause and ask the human for the missing information or decision. |
| Tool action is outside policy or scope | Do not execute it; request human authorization if the policy permits such authorization. |

## 4. Anti-ping policy

The Conductor should not ask the human to solve routine implementation problems.

Preferred order:
1. Use deterministic checks and available evidence.
2. Retrieve relevant context.
3. Retry a bounded, recoverable Worker failure.
4. Ask the Manager for reasoning or replanning.
5. Ask the human only for intent, permission, preference, or information the agents cannot reliably determine.

## 5. Material plan changes

A change is material if it changes the goal, implementation approach, meaningful scope, step structure, dependencies, or assumptions in a way that changes what will be executed.

A material change requires:
1. A new Manager proposal/version.
2. Presentation by the Conductor.
3. Explicit human approval.
4. Execution against the newly approved version.

The Conductor should record which plan version was approved and which version is currently active.
