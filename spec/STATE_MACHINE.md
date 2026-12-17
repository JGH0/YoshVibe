# YoshVibe Session and Execution State Machine

## 1. Session states

```text
NEW
  |
  v
GATHERING_CONTEXT
  |
  v
PLANNING
  |
  +---- Manager returns no plans ----> AWAITING_HUMAN
  |
  v
AWAITING_PLAN_APPROVAL
  |
  +---- request changes -------------> PLANNING
  +---- reject ----------------------> AWAITING_HUMAN / REJECTED
  +---- approve ---------------------> EXECUTING
                                         |
                      +------------------+------------------+
                      |                  |                  |
                      v                  v                  v
                   PAUSED            REPLANNING         VERIFYING
                      |                  |                  |
                      +---- resume ------+                  |
                                         |                  |
                                         v                  |
                                AWAITING_PLAN_APPROVAL      |
                                         |                  |
                                         +---- approve -----+
                                                            |
                                                            v
                                                        COMPLETED
```

`AWAITING_HUMAN` is a resumable pause. It stores the reason, pending question, completed work, pending work, and relevant plan/step identity. Once the pending question is answered, it may return to `PLANNING` for new information or resume to `EXECUTING` for paused approved work.

A rejected proposal is retained in history. The session may return to planning after the human provides new direction.

## 2. Step states

```text
PENDING -> READY -> DISPATCHED -> VERIFYING -> COMPLETED
                         |             |
                         v             v
                    NEEDS_CONTEXT    FAILED
                         |             |
                         v             v
                     READY/PAUSED   RETRYING
                                       |
                         +-------------+-------------+
                         |                           |
                         v                           v
                      DISPATCHED                  REPLANNING
```

A step is `READY` only when all dependencies are `COMPLETED`.

## 3. Core invariants

1. No Worker dispatch without a current approval for the exact plan ID and version.
2. No step begins before all dependencies are complete.
3. No material plan change is executed without new approval.
4. Only the Conductor changes session/step state.
5. Worker output is untrusted until validated and verified.
6. A session pause does not discard completed work or approval history.
7. Retries are bounded by the plan's retry limit and remain inside the approved scope.
8. A failed verification prevents the step from being marked complete.

## 4. Retry semantics

`max_retries` is the number of retries after the initial attempt. For example, `max_retries: 1` permits at most two total Worker attempts.

A retry must include the previous error/check evidence and must remain within the same approved task and scope. If the fix requires a material change, request a new plan instead.

## 5. Replanning

When replanning is required:
- Preserve completed work and its verification evidence.
- Send the Manager the original goal, approved plan, execution progress, failure evidence, and relevant context.
- Receive a new planning result.
- Present the new plan(s) to the human.
- Wait for approval before continuing any work affected by the changed plan.

Unaffected already-completed steps need not be repeated unless the new plan explicitly invalidates them.
