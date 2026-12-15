//! Contract validation tests: schema shape, semantic rules, and outgoing checks.

use serde_json::{Value, json};
use yvibe::model::{
    Escalation, HumanQuestion, PlanApproval, PlanRequest, PlanningResult, Task, WorkerDispatch,
    WorkerResult,
};
use yvibe::{Contract, Error, PlanId, SessionEvent, TaskId};

const PLANNING_EXAMPLE: &str = include_str!("../examples/planning-result.example.json");
const APPROVAL_EXAMPLE: &str = include_str!("../examples/plan-approval.example.json");

fn planning_value() -> Value {
    serde_json::from_str(PLANNING_EXAMPLE).expect("example is valid JSON")
}

fn expect_schema_error<T: Contract + std::fmt::Debug>(value: &Value) -> String {
    match T::from_json_value(value) {
        Err(Error::Schema { details, .. }) => details,
        other => panic!("expected schema error, got {other:?}"),
    }
}

fn expect_semantic_error<T: Contract + std::fmt::Debug>(value: &Value) -> String {
    match T::from_json_value(value) {
        Err(Error::Semantic { message, .. }) => message,
        other => panic!("expected semantic error, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Examples
// ---------------------------------------------------------------------------

#[test]
fn example_planning_result_validates_and_round_trips() {
    let parsed = PlanningResult::from_json_str(PLANNING_EXAMPLE).expect("example must validate");
    assert_eq!(parsed.plans.len(), 1);
    assert_eq!(parsed.plans[0].plan_id, PlanId::from("plan-a"));
    assert_eq!(parsed.plans[0].version, 1);
    assert_eq!(parsed.plans[0].steps.len(), 1);

    let serialised = parsed.to_json_value().expect("outgoing value validates");
    assert_eq!(serialised, planning_value());
}

#[test]
fn example_plan_approval_validates() {
    let approval = PlanApproval::from_json_str(APPROVAL_EXAMPLE).expect("example must validate");
    assert_eq!(approval.plan_id, PlanId::from("plan-a"));
    assert_eq!(approval.plan_version, 1);
    assert_eq!(
        approval.approved_at.expect("approved_at").to_rfc3339(),
        "2026-12-14T19:00:00+00:00"
    );
    approval.validate().expect("outgoing approval validates");
}

// ---------------------------------------------------------------------------
// Schema layer
// ---------------------------------------------------------------------------

#[test]
fn unknown_fields_are_rejected() {
    let mut value = planning_value();
    value["plans"][0]["unexpected"] = json!(true);
    expect_schema_error::<PlanningResult>(&value);
}

#[test]
fn empty_ids_and_pattern_violations_are_rejected() {
    let mut value = planning_value();
    value["plans"][0]["plan_id"] = json!("");
    expect_schema_error::<PlanningResult>(&value);

    let mut value = planning_value();
    value["plans"][0]["steps"][0]["id"] = json!("step 1");
    expect_schema_error::<PlanningResult>(&value);
}

#[test]
fn unknown_enum_values_are_rejected() {
    let mut value = planning_value();
    value["status"] = json!("maybe_plans");
    expect_schema_error::<PlanningResult>(&value);

    let mut value = planning_value();
    value["plans"][0]["steps"][0]["verify"] = json!("vibes");
    expect_schema_error::<PlanningResult>(&value);
}

#[test]
fn missing_required_fields_are_rejected() {
    let mut value = planning_value();
    value["plans"][0].as_object_mut().unwrap().remove("goal");
    expect_schema_error::<PlanningResult>(&value);
}

#[test]
fn invalid_timestamps_are_rejected() {
    let mut value: Value = serde_json::from_str(APPROVAL_EXAMPLE).unwrap();
    value["approved_at"] = json!("yesterday");
    expect_schema_error::<PlanApproval>(&value);
}

// ---------------------------------------------------------------------------
// Semantic layer: PlanningResult
// ---------------------------------------------------------------------------

#[test]
fn plans_proposed_requires_a_plan() {
    let mut value = planning_value();
    value["plans"] = json!([]);
    value["recommendation"] = Value::Null;
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("at least one plan"), "{message}");
}

#[test]
fn insufficient_information_requires_a_blocker_and_no_plans() {
    let mut value = planning_value();
    value["status"] = json!("insufficient_information");
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("must not include plans"), "{message}");

    let mut value = planning_value();
    value["status"] = json!("insufficient_information");
    value["plans"] = json!([]);
    value["recommendation"] = Value::Null;
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("non-blank blocker"), "{message}");
}

#[test]
fn insufficient_information_result_is_valid() {
    let value = json!({
        "task_id": "task-001",
        "status": "insufficient_information",
        "plans": [],
        "recommendation": null,
        "blocker": "The repository layout is unknown.",
        "missing_information": ["the repository root"]
    });
    let result = PlanningResult::from_json_value(&value).expect("valid blocker result");
    assert!(result.plans.is_empty());
}

#[test]
fn file_context_in_a_plan_request_requires_a_ref() {
    let value = json!({
        "task_id": "task-1",
        "session_id": "sess-1",
        "goal": "Do it",
        "context_package": [{"kind": "file", "label": "service", "content": "..."}],
        "constraints": [],
        "prior_attempts": []
    });
    let message = expect_semantic_error::<PlanRequest>(&value);
    assert!(message.contains("requires a ref"), "{message}");
}

#[test]
fn recommendation_must_reference_a_proposed_plan() {
    let mut value = planning_value();
    value["recommendation"]["plan_id"] = json!("plan-z");
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("unknown plan"), "{message}");
}

#[test]
fn unknown_dependencies_are_rejected() {
    let mut value = planning_value();
    value["plans"][0]["steps"][0]["depends_on"] = json!(["step-404"]);
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("unknown step"), "{message}");
}

#[test]
fn self_dependencies_are_rejected() {
    let mut value = planning_value();
    value["plans"][0]["steps"][0]["depends_on"] = json!(["step-1"]);
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("depends on itself"), "{message}");
}

#[test]
fn dependency_cycles_are_rejected() {
    let mut value = planning_value();
    let first = value["plans"][0]["steps"][0].clone();
    let mut second = first.clone();
    second["id"] = json!("step-2");
    second["depends_on"] = json!(["step-1"]);
    value["plans"][0]["steps"]
        .as_array_mut()
        .unwrap()
        .push(second);
    value["plans"][0]["steps"][0]["depends_on"] = json!(["step-2"]);

    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("dependency cycle"), "{message}");
}

#[test]
fn duplicate_step_ids_are_rejected() {
    let mut value = planning_value();
    let first = value["plans"][0]["steps"][0].clone();
    value["plans"][0]["steps"]
        .as_array_mut()
        .unwrap()
        .push(first);
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("duplicate step id"), "{message}");
}

#[test]
fn overlapping_edit_scope_is_rejected() {
    let mut value = planning_value();
    value["plans"][0]["steps"][0]["scope"]["deny_edit"] = json!(["src/service.py"]);
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("both allowed and denied"), "{message}");
}

#[test]
fn blank_free_text_is_rejected_semantically() {
    let mut value = planning_value();
    value["plans"][0]["goal"] = json!("   ");
    let message = expect_semantic_error::<PlanningResult>(&value);
    assert!(message.contains("must not be blank"), "{message}");
}

// ---------------------------------------------------------------------------
// Semantic layer: PlanApproval
// ---------------------------------------------------------------------------

#[test]
fn approved_requires_a_timestamp() {
    let mut value: Value = serde_json::from_str(APPROVAL_EXAMPLE).unwrap();
    value["approved_at"] = Value::Null;
    let message = expect_semantic_error::<PlanApproval>(&value);
    assert!(message.contains("requires approved_at"), "{message}");
}

#[test]
fn changes_requested_requires_feedback_and_no_timestamp() {
    let mut value: Value = serde_json::from_str(APPROVAL_EXAMPLE).unwrap();
    value["decision"] = json!("changes_requested");
    value["approved_at"] = Value::Null;
    let message = expect_semantic_error::<PlanApproval>(&value);
    assert!(message.contains("requires feedback"), "{message}");

    let mut value: Value = serde_json::from_str(APPROVAL_EXAMPLE).unwrap();
    value["decision"] = json!("changes_requested");
    value["feedback"] = json!("use a different approach");
    let message = expect_semantic_error::<PlanApproval>(&value);
    assert!(message.contains("only decision `approved`"), "{message}");
}

#[test]
fn outgoing_approval_is_validated() {
    let approval = PlanApproval {
        task_id: TaskId::from("task-001"),
        plan_id: PlanId::from("plan-a"),
        plan_version: 1,
        decision: yvibe::model::ApprovalDecision::Approved,
        feedback: None,
        approved_at: None,
    };
    assert!(matches!(approval.validate(), Err(Error::Semantic { .. })));
}

// ---------------------------------------------------------------------------
// Semantic layer: WorkerResult
// ---------------------------------------------------------------------------

fn worker_result_value(status: &str) -> Value {
    json!({
        "task_id": "task-001",
        "plan_id": "plan-a",
        "plan_version": 1,
        "step_id": "step-1",
        "status": status,
        "summary": "done",
        "diff": "",
        "checks_run": [],
        "context_request": null,
        "question": null,
        "error": null
    })
}

#[test]
fn needs_context_requires_a_request() {
    let message = expect_semantic_error::<WorkerResult>(&worker_result_value("needs_context"));
    assert!(message.contains("context_request"), "{message}");
}

#[test]
fn needs_human_requires_a_question() {
    let message = expect_semantic_error::<WorkerResult>(&worker_result_value("needs_human"));
    assert!(message.contains("question"), "{message}");
}

#[test]
fn failed_and_blocked_require_an_error() {
    for status in ["failed", "blocked"] {
        let message = expect_semantic_error::<WorkerResult>(&worker_result_value(status));
        assert!(message.contains("error"), "{message}");
    }
}

#[test]
fn success_must_not_carry_an_error() {
    let mut value = worker_result_value("success");
    value["error"] = json!("something went wrong");
    let message = expect_semantic_error::<WorkerResult>(&value);
    assert!(message.contains("must not include an error"), "{message}");
}

// ---------------------------------------------------------------------------
// Minimal valid messages for every contract
// ---------------------------------------------------------------------------

#[test]
fn every_contract_accepts_a_minimal_valid_message() {
    let task = json!({
        "task_id": "task-1",
        "text": "Do the thing",
        "repo_root": "/repo",
        "session_id": "sess-1",
        "attachments": []
    });
    Task::from_json_value(&task).expect("task");

    let request = json!({
        "task_id": "task-1",
        "session_id": "sess-1",
        "goal": "Do the thing",
        "context_package": [{"kind": "text", "label": "note", "content": "hello"}],
        "constraints": [],
        "prior_attempts": []
    });
    PlanRequest::from_json_value(&request).expect("plan request");

    let dispatch = json!({
        "task_id": "task-1",
        "session_id": "sess-1",
        "plan_id": "plan-a",
        "plan_version": 1,
        "step_id": "step-1",
        "attempt": 1,
        "worker_task": "Change it",
        "context": [{"kind": "note", "content": "hello"}],
        "done_when": "done",
        "verification_criterion": "exit 0",
        "scope": {"allow_edit": ["src/lib.rs"], "deny_edit": []}
    });
    WorkerDispatch::from_json_value(&dispatch).expect("worker dispatch");

    let result = json!({
        "task_id": "task-1",
        "plan_id": "plan-a",
        "plan_version": 1,
        "step_id": "step-1",
        "status": "success",
        "summary": "done",
        "diff": "--- a\n+++ b\n",
        "checks_run": [{"command": "cargo test", "exit_code": 0, "output_tail": "ok"}],
        "context_request": null,
        "question": null,
        "error": null
    });
    WorkerResult::from_json_value(&result).expect("worker result");

    let escalation = json!({
        "task_id": "task-1",
        "plan_id": "plan-a",
        "plan_version": 1,
        "kind": "extend_context",
        "trigger": "missing file",
        "step_id": null,
        "evidence": [],
        "proposal": "send the missing file"
    });
    Escalation::from_json_value(&escalation).expect("escalation");

    let question = json!({
        "question_id": "q-1",
        "task_id": "task-1",
        "text": "Which option?",
        "blocking": true,
        "context": "Both are viable.",
        "options": ["a", "b"]
    });
    HumanQuestion::from_json_value(&question).expect("human question");

    let event = json!({
        "event_id": "evt-00000000",
        "session_id": "sess-1",
        "timestamp": "2026-12-14T20:00:00Z",
        "type": "human_answer",
        "payload": {"text": "yes"}
    });
    SessionEvent::from_json_value(&event).expect("session event");
}

#[test]
fn event_payload_must_match_its_event_type() {
    let event = json!({
        "event_id": "evt-00000000",
        "session_id": "sess-1",
        "timestamp": "2026-12-14T20:00:00Z",
        "type": "worker_result",
        "payload": {"unexpected": true}
    });
    assert!(SessionEvent::from_json_value(&event).is_err());
}

#[test]
fn plan_approved_event_requires_an_approved_decision() {
    let approval: Value = serde_json::from_str(APPROVAL_EXAMPLE).unwrap();
    let mut approval = approval;
    approval["decision"] = json!("rejected");
    approval["approved_at"] = Value::Null;
    approval["feedback"] = json!("no");

    let event = json!({
        "event_id": "evt-00000000",
        "session_id": "sess-1",
        "timestamp": "2026-12-14T20:00:00Z",
        "type": "plan_approved",
        "payload": approval
    });
    let message = expect_semantic_error::<SessionEvent>(&event);
    assert!(
        message.contains("requires decision `approved`"),
        "{message}"
    );
}

#[test]
fn escalation_requiring_judgment_needs_evidence() {
    let value = json!({
        "task_id": "task-1",
        "plan_id": "plan-a",
        "plan_version": 1,
        "kind": "replan",
        "trigger": "assumption broke",
        "step_id": "step-1",
        "evidence": [],
        "proposal": null
    });
    let message = expect_semantic_error::<Escalation>(&value);
    assert!(message.contains("requires evidence"), "{message}");
}

#[test]
fn human_question_options_must_be_unique() {
    let value = json!({
        "question_id": "q-1",
        "task_id": "task-1",
        "text": "Which?",
        "blocking": true,
        "context": "Need a decision.",
        "options": ["a", "a"]
    });
    let message = expect_semantic_error::<HumanQuestion>(&value);
    assert!(message.contains("duplicate option"), "{message}");
}
