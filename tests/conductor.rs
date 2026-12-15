//! Phase 2 Conductor workflow tests with a deterministic fake Manager.

use std::cell::RefCell;
use std::collections::VecDeque;

use serde_json::{Value, json};
use tempfile::TempDir;
use yvibe::config::ContextPackage;
use yvibe::model::{
    ContextItem, ContextItemKind, EventType, PlanRequest, PlanningResult, WorkerDispatch,
};
use yvibe::{
    Conductor, Contract, EditScope, ExecutionMode, ManagerAdapter, PlanApproval, PlanId,
    ProjectPaths, SessionState, StepId,
};

struct FakeManager {
    results: RefCell<VecDeque<PlanningResult>>,
    requests: RefCell<Vec<PlanRequest>>,
}

impl FakeManager {
    fn new(results: Vec<PlanningResult>) -> Self {
        Self {
            results: RefCell::new(results.into()),
            requests: RefCell::new(Vec::new()),
        }
    }

    fn requests(&self) -> Vec<PlanRequest> {
        self.requests.borrow().clone()
    }
}

impl ManagerAdapter for FakeManager {
    fn propose(&self, request: &PlanRequest) -> yvibe::Result<PlanningResult> {
        self.requests.borrow_mut().push(request.clone());
        let mut result =
            self.results.borrow_mut().pop_front().ok_or_else(|| {
                yvibe::Error::Manager("fake manager has no result left".to_owned())
            })?;
        // Task IDs are generated when the session starts; adopt the requested
        // task ID just as a compliant Manager would copy it from the request.
        result.task_id = request.task_id.clone();
        Ok(result)
    }
}

fn context() -> ContextPackage {
    ContextPackage {
        items: vec![ContextItem {
            kind: ContextItemKind::Text,
            reference: None,
            label: "facts".to_owned(),
            content: "The repository has one module.".to_owned(),
        }],
        constraints: vec!["Keep changes small.".to_owned()],
    }
}

fn step(index: u32) -> Value {
    json!({
        "id": format!("step-{index}"),
        "worker_task": format!("Implement step {index}"),
        "worker_model_hint": "default",
        "context_refs": [],
        "done_when": format!("Step {index} is done"),
        "verify": "mechanical",
        "verification_criterion": "cargo test passes",
        "depends_on": [],
        "max_retries": 1,
        "scope": {"allow_edit": ["src/"], "deny_edit": []}
    })
}

fn plan(index: u32, version: u32) -> Value {
    json!({
        "plan_id": format!("plan-{index}"),
        "version": version,
        "title": format!("Plan {index}"),
        "summary": format!("Summary {index}"),
        "goal": "Make the change",
        "approach": "Apply the change directly",
        "steps": [step(1)],
        "assumptions": [],
        "risks": [],
        "advantages": [],
        "disadvantages": [],
        "open_questions": []
    })
}

fn one_plan() -> PlanningResult {
    PlanningResult::from_json_value(&json!({
        "task_id": "placeholder-task",
        "status": "plans_proposed",
        "plans": [plan(1, 1)],
        "recommendation": {"plan_id": "plan-1", "reasoning": "Only viable plan"},
        "blocker": null,
        "missing_information": []
    }))
    .expect("valid planning result")
}

fn two_plans() -> PlanningResult {
    PlanningResult::from_json_value(&json!({
        "task_id": "placeholder-task",
        "status": "plans_proposed",
        "plans": [plan(1, 1), plan(2, 1)],
        "recommendation": {"plan_id": "plan-2", "reasoning": "Safer"},
        "blocker": null,
        "missing_information": []
    }))
    .expect("valid planning result")
}

fn no_plans() -> PlanningResult {
    PlanningResult::from_json_value(&json!({
        "task_id": "placeholder-task",
        "status": "insufficient_information",
        "plans": [],
        "recommendation": null,
        "blocker": "The target module is not in context",
        "missing_information": ["src/lib.rs"]
    }))
    .expect("valid planning result")
}

fn start(manager: FakeManager) -> (TempDir, Conductor<FakeManager>) {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path().to_path_buf();
    let (conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Make the change",
        &root,
        ExecutionMode::DryRun,
    )
    .expect("start session");
    (directory, conductor)
}

#[test]
fn planning_records_request_and_result() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![one_plan()]));
    let task_id = conductor.session().task_id().cloned().expect("task id");

    let result = conductor.plan("Make the change", &context()).expect("plan");
    assert_eq!(result.plans.len(), 1);
    assert_eq!(
        conductor.session().state(),
        SessionState::AwaitingPlanApproval
    );

    let events = conductor.session().events().unwrap();
    let types: Vec<EventType> = events.iter().map(|event| event.event_type).collect();
    assert_eq!(
        types,
        vec![
            EventType::TaskReceived,
            EventType::PlanningRequested,
            EventType::PlanningResult,
        ]
    );

    let request = &conductor.manager().requests()[0];
    assert_eq!(request.task_id, task_id);
    assert_eq!(request.goal, "Make the change");
    assert_eq!(request.context_package, context().items);
}

#[test]
fn zero_plans_await_human_and_cannot_be_approved() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![no_plans()]));

    let result = conductor.plan("Make the change", &context()).unwrap();
    assert!(result.plans.is_empty());
    assert_eq!(conductor.session().state(), SessionState::AwaitingHuman);

    let error = conductor
        .approve(&PlanId::from("plan-1"), 1)
        .expect_err("nothing to approve");
    assert!(matches!(error, yvibe::Error::Invalid(_)));
}

#[test]
fn multiple_plans_are_presented_and_one_is_bound() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![two_plans()]));

    let result = conductor.plan("Make the change", &context()).unwrap();
    assert_eq!(result.plans.len(), 2);

    conductor
        .approve(&PlanId::from("plan-2"), 1)
        .expect("approve second plan");

    let active = conductor.session().active_plan().expect("active plan");
    assert_eq!(active.plan_id, PlanId::from("plan-2"));
    assert_eq!(active.version, 1);
    assert_eq!(conductor.session().state(), SessionState::Paused);
}

#[test]
fn approving_a_different_version_is_rejected() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![one_plan()]));
    conductor.plan("Make the change", &context()).unwrap();

    let error = conductor
        .approve(&PlanId::from("plan-1"), 2)
        .expect_err("version 2 was never proposed");
    assert!(matches!(error, yvibe::Error::Invalid(_)));
    assert_eq!(
        conductor.session().state(),
        SessionState::AwaitingPlanApproval
    );
}

#[test]
fn request_changes_returns_to_planning_and_reuses_feedback() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![one_plan(), one_plan()]));

    conductor.plan("Make the change", &context()).unwrap();
    conductor
        .request_changes(&PlanId::from("plan-1"), 1, "Split the step in two")
        .expect("request changes");
    assert_eq!(conductor.session().state(), SessionState::Planning);

    conductor.plan("Make the change", &context()).unwrap();

    let requests = conductor.manager().requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .constraints
            .iter()
            .any(|constraint| constraint.contains("Split the step in two")),
        "feedback missing from replanning request: {:?}",
        requests[1].constraints
    );
}

#[test]
fn feedback_is_not_reused_after_a_new_result() {
    let (_directory, mut conductor) =
        start(FakeManager::new(vec![one_plan(), one_plan(), one_plan()]));

    conductor.plan("Make the change", &context()).unwrap();
    conductor
        .request_changes(&PlanId::from("plan-1"), 1, "Split the step in two")
        .unwrap();
    conductor.plan("Make the change", &context()).unwrap();

    // The second planning result answered the feedback. Rejecting it and
    // planning again must not replay the resolved feedback.
    conductor
        .reject(&PlanId::from("plan-1"), 1, "Approach is wrong")
        .unwrap();
    assert_eq!(conductor.session().state(), SessionState::Rejected);

    conductor.plan("Make the change", &context()).unwrap();
    let requests = conductor.manager().requests();
    assert_eq!(requests.len(), 3);
    assert!(
        !requests[2]
            .constraints
            .iter()
            .any(|constraint| constraint.contains("Split the step in two")),
        "resolved feedback was replayed: {:?}",
        requests[2].constraints
    );
}

#[test]
fn rejected_session_can_plan_again() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![one_plan(), one_plan()]));

    conductor.plan("Make the change", &context()).unwrap();
    conductor
        .reject(&PlanId::from("plan-1"), 1, "Not the right approach")
        .expect("reject");
    assert_eq!(conductor.session().state(), SessionState::Rejected);

    let result = conductor.plan("Make the change", &context()).unwrap();
    assert_eq!(result.plans.len(), 1);
    assert_eq!(
        conductor.session().state(),
        SessionState::AwaitingPlanApproval
    );
}

#[test]
fn awaiting_human_can_replan_after_new_information() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![no_plans(), one_plan()]));

    conductor.plan("Make the change", &context()).unwrap();
    assert_eq!(conductor.session().state(), SessionState::AwaitingHuman);

    let result = conductor.plan("Make the change", &context()).unwrap();
    assert_eq!(result.plans.len(), 1);
    assert_eq!(
        conductor.session().state(),
        SessionState::AwaitingPlanApproval
    );
}

#[test]
fn approval_is_recorded_against_the_exact_version() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![one_plan()]));
    let task_id = conductor.session().task_id().cloned().expect("task id");
    conductor.plan("Make the change", &context()).unwrap();
    conductor
        .approve(&PlanId::from("plan-1"), 1)
        .expect("approve");

    let events = conductor.session().events().unwrap();
    let approval_event = events
        .iter()
        .find(|event| event.event_type == EventType::PlanApproved)
        .expect("approval event");
    let approval = PlanApproval::from_json_value(&approval_event.payload).unwrap();
    assert_eq!(approval.task_id, task_id);
    assert_eq!(approval.plan_id, PlanId::from("plan-1"));
    assert_eq!(approval.plan_version, 1);
    assert_eq!(approval.decision, yvibe::ApprovalDecision::Approved);
    assert!(approval.approved_at.is_some());
}

#[test]
fn dry_run_refuses_dispatch() {
    let (_directory, mut conductor) = start(FakeManager::new(vec![]));
    let dispatch = WorkerDispatch {
        task_id: conductor.session().task_id().cloned().expect("task id"),
        session_id: conductor.session().id().clone(),
        plan_id: PlanId::from("plan-1"),
        plan_version: 1,
        step_id: StepId::from("step-1"),
        attempt: 1,
        worker_task: "Do the thing".to_owned(),
        context: Vec::new(),
        done_when: "Done".to_owned(),
        verification_criterion: "Checks pass".to_owned(),
        scope: EditScope {
            allow_edit: Vec::new(),
            deny_edit: Vec::new(),
        },
    };
    let error = conductor
        .dispatch_worker(&dispatch)
        .expect_err("dry-run must not dispatch");
    assert!(matches!(error, yvibe::Error::Invalid(_)));
}
