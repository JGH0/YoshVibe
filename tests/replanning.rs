//! Phase 5 tests: replanning with execution evidence, human reapproval,
//! preservation of completed work, pause/resume, human questions, and summary
//! restoration.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tempfile::TempDir;
use yvibe::config::ContextPackage;
use yvibe::model::{
    AttemptOutcome, ContextItem, ContextItemKind, EventType, FileChange, HumanQuestion,
    PlanRequest, PlanningResult, WorkerDispatch, WorkerResult, WorkerStatus,
};
use yvibe::{
    Conductor, Contract, ExecutionMode, ManagerAdapter, PlanId, ProjectPaths, Session, SessionId,
    SessionState, StepId, StepState, WorkerAdapter,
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
        result.task_id = request.task_id.clone();
        Ok(result)
    }
}

type WorkerHandler = Box<dyn Fn(&WorkerDispatch) -> yvibe::Result<WorkerResult> + Send + Sync>;

struct FakeWorker {
    handler: WorkerHandler,
}

impl FakeWorker {
    fn new(
        handler: impl Fn(&WorkerDispatch) -> yvibe::Result<WorkerResult> + Send + Sync + 'static,
    ) -> Self {
        Self {
            handler: Box::new(handler),
        }
    }
}

impl WorkerAdapter for FakeWorker {
    fn execute(&self, dispatch: &WorkerDispatch) -> yvibe::Result<WorkerResult> {
        (self.handler)(dispatch)
    }
}

fn context() -> ContextPackage {
    ContextPackage {
        items: vec![ContextItem {
            kind: ContextItemKind::Text,
            reference: None,
            label: "facts".to_owned(),
            content: "The project is small.".to_owned(),
        }],
        constraints: vec![],
    }
}

fn step(id: &str, depends_on: Vec<&str>, task: &str, command: &str, max_retries: u8) -> Value {
    json!({
        "id": id,
        "worker_task": task,
        "worker_model_hint": "default",
        "context_refs": [],
        "done_when": format!("{id} is done"),
        "verify": "mechanical",
        "verification_criterion": "verification command exits 0",
        "verification_command": command,
        "depends_on": depends_on,
        "max_retries": max_retries,
        "scope": {"allow_edit": ["src/"], "deny_edit": []}
    })
}

fn planning_result(version: u32, steps: Vec<Value>) -> PlanningResult {
    PlanningResult::from_json_value(&json!({
        "task_id": "placeholder-task",
        "status": "plans_proposed",
        "plans": [{
            "plan_id": "plan-1",
            "version": version,
            "title": "Implement the change",
            "summary": "Versioned plan",
            "goal": "Make the change",
            "approach": "Edit directly",
            "steps": steps,
            "assumptions": [],
            "risks": [],
            "advantages": [],
            "disadvantages": [],
            "open_questions": []
        }],
        "recommendation": {"plan_id": "plan-1", "reasoning": "Only plan"},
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

fn repo() -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    fs::create_dir_all(directory.path().join("src")).unwrap();
    fs::write(directory.path().join("src/main.rs"), "fn main() {}\n").unwrap();
    directory
}

fn success_result(dispatch: &WorkerDispatch, changes: Vec<FileChange>) -> WorkerResult {
    WorkerResult {
        task_id: dispatch.task_id.clone(),
        plan_id: dispatch.plan_id.clone(),
        plan_version: dispatch.plan_version,
        step_id: dispatch.step_id.clone(),
        session_id: Some(dispatch.session_id.clone()),
        attempt: Some(dispatch.attempt),
        status: WorkerStatus::Success,
        summary: "updated files".to_owned(),
        diff: String::new(),
        changes,
        checks_run: Vec::new(),
        context_request: None,
        question: None,
        error: None,
    }
}

fn failed_result(dispatch: &WorkerDispatch, error: &str) -> WorkerResult {
    let mut result = success_result(dispatch, Vec::new());
    result.status = WorkerStatus::Failed;
    result.error = Some(error.to_owned());
    result
}

fn start_with(root: &std::path::Path, manager: FakeManager) -> Conductor<FakeManager> {
    let (conductor, _task) = Conductor::start(
        ProjectPaths::new(root),
        manager,
        "Build thing",
        root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor
}

// ---------------------------------------------------------------------------
// Replanning and human reapproval
// ---------------------------------------------------------------------------

#[test]
fn replanning_sends_execution_evidence_and_requires_new_approval() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![
        planning_result(
            1,
            vec![
                step("step-1", vec![], "Create one", "test -f src/one", 0),
                step(
                    "step-2",
                    vec!["step-1"],
                    "Broken step",
                    "test -f src/two",
                    0,
                ),
            ],
        ),
        planning_result(
            2,
            vec![
                step("step-1", vec![], "Create one", "test -f src/one", 0),
                step("step-2", vec!["step-1"], "Fixed step", "test -f src/two", 0),
            ],
        ),
    ]);
    let mut conductor = start_with(&root, manager);
    conductor.plan("Build thing", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let calls = Arc::new(Mutex::new(Vec::<(String, u32, String)>::new()));
    let worker_calls = Arc::clone(&calls);
    let worker = FakeWorker::new(move |dispatch| {
        worker_calls.lock().unwrap().push((
            dispatch.step_id.to_string(),
            dispatch.attempt,
            dispatch.worker_task.clone(),
        ));
        if dispatch.worker_task == "Broken step" {
            Ok(failed_result(dispatch, "disk on fire"))
        } else if dispatch.step_id == StepId::from("step-1") {
            Ok(success_result(
                dispatch,
                vec![FileChange {
                    path: "src/one".to_owned(),
                    content: Some("1\n".to_owned()),
                }],
            ))
        } else {
            Ok(success_result(
                dispatch,
                vec![FileChange {
                    path: "src/two".to_owned(),
                    content: Some("2\n".to_owned()),
                }],
            ))
        }
    });
    conductor.set_worker(worker);

    let first = conductor.execute_ready_steps().unwrap();
    assert_eq!(first.len(), 2);
    assert!(first[0].passed);
    assert!(!first[1].passed);
    assert_eq!(conductor.session().state(), SessionState::Replanning);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        StepState::Completed
    );
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-2")),
        StepState::Replanning
    );

    // Replanning is allowed from REPLANNING and receives prior execution evidence.
    let revised = conductor.plan("Build thing", &context()).unwrap();
    assert_eq!(revised.plans.len(), 1);
    assert_eq!(
        conductor.session().state(),
        SessionState::AwaitingPlanApproval
    );
    let requests = conductor.manager().requests();
    assert_eq!(requests.len(), 2);
    let prior = &requests[1].prior_attempts;
    assert!(!prior.is_empty(), "execution evidence was not sent");
    assert!(
        prior
            .iter()
            .any(|attempt| attempt.step_id == Some(StepId::from("step-1"))
                && attempt.outcome == AttemptOutcome::Success),
        "completed step evidence missing: {prior:?}"
    );
    assert!(
        prior.iter().any(|attempt| {
            attempt.step_id == Some(StepId::from("step-2"))
                && attempt.outcome == AttemptOutcome::Failed
                && (attempt.summary.contains("disk on fire")
                    || attempt.summary.contains("escalation"))
        }),
        "failed step evidence missing: {prior:?}"
    );
    assert!(
        prior.iter().any(|attempt| attempt.summary.contains("evt-")),
        "event references missing: {prior:?}"
    );

    // A revised plan is not executable until it is explicitly approved.
    let error = conductor.execute_next_step().unwrap_err();
    assert!(
        error.to_string().contains("AWAITING_PLAN_APPROVAL"),
        "{error}"
    );

    conductor.approve(&PlanId::from("plan-1"), 2).unwrap();
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        StepState::Completed,
        "unchanged completed step should be preserved"
    );
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-2")),
        StepState::Pending
    );
    let events = conductor.session().events().unwrap();
    assert!(events.iter().any(|event| {
        event.event_type == EventType::StepStateChanged
            && event.payload["step_id"] == json!("step-1")
            && event.payload["preserved"] == json!(true)
    }));

    calls.lock().unwrap().clear();
    let second = conductor.execute_ready_steps().unwrap();
    assert_eq!(second.len(), 1, "{second:?}");
    assert!(second[0].passed);
    assert_eq!(second[0].step_id, StepId::from("step-2"));
    assert_eq!(conductor.session().state(), SessionState::Completed);
    assert_eq!(
        *calls.lock().unwrap(),
        vec![("step-2".to_owned(), 2, "Fixed step".to_owned())]
    );
}

#[test]
fn only_unchanged_completed_steps_are_preserved() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![
        planning_result(
            1,
            vec![
                step("keep", vec![], "Keep", "true", 0),
                step("rework", vec![], "Old rework", "true", 0),
                step("boom", vec!["rework"], "Boom", "true", 0),
            ],
        ),
        planning_result(
            2,
            vec![
                step("keep", vec![], "Keep", "true", 0),
                step("rework", vec![], "New rework", "true", 0),
                step("boom", vec!["rework"], "Boom", "true", 0),
            ],
        ),
    ]);
    let mut conductor = start_with(&root, manager);
    conductor.plan("Build thing", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let calls = Arc::new(Mutex::new(Vec::<(String, u32)>::new()));
    let worker_calls = Arc::clone(&calls);
    let worker = FakeWorker::new(move |dispatch| {
        worker_calls
            .lock()
            .unwrap()
            .push((dispatch.step_id.to_string(), dispatch.plan_version));
        if dispatch.worker_task == "Boom" && dispatch.plan_version == 1 {
            Ok(failed_result(dispatch, "cannot boom"))
        } else {
            Ok(success_result(dispatch, Vec::new()))
        }
    });
    conductor.set_worker(worker);

    let first = conductor.execute_ready_steps().unwrap();
    assert_eq!(first.len(), 3);
    assert_eq!(
        conductor.session().step_state(&StepId::from("keep")),
        StepState::Completed
    );
    assert_eq!(
        conductor.session().step_state(&StepId::from("rework")),
        StepState::Completed
    );
    assert_eq!(conductor.session().state(), SessionState::Replanning);

    conductor.plan("Build thing", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 2).unwrap();
    assert_eq!(
        conductor.session().step_state(&StepId::from("keep")),
        StepState::Completed
    );
    assert_eq!(
        conductor.session().step_state(&StepId::from("rework")),
        StepState::Pending
    );

    calls.lock().unwrap().clear();
    let second = conductor.execute_ready_steps().unwrap();
    let executed: Vec<String> = second
        .iter()
        .map(|execution| execution.step_id.to_string())
        .collect();
    assert_eq!(executed, vec!["rework", "boom"]);
    assert!(
        !calls.lock().unwrap().iter().any(|(step, _)| step == "keep"),
        "preserved step `keep` was re-dispatched"
    );
    assert_eq!(conductor.session().state(), SessionState::Completed);
}

// ---------------------------------------------------------------------------
// Human questions, pause/resume, and summary restoration
// ---------------------------------------------------------------------------

#[test]
fn human_question_pauses_until_answered_then_resumes() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(
        1,
        vec![step(
            "step-1",
            vec![],
            "Ask human",
            "grep -q forty-two src/main.rs",
            1,
        )],
    )]);
    let mut conductor = start_with(&root, manager);
    conductor.plan("Build thing", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let calls = Arc::new(Mutex::new(Vec::new()));
    let worker_calls = Arc::clone(&calls);
    let worker = FakeWorker::new(move |dispatch| {
        worker_calls.lock().unwrap().push(dispatch.attempt);
        if dispatch.attempt == 1 {
            let mut result = success_result(dispatch, Vec::new());
            result.status = WorkerStatus::NeedsHuman;
            result.question = Some("What value should be written?".to_owned());
            Ok(result)
        } else {
            let answer_in_context = dispatch.context.iter().any(|item| {
                item.content.contains("Human answer") && item.content.contains("forty-two")
            });
            assert!(answer_in_context, "context: {:?}", dispatch.context);
            Ok(success_result(
                dispatch,
                vec![FileChange {
                    path: "src/main.rs".to_owned(),
                    content: Some("fn main() { println!(\"forty-two\"); }\n".to_owned()),
                }],
            ))
        }
    });
    conductor.set_worker(worker);

    let first = conductor.execute_ready_steps().unwrap();
    assert_eq!(first.len(), 1);
    assert!(!first[0].passed);
    assert_eq!(conductor.session().state(), SessionState::AwaitingHuman);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        StepState::Paused
    );
    assert!(conductor.session().pending_question().is_some());
    let question = conductor
        .session()
        .pending_human_question()
        .unwrap()
        .expect("pending question");
    assert_eq!(question.text, "What value should be written?");
    assert!(question.blocking);
    let events = conductor.session().events().unwrap();
    let question_event = events
        .iter()
        .find(|event| event.event_type == EventType::HumanQuestion)
        .expect("human question event");
    let recorded = HumanQuestion::from_json_value(&question_event.payload).unwrap();
    assert_eq!(recorded.question_id, question.question_id);

    let error = conductor.resume().unwrap_err();
    assert!(error.to_string().contains("pending"), "{error}");

    conductor.answer_human("forty-two").unwrap();
    assert!(conductor.session().pending_question().is_none());
    let events = conductor.session().events().unwrap();
    let answer_event = events
        .iter()
        .rev()
        .find(|event| event.event_type == EventType::HumanAnswer)
        .expect("human answer event");
    assert_eq!(answer_event.payload["text"], json!("forty-two"));
    assert_eq!(
        answer_event.payload["question_id"],
        json!(question.question_id.to_string())
    );

    conductor.resume().unwrap();
    assert_eq!(conductor.session().state(), SessionState::Executing);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        StepState::Ready
    );
    let second = conductor.execute_ready_steps().unwrap();
    assert_eq!(second.len(), 1);
    assert!(second[0].passed);
    assert_eq!(second[0].attempt, 2);
    assert_eq!(*calls.lock().unwrap(), vec![1, 2]);
    assert_eq!(conductor.session().state(), SessionState::Completed);
}

#[test]
fn manual_pause_resume_and_summary_restore() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(
        1,
        vec![
            step("step-1", vec![], "First", "true", 0),
            step("step-2", vec!["step-1"], "Second", "true", 0),
        ],
    )]);
    let mut conductor = start_with(&root, manager);
    conductor.plan("Build thing", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();
    conductor.set_worker(FakeWorker::new(|dispatch| {
        Ok(success_result(dispatch, Vec::new()))
    }));
    let first = conductor.execute_step(&StepId::from("step-1")).unwrap();
    assert!(first.passed);
    conductor.pause("taking a break").unwrap();
    assert_eq!(conductor.session().state(), SessionState::Paused);

    let session_id = conductor.session().id().clone();
    let paths = ProjectPaths::new(&root);
    let summary_path = paths.summary_path(&session_id);
    let summary = fs::read_to_string(&summary_path).expect("summary.md written");
    assert!(summary.contains(&session_id.to_string()), "{summary}");
    assert!(summary.contains("State: PAUSED"), "{summary}");
    assert!(summary.contains("Active plan: plan-1 v1"), "{summary}");
    assert!(summary.contains("step-1: COMPLETED"), "{summary}");
    assert!(summary.contains("step-2: PENDING"), "{summary}");
    assert!(summary.contains("evt-"), "{summary}");
    assert!(summary.contains("state.json"), "{summary}");
    drop(conductor);

    let mut restored = Conductor::open(
        ProjectPaths::new(&root),
        session_id.clone(),
        FakeManager::new(vec![]),
        ExecutionMode::Execute,
    )
    .unwrap();
    assert_eq!(restored.session().state(), SessionState::Paused);
    assert_eq!(
        restored
            .session()
            .active_plan()
            .map(|plan| (plan.plan_id.clone(), plan.version)),
        Some((PlanId::from("plan-1"), 1))
    );
    assert_eq!(
        restored.session().step_state(&StepId::from("step-1")),
        StepState::Completed
    );
    assert_eq!(
        restored.session().step_state(&StepId::from("step-2")),
        StepState::Pending
    );
    assert_eq!(restored.session().summary().unwrap(), summary);
    assert!(restored.session().task().unwrap().is_some());

    let calls = Arc::new(Mutex::new(Vec::new()));
    let worker_calls = Arc::clone(&calls);
    restored.set_worker(FakeWorker::new(move |dispatch| {
        worker_calls
            .lock()
            .unwrap()
            .push(dispatch.step_id.to_string());
        Ok(success_result(dispatch, Vec::new()))
    }));
    let error = restored.execute_next_step().unwrap_err();
    assert!(error.to_string().contains("PAUSED"), "{error}");
    restored.resume().unwrap();
    assert_eq!(restored.session().state(), SessionState::Executing);
    let executions = restored.execute_ready_steps().unwrap();
    assert_eq!(executions.len(), 1);
    assert_eq!(executions[0].step_id, StepId::from("step-2"));
    assert_eq!(*calls.lock().unwrap(), vec!["step-2"]);
    assert_eq!(restored.session().state(), SessionState::Completed);
}

#[test]
fn plan_with_no_plans_records_a_pending_human_question() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![
        no_plans(),
        planning_result(1, vec![step("step-1", vec![], "Do work", "true", 0)]),
    ]);
    let mut conductor = start_with(&root, manager);
    let result = conductor.plan("Build thing", &context()).unwrap();
    assert!(result.plans.is_empty());
    assert_eq!(conductor.session().state(), SessionState::AwaitingHuman);
    let question_id = conductor
        .session()
        .pending_question()
        .cloned()
        .expect("pending question");
    let question = conductor
        .session()
        .pending_human_question()
        .unwrap()
        .expect("question payload");
    assert_eq!(question.question_id, question_id);
    assert_eq!(question.text, "The target module is not in context");
    assert!(question.context.contains("src/lib.rs"));

    conductor
        .answer_human("src/lib.rs is the missing module")
        .unwrap();
    assert!(conductor.session().pending_question().is_none());
    let summary = conductor.session().summary().unwrap();
    assert!(summary.contains("Pending question: none"), "{summary}");

    let result = conductor.plan("Build thing", &context()).unwrap();
    assert_eq!(result.plans.len(), 1);
    assert_eq!(
        conductor.session().state(),
        SessionState::AwaitingPlanApproval
    );
    assert!(conductor.session().pending_question().is_none());
}

#[test]
fn summary_is_restored_when_reopening_an_awaiting_human_session() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![no_plans()]);
    let mut conductor = start_with(&root, manager);
    conductor.plan("Build thing", &context()).unwrap();
    let session_id: SessionId = conductor.session().id().clone();
    let question_id = conductor.session().pending_question().cloned().unwrap();
    drop(conductor);

    let reopened = Session::open(ProjectPaths::new(&root), session_id).expect("reopen session");
    assert_eq!(reopened.state(), SessionState::AwaitingHuman);
    assert_eq!(reopened.pending_question(), Some(&question_id));
    let question = reopened.pending_human_question().unwrap().unwrap();
    assert_eq!(question.question_id, question_id);
    let summary = reopened.summary().unwrap();
    assert!(summary.contains("State: AWAITING_HUMAN"), "{summary}");
    assert!(summary.contains(&question_id.to_string()), "{summary}");
}
