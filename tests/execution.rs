//! Phase 3 execution tests: context materialisation, scope enforcement,
//! single-step dispatch, WorkerResult validation, and verification.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;
use yvibe::config::ContextPackage;
use yvibe::model::{
    ContextItem, ContextItemKind, EventType, FileChange, PlanRequest, PlanningResult,
    WorkerDispatch, WorkerResult, WorkerStatus,
};
use yvibe::{
    Conductor, Contract, EditScope, ExecutionMode, ManagerAdapter, PlanId, ProjectPaths,
    SessionState, StepExecution, StepId, VerificationOptions, WorkerAdapter,
};

struct FakeManager {
    results: RefCell<VecDeque<PlanningResult>>,
}

impl FakeManager {
    fn new(results: Vec<PlanningResult>) -> Self {
        Self {
            results: RefCell::new(results.into()),
        }
    }
}

impl ManagerAdapter for FakeManager {
    fn propose(&self, request: &PlanRequest) -> yvibe::Result<PlanningResult> {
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

fn step(verification_command: &str, context_refs: Value) -> Value {
    json!({
        "id": "step-1",
        "worker_task": "Update src/main.rs",
        "worker_model_hint": "default",
        "context_refs": context_refs,
        "done_when": "src/main.rs contains done",
        "verify": "mechanical",
        "verification_criterion": "verification command exits 0",
        "verification_command": verification_command,
        "depends_on": [],
        "max_retries": 1,
        "scope": {"allow_edit": ["src/"], "deny_edit": ["src/secret.rs"]}
    })
}

fn planning_result(step: Value) -> PlanningResult {
    PlanningResult::from_json_value(&json!({
        "task_id": "placeholder-task",
        "status": "plans_proposed",
        "plans": [{
            "plan_id": "plan-1",
            "version": 1,
            "title": "Implement the change",
            "summary": "Change one file",
            "goal": "Make the change",
            "approach": "Edit directly",
            "steps": [step],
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

fn repo() -> TempDir {
    let directory = tempfile::tempdir().unwrap();
    fs::create_dir_all(directory.path().join("src")).unwrap();
    fs::write(directory.path().join("src/main.rs"), "fn main() {}\n").unwrap();
    fs::write(
        directory.path().join("src/secret.rs"),
        "pub const SECRET: u32 = 1;\n",
    )
    .unwrap();
    fs::write(directory.path().join("README.md"), "demo\n").unwrap();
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
        summary: "updated main".to_owned(),
        diff: "diff --git a/src/main.rs b/src/main.rs".to_owned(),
        changes,
        checks_run: Vec::new(),
        context_request: None,
        question: None,
        error: None,
    }
}

fn execute(conductor: &mut Conductor<FakeManager>, worker: FakeWorker) -> StepExecution {
    conductor.set_worker(worker);
    conductor.execute_next_step().expect("execute step")
}

#[test]
fn approved_step_is_applied_and_verified_before_completion() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "grep -q done src/main.rs",
        json!([{"kind": "file", "path": "src/main.rs"}, {"kind": "note", "text": "Make it print done."}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();
    assert_eq!(conductor.session().state(), SessionState::Executing);

    let worker = FakeWorker::new(|dispatch| {
        assert_eq!(dispatch.context.len(), 2);
        assert!(dispatch.context[0].content.contains("fn main"));
        assert_eq!(dispatch.context[1].content, "Make it print done.");
        Ok(success_result(
            dispatch,
            vec![FileChange {
                path: "src/main.rs".to_owned(),
                content: Some("fn main() { println!(\"done\"); }\n".to_owned()),
            }],
        ))
    });
    let execution = execute(&mut conductor, worker);

    assert!(execution.passed, "{:?}", execution.failure_reason);
    assert_eq!(conductor.session().state(), SessionState::Completed);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        yvibe::StepState::Completed
    );
    assert!(
        fs::read_to_string(root.join("src/main.rs"))
            .unwrap()
            .contains("done")
    );
    assert_eq!(execution.applied_changes.len(), 1);
    assert!(execution.verification.as_ref().unwrap().passed);

    let events = conductor.session().events().unwrap();
    let types: Vec<EventType> = events.iter().map(|event| event.event_type).collect();
    assert!(types.contains(&EventType::ContextAdded));
    assert!(types.contains(&EventType::WorkerDispatched));
    assert!(types.contains(&EventType::WorkerResult));
    assert!(types.contains(&EventType::VerificationResult));
    assert_eq!(types.last(), Some(&EventType::SessionCompleted));

    let dispatch_event = events
        .iter()
        .find(|event| event.event_type == EventType::WorkerDispatched)
        .unwrap();
    let recorded = WorkerDispatch::from_json_value(&dispatch_event.payload).unwrap();
    assert_eq!(recorded.attempt, 1);
    assert_eq!(recorded.plan_id, PlanId::from("plan-1"));
}

#[test]
fn failed_verification_prevents_completion() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "grep -q impossible src/main.rs",
        json!([{"kind": "file", "path": "src/main.rs"}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let worker = FakeWorker::new(|dispatch| {
        Ok(success_result(
            dispatch,
            vec![FileChange {
                path: "src/main.rs".to_owned(),
                content: Some("fn main() { println!(\"done\"); }\n".to_owned()),
            }],
        ))
    });
    let execution = execute(&mut conductor, worker);

    assert!(!execution.passed);
    assert!(execution.failure_reason.is_some());
    assert_eq!(conductor.session().state(), SessionState::Paused);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        yvibe::StepState::Failed
    );
    let events = conductor.session().events().unwrap();
    assert!(
        !events
            .iter()
            .any(|event| event.event_type == EventType::SessionCompleted)
    );
    let verification = events
        .iter()
        .rev()
        .find(|event| event.event_type == EventType::VerificationResult)
        .unwrap();
    assert_eq!(verification.payload["passed"], json!(false));
}

#[test]
fn out_of_scope_change_is_rejected_without_writing() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "test -f verification-ran",
        json!([{"kind": "file", "path": "src/main.rs"}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let worker = FakeWorker::new(|dispatch| {
        Ok(success_result(
            dispatch,
            vec![
                FileChange {
                    path: "src/main.rs".to_owned(),
                    content: Some("fn main() { println!(\"done\"); }\n".to_owned()),
                },
                FileChange {
                    path: "README.md".to_owned(),
                    content: Some("changed\n".to_owned()),
                },
            ],
        ))
    });
    let execution = execute(&mut conductor, worker);

    assert!(!execution.passed);
    assert!(
        execution
            .failure_reason
            .as_deref()
            .unwrap()
            .contains("outside the approved edit scope")
    );
    // Nothing is written when any change violates scope.
    assert_eq!(
        fs::read_to_string(root.join("src/main.rs")).unwrap(),
        "fn main() {}\n"
    );
    assert_eq!(
        fs::read_to_string(root.join("README.md")).unwrap(),
        "demo\n"
    );
    assert!(!root.join("verification-ran").exists());
    assert_eq!(conductor.session().state(), SessionState::Paused);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        yvibe::StepState::Failed
    );
}

#[test]
fn denied_path_wins_over_allowed_prefix() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "true",
        json!([{"kind": "file", "path": "src/main.rs"}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let worker = FakeWorker::new(|dispatch| {
        Ok(success_result(
            dispatch,
            vec![FileChange {
                path: "src/secret.rs".to_owned(),
                content: Some("pub const SECRET: u32 = 2;\n".to_owned()),
            }],
        ))
    });
    let execution = execute(&mut conductor, worker);
    assert!(!execution.passed);
    assert_eq!(
        fs::read_to_string(root.join("src/secret.rs")).unwrap(),
        "pub const SECRET: u32 = 1;\n"
    );
}

#[test]
fn mismatched_worker_result_is_rejected() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "true",
        json!([{"kind": "file", "path": "src/main.rs"}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let worker = FakeWorker::new(|dispatch| {
        let mut result = success_result(dispatch, Vec::new());
        result.step_id = StepId::from("step-other");
        Ok(result)
    });
    conductor.set_worker(worker);
    let error = conductor
        .execute_next_step()
        .expect_err("correlation must fail");
    assert!(matches!(error, yvibe::Error::Semantic { .. }));
    assert_eq!(conductor.session().state(), SessionState::Paused);
    assert_eq!(
        conductor.session().step_state(&StepId::from("step-1")),
        yvibe::StepState::Failed
    );
    let events = conductor.session().events().unwrap();
    assert!(
        !events
            .iter()
            .any(|event| event.event_type == EventType::WorkerResult)
    );
}

#[test]
fn worker_failure_status_does_not_complete() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "true",
        json!([{"kind": "file", "path": "src/main.rs"}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();

    let worker = FakeWorker::new(|dispatch| {
        let mut result = success_result(dispatch, Vec::new());
        result.status = WorkerStatus::Failed;
        result.error = Some("could not determine the desired output".to_owned());
        Ok(result)
    });
    let execution = execute(&mut conductor, worker);
    assert!(!execution.passed);
    assert!(execution.applied_changes.is_empty());
    assert_eq!(conductor.session().state(), SessionState::Paused);
}

#[test]
fn dispatch_requires_exact_approval_and_matching_scope() {
    let directory = repo();
    let root = directory.path().to_path_buf();
    let manager = FakeManager::new(vec![planning_result(step(
        "true",
        json!([{"kind": "file", "path": "src/main.rs"}]),
    ))]);
    let (mut conductor, _task) = Conductor::start(
        ProjectPaths::new(&root),
        manager,
        "Update main",
        &root,
        ExecutionMode::Execute,
    )
    .unwrap();
    conductor.plan("Update main", &context()).unwrap();
    let task_id = conductor.session().task_id().cloned().unwrap();
    let dispatch = WorkerDispatch {
        task_id,
        session_id: conductor.session().id().clone(),
        plan_id: PlanId::from("plan-1"),
        plan_version: 1,
        step_id: StepId::from("step-1"),
        attempt: 1,
        worker_task: "Update src/main.rs".to_owned(),
        context: Vec::new(),
        done_when: "src/main.rs contains done".to_owned(),
        verification_criterion: "verification command exits 0".to_owned(),
        scope: EditScope {
            allow_edit: vec!["src/".to_owned()],
            deny_edit: vec!["src/secret.rs".to_owned()],
        },
    };
    // Not approved yet.
    assert!(conductor.dispatch_worker(&dispatch).is_err());
    conductor.approve(&PlanId::from("plan-1"), 1).unwrap();
    conductor.dispatch_worker(&dispatch).unwrap();

    let wrong_scope = WorkerDispatch {
        scope: EditScope {
            allow_edit: vec!["README.md".to_owned()],
            deny_edit: vec![],
        },
        ..dispatch
    };
    assert!(conductor.dispatch_worker(&wrong_scope).is_err());
}

// ---------------------------------------------------------------------------
// Materialisation
// ---------------------------------------------------------------------------

#[test]
fn context_refs_are_materialised_literally() {
    let directory = repo();
    let root = directory.path();
    let events = vec![];
    let refs = vec![
        yvibe::ContextRef::File {
            path: "src/main.rs".to_owned(),
            lines: None,
        },
        yvibe::ContextRef::File {
            path: "src/main.rs".to_owned(),
            lines: Some([1, 1]),
        },
        yvibe::ContextRef::Note {
            text: "A note".to_owned(),
        },
        yvibe::ContextRef::Symbol {
            path: "src/main.rs".to_owned(),
            name: "main".to_owned(),
        },
    ];
    let items = yvibe::materialize_context(root, &refs, &events).unwrap();
    assert_eq!(items.len(), 4);
    assert_eq!(items[0].content, "fn main() {}\n");
    assert_eq!(items[1].content, "fn main() {}\n");
    assert_eq!(items[1].lines, Some(vec![1, 1]));
    assert_eq!(items[2].content, "A note");
    assert_eq!(items[3].kind, yvibe::DispatchContextKind::Symbol);
    assert!(items[3].content.contains("fn main"));
    let hash = yvibe::context_hash(&items).unwrap();
    assert!(hash.starts_with("sha256:"));
    assert_eq!(hash, yvibe::context_hash(&items).unwrap());
}

#[test]
fn context_materialisation_rejects_escape_and_missing_file() {
    let directory = repo();
    let root = directory.path();
    let missing = yvibe::materialize_context(
        root,
        &[yvibe::ContextRef::File {
            path: "../outside.rs".to_owned(),
            lines: None,
        }],
        &[],
    );
    assert!(missing.is_err());

    let missing = yvibe::materialize_context(
        root,
        &[yvibe::ContextRef::File {
            path: "src/missing.rs".to_owned(),
            lines: None,
        }],
        &[],
    );
    assert!(missing.is_err());

    let missing_symbol = yvibe::materialize_context(
        root,
        &[yvibe::ContextRef::Symbol {
            path: "src/main.rs".to_owned(),
            name: "does_not_exist".to_owned(),
        }],
        &[],
    );
    assert!(missing_symbol.is_err());
}

#[test]
fn artifact_context_resolves_session_event() {
    use chrono::Utc;
    use yvibe::model::SessionEvent;
    use yvibe::{EventId, SessionId};

    let event = SessionEvent {
        event_id: EventId::from_seq(3),
        session_id: SessionId::from("sess-1"),
        timestamp: Utc::now(),
        event_type: EventType::ContextAdded,
        payload: json!({"fact": "from history"}),
    };
    let items = yvibe::materialize_context(
        tempfile::tempdir().unwrap().path(),
        &[yvibe::ContextRef::Artifact {
            reference: "evt-00000003".to_owned(),
        }],
        &[event],
    )
    .unwrap();
    assert_eq!(items.len(), 1);
    assert!(items[0].content.contains("from history"));
}

// ---------------------------------------------------------------------------
// Scope and verification helpers
// ---------------------------------------------------------------------------

#[test]
fn glob_scope_matching_is_segment_aware() {
    assert!(yvibe::glob_matches("src/main.rs", "src/**"));
    assert!(yvibe::glob_matches("src/a/b.rs", "src/**/*.rs"));
    assert!(yvibe::glob_matches("src/main.rs", "src/*.rs"));
    assert!(!yvibe::glob_matches("src/a/main.rs", "src/*.rs"));
    assert!(yvibe::glob_matches("src/main.rs", "src/"));
    assert!(!yvibe::glob_matches("tests/main.rs", "src/**"));

    let scope = EditScope {
        allow_edit: vec!["src/**".to_owned()],
        deny_edit: vec!["src/generated/**".to_owned()],
    };
    assert!(yvibe::is_path_allowed(&scope, "src/main.rs"));
    assert!(!yvibe::is_path_allowed(&scope, "src/generated/x.rs"));
    assert!(!yvibe::is_path_allowed(&scope, "README.md"));
    assert!(!yvibe::is_path_allowed(&scope, "../../etc/passwd"));
}

#[test]
fn apply_changes_creates_updates_and_deletes() {
    let directory = repo();
    let root = directory.path();
    let scope = EditScope {
        allow_edit: vec!["src/**".to_owned()],
        deny_edit: vec![],
    };
    let applied = yvibe::apply_changes(
        root,
        &scope,
        &[
            FileChange {
                path: "src/new.rs".to_owned(),
                content: Some("pub fn new() {}\n".to_owned()),
            },
            FileChange {
                path: "src/main.rs".to_owned(),
                content: Some("fn main() { let _ = 1; }\n".to_owned()),
            },
            FileChange {
                path: "src/secret.rs".to_owned(),
                content: None,
            },
        ],
    )
    .unwrap();
    assert_eq!(applied.len(), 3);
    assert!(root.join("src/new.rs").exists());
    assert!(!root.join("src/secret.rs").exists());
    assert!(
        fs::read_to_string(root.join("src/main.rs"))
            .unwrap()
            .contains("let _ = 1")
    );
}

#[cfg(unix)]
#[test]
fn apply_changes_rejects_symlink_escape() {
    use std::os::unix::fs::symlink;

    let directory = repo();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("secret.txt");
    fs::write(&target, "before").unwrap();
    symlink(&target, directory.path().join("src/link.rs")).unwrap();
    let scope = EditScope {
        allow_edit: vec!["src/**".to_owned()],
        deny_edit: vec![],
    };
    let error = yvibe::apply_changes(
        directory.path(),
        &scope,
        &[FileChange {
            path: "src/link.rs".to_owned(),
            content: Some("after".to_owned()),
        }],
    )
    .unwrap_err();
    assert!(error.to_string().contains("symlink"), "{error}");
    assert_eq!(fs::read_to_string(&target).unwrap(), "before");
}

#[test]
fn verification_command_reports_pass_failure_and_timeout() {
    let directory = repo();
    let root = directory.path();
    let pass = yvibe::run_verification(root, "echo ok", &VerificationOptions::default()).unwrap();
    assert!(pass.passed);
    assert_eq!(pass.exit_code, 0);
    assert!(pass.output_tail.contains("ok"));

    let fail = yvibe::run_verification(
        root,
        "echo bad >&2; exit 7",
        &VerificationOptions::default(),
    )
    .unwrap();
    assert!(!fail.passed);
    assert_eq!(fail.exit_code, 7);
    assert!(fail.output_tail.contains("bad"));

    let timed_out = yvibe::run_verification(
        root,
        "sleep 5",
        &VerificationOptions {
            timeout: Duration::from_millis(50),
            max_output_bytes: 100,
        },
    )
    .unwrap();
    assert!(!timed_out.passed);
    assert!(timed_out.timed_out);
}

#[test]
fn worker_result_schema_requires_valid_change_fields() {
    let mut value = json!({
        "task_id": "task-1",
        "plan_id": "plan-1",
        "plan_version": 1,
        "step_id": "step-1",
        "status": "success",
        "summary": "done",
        "diff": "",
        "changes": [{"path": "../escape.rs", "content": "x"}],
        "checks_run": [],
        "context_request": null,
        "question": null,
        "error": null
    });
    let error = WorkerResult::from_json_value(&value).unwrap_err();
    assert!(error.to_string().contains("repository-relative"), "{error}");

    value["changes"] = json!([
        {"path": "src/main.rs", "content": "fn main() {}\n"},
        {"path": "src/main.rs", "content": null}
    ]);
    let error = WorkerResult::from_json_value(&value).unwrap_err();
    assert!(
        error.to_string().contains("duplicate change path"),
        "{error}"
    );
}
