//! Session persistence and append-only event-log tests.

use std::fs::OpenOptions;
use std::io::Write;

use chrono::Utc;
use serde_json::json;
use tempfile::TempDir;
use yvibe::model::{ApprovalDecision, EventType, PlanApproval, SessionEvent};
use yvibe::{Error, EventLog, PlanId, ProjectPaths, Session, SessionId, SessionState};

fn new_session() -> (TempDir, Session) {
    let directory = tempfile::tempdir().expect("temp dir");
    let paths = ProjectPaths::new(directory.path());
    let session = Session::create_with_id(paths, SessionId::from("sess-test")).expect("create");
    (directory, session)
}

#[test]
fn begin_task_records_and_persists() {
    let (directory, mut session) = new_session();
    let task = session
        .begin_task("Add a feature", "/repo", vec!["notes.md".into()])
        .expect("begin task");

    assert_eq!(session.state(), SessionState::GatheringContext);
    assert_eq!(session.task_id(), Some(&task.task_id));

    let events = session.events().expect("events");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].event_type, EventType::TaskReceived);
    assert_eq!(events[0].event_id.as_str(), "evt-00000000");

    let reopened =
        Session::open(ProjectPaths::new(directory.path()), session.id().clone()).expect("reopen");
    assert_eq!(reopened.state(), SessionState::GatheringContext);
    assert_eq!(reopened.task_id(), Some(&task.task_id));
    assert_eq!(reopened.events().unwrap().len(), 1);
}

#[test]
fn event_sequence_continues_after_reopen() {
    let (directory, mut session) = new_session();
    session.begin_task("Task", "/repo", vec![]).unwrap();
    session.record_human_answer("yes").unwrap();
    drop(session);

    let mut reopened = Session::open(
        ProjectPaths::new(directory.path()),
        SessionId::from("sess-test"),
    )
    .unwrap();
    reopened.record_human_answer("again").unwrap();

    let ids: Vec<String> = reopened
        .events()
        .unwrap()
        .into_iter()
        .map(|event| event.event_id.to_string())
        .collect();
    assert_eq!(ids, vec!["evt-00000000", "evt-00000001", "evt-00000002"]);
}

#[test]
fn log_is_append_only() {
    let (_directory, mut session) = new_session();
    session.begin_task("Task", "/repo", vec![]).unwrap();

    let path = session.log_path().to_path_buf();
    let before = std::fs::read_to_string(&path).unwrap();
    session.record_human_answer("yes").unwrap();
    let after = std::fs::read_to_string(&path).unwrap();

    assert!(after.starts_with(&before), "existing bytes were rewritten");
    assert_eq!(after.lines().count(), 2);
}

#[test]
fn invalid_event_payload_is_rejected_before_write() {
    let (_directory, session) = new_session();
    let event = SessionEvent {
        event_id: yvibe::EventId::from_seq(0),
        session_id: session.id().clone(),
        timestamp: Utc::now(),
        event_type: EventType::PlanApproved,
        payload: json!({"bogus": true}),
    };

    let log = EventLog::new(session.log_path().to_path_buf());
    assert!(log.append(&event).is_err());
    assert_eq!(log.read_all().unwrap().len(), 0);
}

#[test]
fn corrupt_log_reports_the_line_number() {
    let (_directory, mut session) = new_session();
    session.begin_task("Task", "/repo", vec![]).unwrap();

    let mut file = OpenOptions::new()
        .append(true)
        .open(session.log_path())
        .unwrap();
    file.write_all(b"this is not json\n").unwrap();

    match session.events() {
        Err(Error::CorruptLog { line, .. }) => assert_eq!(line, 2),
        other => panic!("expected corrupt log error, got {other:?}"),
    }
}

#[test]
fn invalid_state_transition_is_not_persisted() {
    let (directory, mut session) = new_session();
    assert!(session.transition(SessionState::Executing).is_err());
    assert_eq!(session.state(), SessionState::New);

    drop(session);
    let reopened = Session::open(
        ProjectPaths::new(directory.path()),
        SessionId::from("sess-test"),
    )
    .unwrap();
    assert_eq!(reopened.state(), SessionState::New);
}

#[test]
fn begin_task_twice_is_rejected() {
    let (_directory, mut session) = new_session();
    session.begin_task("First", "/repo", vec![]).unwrap();
    assert!(session.begin_task("Second", "/repo", vec![]).is_err());
}

#[test]
fn plan_approval_event_type_follows_the_decision() {
    let (_directory, mut session) = new_session();
    session.begin_task("Task", "/repo", vec![]).unwrap();

    let approved = PlanApproval {
        task_id: session.task_id().unwrap().clone(),
        plan_id: PlanId::from("plan-a"),
        plan_version: 1,
        decision: ApprovalDecision::Approved,
        feedback: None,
        approved_at: Some(Utc::now()),
    };
    session.record_plan_approval(&approved).unwrap();

    let changes = PlanApproval {
        task_id: session.task_id().unwrap().clone(),
        plan_id: PlanId::from("plan-a"),
        plan_version: 1,
        decision: ApprovalDecision::ChangesRequested,
        feedback: Some("try another approach".into()),
        approved_at: None,
    };
    session.record_plan_approval(&changes).unwrap();

    let types: Vec<EventType> = session
        .events()
        .unwrap()
        .into_iter()
        .map(|event| event.event_type)
        .collect();
    assert_eq!(
        types,
        vec![
            EventType::TaskReceived,
            EventType::PlanApproved,
            EventType::PlanChangesRequested
        ]
    );
}

#[test]
fn approval_for_a_different_task_is_rejected() {
    let (_directory, mut session) = new_session();
    session.begin_task("Task", "/repo", vec![]).unwrap();

    let approval = PlanApproval {
        task_id: yvibe::TaskId::from("task-other"),
        plan_id: PlanId::from("plan-a"),
        plan_version: 1,
        decision: ApprovalDecision::Approved,
        feedback: None,
        approved_at: Some(Utc::now()),
    };
    assert!(session.record_plan_approval(&approval).is_err());
}

#[test]
fn path_unsafe_session_ids_are_rejected() {
    let directory = tempfile::tempdir().unwrap();
    let paths = ProjectPaths::new(directory.path());
    let error = Session::create_with_id(paths, SessionId::from("../escape")).unwrap_err();
    assert!(matches!(error, Error::Invalid(_)));
}

#[test]
fn state_for_the_wrong_session_is_rejected() {
    let directory = tempfile::tempdir().unwrap();
    let paths = ProjectPaths::new(directory.path());
    let session = Session::create_with_id(paths.clone(), SessionId::from("sess-a")).unwrap();
    drop(session);

    let from = paths.session_dir(&SessionId::from("sess-a"));
    let to = paths.session_dir(&SessionId::from("sess-b"));
    std::fs::rename(from, to).unwrap();

    let error = Session::open(paths, SessionId::from("sess-b")).unwrap_err();
    assert!(matches!(error, Error::CorruptState { .. }));
}

#[test]
fn missing_session_is_reported() {
    let directory = tempfile::tempdir().unwrap();
    let paths = ProjectPaths::new(directory.path());
    paths.ensure_layout().unwrap();
    let error = Session::open(paths, SessionId::from("sess-missing")).unwrap_err();
    assert!(matches!(error, Error::SessionNotFound(_)));
}
