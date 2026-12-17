//! State-machine tests for session and step transitions.

use yvibe::{SessionState, StepState};

#[test]
fn session_happy_path_is_allowed() {
    let path = [
        SessionState::New,
        SessionState::GatheringContext,
        SessionState::Planning,
        SessionState::AwaitingPlanApproval,
        SessionState::Executing,
        SessionState::Verifying,
        SessionState::Completed,
    ];
    for pair in path.windows(2) {
        pair[0]
            .transition(pair[1])
            .unwrap_or_else(|error| panic!("{error}"));
    }
    assert!(SessionState::Completed.is_terminal());
}

#[test]
fn session_pause_resume_and_replan_are_allowed() {
    let paused = SessionState::Executing
        .transition(SessionState::Paused)
        .unwrap();
    assert_eq!(paused, SessionState::Paused);
    paused.transition(SessionState::Executing).unwrap();

    let replanning = SessionState::Executing
        .transition(SessionState::Replanning)
        .unwrap();
    replanning
        .transition(SessionState::AwaitingPlanApproval)
        .unwrap()
        .transition(SessionState::Executing)
        .unwrap();

    SessionState::AwaitingHuman
        .transition(SessionState::Executing)
        .unwrap();
}

#[test]
fn session_rejection_can_return_to_planning() {
    SessionState::AwaitingPlanApproval
        .transition(SessionState::Rejected)
        .unwrap()
        .transition(SessionState::Planning)
        .unwrap();
}

#[test]
fn session_invalid_transitions_are_rejected() {
    assert!(
        SessionState::New
            .transition(SessionState::Executing)
            .is_err()
    );
    assert!(
        SessionState::GatheringContext
            .transition(SessionState::AwaitingPlanApproval)
            .is_err()
    );
    assert!(
        SessionState::Completed
            .transition(SessionState::Planning)
            .is_err()
    );
    assert!(
        SessionState::AwaitingPlanApproval
            .transition(SessionState::Verifying)
            .is_err()
    );
}

#[test]
fn step_happy_path_and_retry_path_are_allowed() {
    let path = [
        StepState::Pending,
        StepState::Ready,
        StepState::Dispatched,
        StepState::Verifying,
        StepState::Completed,
    ];
    for pair in path.windows(2) {
        pair[0]
            .transition(pair[1])
            .unwrap_or_else(|error| panic!("{error}"));
    }
    assert!(StepState::Completed.is_terminal());

    let retrying = StepState::Verifying
        .transition(StepState::Failed)
        .unwrap()
        .transition(StepState::Retrying)
        .unwrap();
    retrying.transition(StepState::Dispatched).unwrap();
}

#[test]
fn step_needs_context_and_replan_paths_are_allowed() {
    StepState::Dispatched
        .transition(StepState::NeedsContext)
        .unwrap()
        .transition(StepState::Ready)
        .unwrap();

    StepState::Retrying
        .transition(StepState::Replanning)
        .unwrap()
        .transition(StepState::Pending)
        .unwrap();
}

#[test]
fn step_invalid_transitions_are_rejected() {
    assert!(StepState::Pending.transition(StepState::Completed).is_err());
    assert!(StepState::Ready.transition(StepState::Verifying).is_err());
    assert!(
        StepState::Completed
            .transition(StepState::Dispatched)
            .is_err()
    );
    assert!(
        StepState::NeedsContext
            .transition(StepState::Dispatched)
            .is_err()
    );
}

#[test]
fn states_serialise_with_documented_names() {
    assert_eq!(
        serde_json::to_string(&SessionState::GatheringContext).unwrap(),
        "\"GATHERING_CONTEXT\""
    );
    assert_eq!(
        serde_json::to_string(&SessionState::AwaitingPlanApproval).unwrap(),
        "\"AWAITING_PLAN_APPROVAL\""
    );
    assert_eq!(
        serde_json::to_string(&StepState::NeedsContext).unwrap(),
        "\"NEEDS_CONTEXT\""
    );
}
