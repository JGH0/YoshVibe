//! Session persistence and the Conductor's event-recording helpers.
//!
//! A session owns:
//!
//! - `state.json` — structured, resumable session state.
//! - `log.jsonl` — append-only authoritative history.
//!
//! Event IDs are deterministic per session (`evt-00000000`, ...) and are
//! re-derived from the log on open, so a crash between appending an event and
//! saving state cannot produce duplicate IDs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::contract::Contract;
use crate::error::{Error, Result};
use crate::event_log::EventLog;
use crate::ids::{EventId, PlanRef, QuestionId, SessionId, StepId, TaskId};
use crate::model::{
    ApprovalDecision, Escalation, EventType, HumanQuestion, Plan, PlanApproval, PlanRequest,
    PlanningResult, SessionEvent, Task, WorkerDispatch, WorkerResult,
};
use crate::project::ProjectPaths;
use crate::state::{SessionState, StepState};

/// Version of the on-disk `state.json` shape.
pub const STATE_SCHEMA_VERSION: u32 = 1;

/// Structured, resumable session state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionRecord {
    pub schema_version: u32,
    pub session_id: SessionId,
    pub task_id: Option<TaskId>,
    pub state: SessionState,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub active_plan: Option<PlanRef>,
    pub pending_question: Option<QuestionId>,
    /// Latest persisted state for each step of the active plan.
    #[serde(default)]
    pub steps: BTreeMap<StepId, StepState>,
}

/// A live Conductor session.
#[derive(Debug)]
pub struct Session {
    paths: ProjectPaths,
    record: SessionRecord,
    log: EventLog,
    next_event_seq: u64,
}

impl Session {
    /// Create a session with a fresh random ID.
    pub fn create(paths: ProjectPaths) -> Result<Self> {
        Self::create_with_id(paths, SessionId::new())
    }

    /// Create a session with a caller-supplied ID.
    pub fn create_with_id(paths: ProjectPaths, session_id: SessionId) -> Result<Self> {
        if !session_id.is_path_safe() {
            return Err(Error::Invalid(format!(
                "session id `{session_id}` is not safe to use as a path component"
            )));
        }

        paths.ensure_layout()?;

        if paths.state_path(&session_id).exists() {
            return Err(Error::Invalid(format!(
                "session `{session_id}` already exists"
            )));
        }

        fs::create_dir_all(paths.session_dir(&session_id))?;

        let now = Utc::now();
        let record = SessionRecord {
            schema_version: STATE_SCHEMA_VERSION,
            session_id: session_id.clone(),
            task_id: None,
            state: SessionState::New,
            created_at: now,
            updated_at: now,
            active_plan: None,
            pending_question: None,
            steps: BTreeMap::new(),
        };

        let log = EventLog::new(paths.log_path(&session_id));
        log.ensure_exists()?;

        let session = Self {
            paths,
            record,
            log,
            next_event_seq: 0,
        };
        session.save()?;
        Ok(session)
    }

    /// Open an existing session and validate its persisted state and log.
    pub fn open(paths: ProjectPaths, session_id: SessionId) -> Result<Self> {
        if !session_id.is_path_safe() {
            return Err(Error::Invalid(format!(
                "session id `{session_id}` is not safe to use as a path component"
            )));
        }

        let state_path = paths.state_path(&session_id);
        let bytes = match fs::read(&state_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(Error::SessionNotFound(session_id.to_string()));
            }
            Err(error) => return Err(error.into()),
        };

        let record: SessionRecord =
            serde_json::from_slice(&bytes).map_err(|error| Error::CorruptState {
                path: state_path.display().to_string(),
                message: error.to_string(),
            })?;

        if record.schema_version != STATE_SCHEMA_VERSION {
            return Err(Error::CorruptState {
                path: state_path.display().to_string(),
                message: format!("unsupported state schema version {}", record.schema_version),
            });
        }
        if record.session_id != session_id {
            return Err(Error::CorruptState {
                path: state_path.display().to_string(),
                message: format!(
                    "state belongs to session `{}`, not `{session_id}`",
                    record.session_id
                ),
            });
        }

        let log = EventLog::new(paths.log_path(&session_id));
        let events = log.read_all()?;
        for event in &events {
            if event.session_id != session_id {
                return Err(Error::CorruptState {
                    path: log.path().display().to_string(),
                    message: format!(
                        "event `{}` belongs to session `{}`",
                        event.event_id, event.session_id
                    ),
                });
            }
        }

        let next_event_seq = next_event_seq(&events);

        Ok(Self {
            paths,
            record,
            log,
            next_event_seq,
        })
    }

    pub fn id(&self) -> &SessionId {
        &self.record.session_id
    }

    pub fn state(&self) -> SessionState {
        self.record.state
    }

    pub fn task_id(&self) -> Option<&TaskId> {
        self.record.task_id.as_ref()
    }

    pub fn active_plan(&self) -> Option<&PlanRef> {
        self.record.active_plan.as_ref()
    }

    pub fn record_ref(&self) -> &SessionRecord {
        &self.record
    }

    /// Persisted state of one step; unknown steps start as `PENDING`.
    pub fn step_state(&self, step_id: &StepId) -> StepState {
        self.record
            .steps
            .get(step_id)
            .copied()
            .unwrap_or(StepState::Pending)
    }

    pub fn steps(&self) -> &BTreeMap<StepId, StepState> {
        &self.record.steps
    }

    /// Reset stored step states when a new plan is approved.
    pub fn clear_steps(&mut self) -> Result<()> {
        self.record.steps.clear();
        self.record.updated_at = Utc::now();
        self.save()
    }

    /// Transition one step state, persist it, and append the event.
    pub fn transition_step(&mut self, step_id: &StepId, next: StepState) -> Result<()> {
        let from = self.step_state(step_id);
        from.transition(next)?;
        self.record.steps.insert(step_id.clone(), next);
        self.record.updated_at = Utc::now();
        self.record(
            EventType::StepStateChanged,
            json!({ "step_id": step_id, "from": from, "to": next }),
        )?;
        Ok(())
    }

    /// Find the exact plan referenced by ID and version in the latest planning result.
    pub fn plan_by_ref(&self, plan_ref: &PlanRef) -> Result<Option<Plan>> {
        let Some(result) = self.latest_planning_result()? else {
            return Ok(None);
        };
        Ok(result
            .plans
            .into_iter()
            .find(|plan| plan.plan_id == plan_ref.plan_id && plan.version == plan_ref.version))
    }

    /// Whether the log contains an explicit approval for this exact plan version.
    pub fn has_approval(&self, plan_ref: &PlanRef) -> Result<bool> {
        for event in self.events()? {
            if event.event_type == EventType::PlanApproved {
                let approval = PlanApproval::from_json_value(&event.payload)?;
                if approval.decision == ApprovalDecision::Approved
                    && approval.plan_id == plan_ref.plan_id
                    && approval.plan_version == plan_ref.version
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Next attempt number for a step, derived from recorded dispatches.
    pub fn next_attempt(&self, step_id: &StepId) -> Result<u32> {
        let mut attempts = 0u32;
        for event in self.events()? {
            if event.event_type == EventType::WorkerDispatched {
                let dispatch = WorkerDispatch::from_json_value(&event.payload)?;
                if dispatch.step_id == *step_id {
                    attempts = attempts.max(dispatch.attempt);
                }
            }
        }
        Ok(attempts + 1)
    }

    pub fn log_path(&self) -> &Path {
        self.log.path()
    }

    pub fn session_dir(&self) -> PathBuf {
        self.paths.session_dir(self.id())
    }

    /// Persist structured state atomically.
    pub fn save(&self) -> Result<()> {
        let directory = self.session_dir();
        fs::create_dir_all(&directory)?;

        let path = self.paths.state_path(self.id());
        let temporary = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(&self.record)?;
        fs::write(&temporary, bytes)?;
        fs::rename(&temporary, &path)?;
        Ok(())
    }

    /// Apply a checked session state transition.
    pub fn transition(&mut self, next: SessionState) -> Result<()> {
        self.record.state = self.record.state.transition(next)?;
        self.record.updated_at = Utc::now();
        self.save()
    }

    pub fn set_active_plan(&mut self, plan: Option<PlanRef>) -> Result<()> {
        self.record.active_plan = plan;
        self.record.updated_at = Utc::now();
        self.save()
    }

    pub fn set_pending_question(&mut self, question: Option<QuestionId>) -> Result<()> {
        self.record.pending_question = question;
        self.record.updated_at = Utc::now();
        self.save()
    }

    /// Record the raw task and enter context gathering.
    pub fn begin_task(
        &mut self,
        text: impl Into<String>,
        repo_root: impl Into<String>,
        attachments: Vec<String>,
    ) -> Result<Task> {
        if self.record.state != SessionState::New {
            return Err(Error::Invalid(format!(
                "cannot begin a task in session state {}",
                self.record.state
            )));
        }
        if self.record.task_id.is_some() {
            return Err(Error::Invalid(
                "session already has an active task".to_owned(),
            ));
        }

        let task = Task {
            task_id: TaskId::new(),
            text: text.into(),
            repo_root: repo_root.into(),
            session_id: self.id().clone(),
            attachments,
        };
        task.validate()?;

        self.record_task(&task)?;
        self.record.task_id = Some(task.task_id.clone());
        self.transition(SessionState::GatheringContext)?;
        Ok(task)
    }

    /// Append a validated event and advance the deterministic event sequence.
    pub fn record(&mut self, event_type: EventType, payload: Value) -> Result<SessionEvent> {
        let event = SessionEvent {
            event_id: EventId::from_seq(self.next_event_seq),
            session_id: self.id().clone(),
            timestamp: Utc::now(),
            event_type,
            payload,
        };

        self.log.append(&event)?;
        self.next_event_seq += 1;
        self.record.updated_at = Utc::now();
        self.save()?;
        Ok(event)
    }

    /// Serialise, validate, and record a contract payload.
    pub fn record_contract<T: Contract>(
        &mut self,
        event_type: EventType,
        contract: &T,
    ) -> Result<SessionEvent> {
        let payload = contract.to_json_value()?;
        self.record(event_type, payload)
    }

    pub fn record_task(&mut self, task: &Task) -> Result<SessionEvent> {
        if task.session_id != self.record.session_id {
            return Err(Error::Invalid(format!(
                "task `{}` belongs to session `{}`, not `{}`",
                task.task_id, task.session_id, self.record.session_id
            )));
        }
        self.record_contract(EventType::TaskReceived, task)
    }

    pub fn record_plan_request(&mut self, request: &PlanRequest) -> Result<SessionEvent> {
        self.require_task(&request.task_id)?;
        if request.session_id != self.record.session_id {
            return Err(Error::Invalid(
                "plan request session_id does not match the active session".to_owned(),
            ));
        }
        self.record_contract(EventType::PlanningRequested, request)
    }

    pub fn record_planning_result(&mut self, result: &PlanningResult) -> Result<SessionEvent> {
        self.require_task(&result.task_id)?;
        self.record_contract(EventType::PlanningResult, result)
    }

    pub fn record_plan_approval(&mut self, approval: &PlanApproval) -> Result<SessionEvent> {
        self.require_task(&approval.task_id)?;
        let event_type = match approval.decision {
            ApprovalDecision::Approved => EventType::PlanApproved,
            ApprovalDecision::ChangesRequested => EventType::PlanChangesRequested,
            ApprovalDecision::Rejected => EventType::PlanRejected,
        };
        self.record_contract(event_type, approval)
    }

    pub fn record_worker_dispatch(&mut self, dispatch: &WorkerDispatch) -> Result<SessionEvent> {
        self.require_task(&dispatch.task_id)?;
        if dispatch.session_id != self.record.session_id {
            return Err(Error::Invalid(
                "worker dispatch session_id does not match the active session".to_owned(),
            ));
        }
        self.record_contract(EventType::WorkerDispatched, dispatch)
    }

    pub fn record_worker_result(&mut self, result: &WorkerResult) -> Result<SessionEvent> {
        self.require_task(&result.task_id)?;
        self.record_contract(EventType::WorkerResult, result)
    }

    /// Record the resolved context identity for a dispatch.
    pub fn record_context_added(&mut self, payload: Value) -> Result<SessionEvent> {
        self.require_task_optional()?;
        self.record(EventType::ContextAdded, payload)
    }

    /// Record one deterministic verification result payload.
    pub fn record_verification_result(&mut self, payload: Value) -> Result<SessionEvent> {
        self.require_task_optional()?;
        self.record(EventType::VerificationResult, payload)
    }

    pub fn record_escalation(&mut self, escalation: &Escalation) -> Result<SessionEvent> {
        self.require_task(&escalation.task_id)?;
        self.record_contract(EventType::Escalation, escalation)
    }

    pub fn record_human_question(&mut self, question: &HumanQuestion) -> Result<SessionEvent> {
        self.require_task(&question.task_id)?;
        self.record_contract(EventType::HumanQuestion, question)
    }

    pub fn record_human_answer(&mut self, answer: impl Into<String>) -> Result<SessionEvent> {
        self.require_task_optional()?;
        self.record(EventType::HumanAnswer, json!({ "text": answer.into() }))
    }

    /// Record a checked step transition in the event log.
    pub fn record_step_state(
        &mut self,
        step_id: &StepId,
        from: StepState,
        to: StepState,
    ) -> Result<SessionEvent> {
        from.transition(to)?;
        self.record(
            EventType::StepStateChanged,
            json!({ "step_id": step_id, "from": from, "to": to }),
        )
    }

    pub fn pause(&mut self, reason: impl Into<String>) -> Result<()> {
        self.transition(SessionState::Paused)?;
        self.record(EventType::SessionPaused, json!({ "reason": reason.into() }))?;
        Ok(())
    }

    pub fn resume(&mut self) -> Result<()> {
        self.transition(SessionState::Executing)?;
        self.record(EventType::SessionResumed, json!({}))?;
        Ok(())
    }

    pub fn complete(&mut self) -> Result<()> {
        self.transition(SessionState::Completed)?;
        self.record(EventType::SessionCompleted, json!({}))?;
        Ok(())
    }

    /// Read the validated event history.
    pub fn events(&self) -> Result<Vec<SessionEvent>> {
        self.log.read_all()
    }

    /// Read the most recent raw task recorded in this session, if any.
    pub fn task(&self) -> Result<Option<Task>> {
        for event in self.events()?.iter().rev() {
            if event.event_type == EventType::TaskReceived {
                return Ok(Some(Task::from_json_value(&event.payload)?));
            }
        }
        Ok(None)
    }

    /// Read the most recent Manager planning result, if any.
    pub fn latest_planning_result(&self) -> Result<Option<PlanningResult>> {
        for event in self.events()?.iter().rev() {
            if event.event_type == EventType::PlanningResult {
                return Ok(Some(PlanningResult::from_json_value(&event.payload)?));
            }
        }
        Ok(None)
    }

    /// Feedback from a `changes_requested` decision that has not yet been
    /// answered by a newer planning result.
    ///
    /// Deriving this from the append-only log means the feedback survives a
    /// process restart between `request_changes` and the next planning call.
    pub fn pending_changes_feedback(&self) -> Result<Option<String>> {
        for event in self.events()?.iter().rev() {
            match event.event_type {
                EventType::PlanningResult => return Ok(None),
                EventType::PlanChangesRequested => {
                    let approval = PlanApproval::from_json_value(&event.payload)?;
                    return Ok(approval.feedback);
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn require_task(&self, task_id: &TaskId) -> Result<()> {
        match self.record.task_id.as_ref() {
            Some(current) if current == task_id => Ok(()),
            Some(current) => Err(Error::Invalid(format!(
                "message task_id `{task_id}` does not match session task `{current}`"
            ))),
            None => Err(Error::Invalid(
                "session has no active task; a task must be received first".to_owned(),
            )),
        }
    }

    fn require_task_optional(&self) -> Result<()> {
        if self.record.task_id.is_some() {
            Ok(())
        } else {
            Err(Error::Invalid(
                "session has no active task; a task must be received first".to_owned(),
            ))
        }
    }
}

fn next_event_seq(events: &[SessionEvent]) -> u64 {
    let from_ids = events
        .iter()
        .filter_map(|event| event.event_id.seq())
        .max()
        .map_or(0, |maximum| maximum + 1);
    from_ids.max(events.len() as u64)
}
