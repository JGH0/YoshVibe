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
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::audit::{AuditEntry, audit_entries, format_audit_entries, format_audit_report};
use crate::contract::Contract;
use crate::error::{Error, Result};
use crate::event_log::EventLog;
use crate::ids::{EventId, PlanRef, QuestionId, SessionId, StepId, TaskId};
use crate::model::{
    ApprovalDecision, AttemptOutcome, Escalation, EventType, HumanQuestion, Plan, PlanApproval,
    PlanRequest, PlanningResult, PriorAttempt, SessionEvent, Task, WorkerDispatch, WorkerResult,
    WorkerStatus,
};
use crate::project::ProjectPaths;
use crate::provider::ModelRole;
use crate::state::{SessionState, StepState};
use crate::usage::{CallUsage, ContextMeasurement, ContextStats, UsageSummary};

/// Version of the on-disk `state.json` shape.
pub const STATE_SCHEMA_VERSION: u32 = 1;

/// Structured, resumable session state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    /// Aggregated token and cost usage by role for this session.
    #[serde(default)]
    pub usage: UsageSummary,
    /// Measured context-package sizes and naive baselines for this session.
    #[serde(default)]
    pub context_measurements: Vec<ContextMeasurement>,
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
            usage: UsageSummary::default(),
            context_measurements: Vec::new(),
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

        let session = Self {
            paths,
            record,
            log,
            next_event_seq,
        };
        session.write_summary()?;
        Ok(session)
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

    pub fn pending_question(&self) -> Option<&QuestionId> {
        self.record.pending_question.as_ref()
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

    /// Aggregated token/cost usage for this session, by role.
    pub fn usage_summary(&self) -> &UsageSummary {
        &self.record.usage
    }

    /// Record usage from one model adapter call and persist it with the
    /// structured session state.
    pub fn record_usage(&mut self, role: ModelRole, usage: &CallUsage) -> Result<()> {
        usage.validate()?;
        self.record.usage.record(role, usage);
        self.record.updated_at = Utc::now();
        self.save()
    }

    /// Context-package measurements recorded during this session.
    pub fn context_measurements(&self) -> &[ContextMeasurement] {
        &self.record.context_measurements
    }

    /// Record one measured context package and persist it.
    pub fn record_context_measurement(&mut self, measurement: ContextMeasurement) -> Result<()> {
        measurement.validate()?;
        self.record.context_measurements.push(measurement);
        self.record.updated_at = Utc::now();
        self.save()
    }

    /// Aggregate context-package sizes and curation savings for this session.
    pub fn context_stats(&self) -> ContextStats {
        ContextStats::from_measurements(&self.record.context_measurements)
    }

    /// Audit entries for plan decisions and scope enforcement, derived from the
    /// append-only event log.
    pub fn audit_entries(&self) -> Result<Vec<AuditEntry>> {
        audit_entries(&self.events()?)
    }

    /// Plain-text audit report for this session.
    pub fn audit_report(&self) -> Result<String> {
        let entries = self.audit_entries()?;
        Ok(format_audit_report(self.id(), &entries))
    }

    /// Reset stored step states when a new plan is approved.
    pub fn clear_steps(&mut self) -> Result<()> {
        self.record.steps.clear();
        self.record.updated_at = Utc::now();
        self.save()
    }

    /// Replace persisted step states for a newly approved plan.
    ///
    /// `Completed` entries are steps carried over from the previous approved
    /// plan; each is recorded as preserved so the event history explains why it
    /// was not re-dispatched.
    pub fn replace_steps(&mut self, steps: BTreeMap<StepId, StepState>) -> Result<()> {
        let preserved: Vec<StepId> = steps
            .iter()
            .filter(|(_, state)| **state == StepState::Completed)
            .map(|(step_id, _)| step_id.clone())
            .collect();
        self.record.steps = steps;
        self.record.updated_at = Utc::now();
        self.save()?;
        for step_id in preserved {
            self.record(
                EventType::StepStateChanged,
                json!({
                    "step_id": step_id,
                    "from": StepState::Completed,
                    "to": StepState::Completed,
                    "preserved": true,
                }),
            )?;
        }
        Ok(())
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

    /// Find the exact plan referenced by ID and version in the planning history.
    ///
    /// Searching from the newest planning result keeps active-plan lookup
    /// working during replanning, before a new plan proposal is approved.
    pub fn plan_by_ref(&self, plan_ref: &PlanRef) -> Result<Option<Plan>> {
        for event in self.events()?.iter().rev() {
            if event.event_type != EventType::PlanningResult {
                continue;
            }
            let result = PlanningResult::from_json_value(&event.payload)?;
            if let Some(plan) = result
                .plans
                .into_iter()
                .find(|plan| plan.plan_id == plan_ref.plan_id && plan.version == plan_ref.version)
            {
                return Ok(Some(plan));
            }
        }
        Ok(None)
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
        self.write_summary()
    }

    /// Read the human-readable session summary, regenerating it on demand if
    /// the snapshot file is missing.
    pub fn summary(&self) -> Result<String> {
        let path = self.paths.summary_path(self.id());
        match fs::read_to_string(&path) {
            Ok(text) => Ok(text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(self.render_summary()),
            Err(error) => Err(error.into()),
        }
    }

    fn write_summary(&self) -> Result<()> {
        let path = self.paths.summary_path(self.id());
        let temporary = path.with_extension("md.tmp");
        fs::write(&temporary, self.render_summary())?;
        fs::rename(&temporary, &path)?;
        Ok(())
    }

    fn render_summary(&self) -> String {
        let record = &self.record;
        let mut summary = String::new();
        let _ = writeln!(summary, "# Session {}", record.session_id);
        summary.push('\n');
        let _ = writeln!(summary, "- State: {}", record.state);
        let _ = writeln!(
            summary,
            "- Task ID: {}",
            record
                .task_id
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "none".to_owned())
        );
        let _ = writeln!(
            summary,
            "- Active plan: {}",
            record
                .active_plan
                .as_ref()
                .map(|plan| format!("{} v{}", plan.plan_id, plan.version))
                .unwrap_or_else(|| "none".to_owned())
        );
        let _ = writeln!(
            summary,
            "- Pending question: {}",
            record
                .pending_question
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "none".to_owned())
        );
        let _ = writeln!(summary, "- Updated: {}", record.updated_at.to_rfc3339());
        let _ = writeln!(
            summary,
            "- Event log: log.jsonl ({} event(s))",
            self.next_event_seq
        );
        if self.next_event_seq > 0 {
            let latest = self.next_event_seq - 1;
            let first = latest.saturating_sub(4);
            let recent: Vec<String> = (first..=latest)
                .map(|seq| EventId::from_seq(seq).to_string())
                .collect();
            let _ = writeln!(summary, "- Recent event references: {}", recent.join(", "));
        }
        summary.push_str("- Structured state: state.json\n");
        summary.push_str("\n## Steps\n");
        let mut wrote_step = false;
        if let Some(active) = record.active_plan.as_ref() {
            if let Ok(Some(plan)) = self.plan_by_ref(active) {
                if let Ok(steps) = crate::model::ordered_steps(&plan) {
                    for step in steps {
                        let _ = writeln!(summary, "- {}: {}", step.id, self.step_state(&step.id));
                        wrote_step = true;
                    }
                }
            }
        }
        if !wrote_step {
            if record.steps.is_empty() {
                summary.push_str("- (none)\n");
            } else {
                for (step_id, state) in &record.steps {
                    let _ = writeln!(summary, "- {step_id}: {state}");
                }
            }
        }
        summary.push_str("\n## Token usage\n");
        summary.push_str(&record.usage.render());
        summary.push_str("\n## Context packages\n");
        summary.push_str(&self.context_stats().render(&record.context_measurements));
        summary.push_str("\n## Audit\n");
        match self.audit_entries() {
            Ok(entries) => summary.push_str(&format_audit_entries(&entries)),
            Err(_) => summary.push_str("- (audit unavailable)\n"),
        }
        summary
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

    /// Record a human answer correlated to the question that was pending.
    pub fn record_human_answer_for_question(
        &mut self,
        question_id: &QuestionId,
        answer: impl Into<String>,
    ) -> Result<SessionEvent> {
        self.require_task_optional()?;
        self.record(
            EventType::HumanAnswer,
            json!({ "question_id": question_id, "text": answer.into() }),
        )
    }

    /// Pause the session and record a blocking question for the human.
    pub fn pause_for_human(
        &mut self,
        question: &HumanQuestion,
        reason: impl Into<String>,
    ) -> Result<()> {
        self.record_human_question(question)?;
        self.set_pending_question(Some(question.question_id.clone()))?;
        match self.record.state {
            SessionState::Executing | SessionState::Verifying => {
                self.pause(reason)?;
                self.transition(SessionState::AwaitingHuman)?;
            }
            SessionState::Planning
            | SessionState::AwaitingPlanApproval
            | SessionState::Rejected
            | SessionState::Paused
            | SessionState::Replanning => {
                self.transition(SessionState::AwaitingHuman)?;
            }
            SessionState::AwaitingHuman => {}
            other => {
                return Err(Error::Invalid(format!(
                    "cannot ask the human while session is {other}"
                )));
            }
        }
        Ok(())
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

    /// Read the most recent human answer, if any.
    pub fn latest_human_answer(&self) -> Result<Option<String>> {
        for event in self.events()?.iter().rev() {
            if event.event_type == EventType::HumanAnswer {
                return Ok(event
                    .payload
                    .get("text")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned));
            }
        }
        Ok(None)
    }

    /// Read the pending blocking human question, if one is recorded.
    pub fn pending_human_question(&self) -> Result<Option<HumanQuestion>> {
        let Some(question_id) = self.pending_question() else {
            return Ok(None);
        };
        for event in self.events()?.iter().rev() {
            if event.event_type == EventType::HumanQuestion {
                let question = HumanQuestion::from_json_value(&event.payload)?;
                if question.question_id == *question_id {
                    return Ok(Some(question));
                }
            }
        }
        Ok(None)
    }

    /// Read the most recent escalation sent to the Manager, if any.
    pub fn latest_escalation(&self) -> Result<Option<Escalation>> {
        for event in self.events()?.iter().rev() {
            if event.event_type == EventType::Escalation {
                return Ok(Some(Escalation::from_json_value(&event.payload)?));
            }
        }
        Ok(None)
    }

    /// Summarise recorded Worker, verification, and escalation evidence for a
    /// Manager planning request. Each summary references its source event ID.
    pub fn prior_attempts(&self) -> Result<Vec<PriorAttempt>> {
        let mut attempts = Vec::new();
        for event in self.events()? {
            let (step_id, summary, outcome) = match event.event_type {
                EventType::WorkerResult => {
                    let result = WorkerResult::from_json_value(&event.payload)?;
                    let status = match result.status {
                        WorkerStatus::Success => "success",
                        WorkerStatus::Failed => "failed",
                        WorkerStatus::NeedsContext => "needs_context",
                        WorkerStatus::NeedsHuman => "needs_human",
                        WorkerStatus::Blocked => "blocked",
                    };
                    let outcome = match result.status {
                        WorkerStatus::Success => AttemptOutcome::Success,
                        WorkerStatus::Blocked => AttemptOutcome::Blocked,
                        _ => AttemptOutcome::Failed,
                    };
                    let detail = result
                        .error
                        .as_deref()
                        .or(result.context_request.as_deref())
                        .or(result.question.as_deref())
                        .unwrap_or(&result.summary);
                    (
                        Some(result.step_id),
                        format!(
                            "{} worker attempt {} reported {status}: {}",
                            event.event_id,
                            result.attempt.unwrap_or(0),
                            truncate_summary(detail, 500)
                        ),
                        outcome,
                    )
                }
                EventType::VerificationResult => {
                    let step_id =
                        serde_json::from_value::<StepId>(event.payload["step_id"].clone()).ok();
                    let passed = event.payload["passed"].as_bool().unwrap_or(false);
                    let attempt = event.payload["attempt"].as_u64().unwrap_or(0);
                    let exit_code = event.payload["exit_code"].as_i64().unwrap_or(-1);
                    let command = event.payload["command"].as_str().unwrap_or("(unknown)");
                    let output_tail = event.payload["output_tail"].as_str().unwrap_or("");
                    let tail = if output_tail.trim().is_empty() {
                        String::new()
                    } else {
                        format!(
                            "; output tail: {}",
                            truncate_summary(output_tail.trim(), 500)
                        )
                    };
                    let step_label = step_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "?".to_owned());
                    (
                        step_id,
                        format!(
                            "{} verification attempt {attempt} for step `{step_label}` {} (exit code {exit_code}): `{}`{}",
                            event.event_id,
                            if passed { "passed" } else { "failed" },
                            truncate_summary(command, 300),
                            tail
                        ),
                        if passed {
                            AttemptOutcome::Success
                        } else {
                            AttemptOutcome::Failed
                        },
                    )
                }
                EventType::Escalation => {
                    let escalation = Escalation::from_json_value(&event.payload)?;
                    let evidence = serde_json::to_string(&escalation.evidence)
                        .unwrap_or_else(|_| "[]".to_owned());
                    let outcome = if escalation.trigger.to_ascii_lowercase().contains("blocked") {
                        AttemptOutcome::Blocked
                    } else {
                        AttemptOutcome::Failed
                    };
                    let step_label = escalation
                        .step_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "?".to_owned());
                    (
                        escalation.step_id,
                        format!(
                            "{} escalation ({:?}) for step `{step_label}`: {}; evidence: {}",
                            event.event_id,
                            escalation.kind,
                            truncate_summary(&escalation.trigger, 500),
                            truncate_summary(&evidence, 1200)
                        ),
                        outcome,
                    )
                }
                _ => continue,
            };
            attempts.push(PriorAttempt {
                step_id,
                summary,
                outcome,
            });
        }
        Ok(attempts)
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

fn truncate_summary(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}…")
    } else {
        truncated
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
