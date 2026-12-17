//! Conductor workflow: plan, approve, request changes, reject, and execute
//! approved Worker steps sequentially.
//!
//! `ExecutionMode::DryRun` records approvals but refuses every Worker dispatch.
//! `ExecutionMode::Execute` dispatches ready steps of an explicitly approved
//! plan version in deterministic topological order through a configured
//! [`WorkerAdapter`], enforces edit scope, runs each step's deterministic
//! verification command, retries failures with the previous evidence up to the
//! step's `max_retries`, and escalates exhausted failures to the Manager.

use std::fmt::Write as _;
use std::path::Path;

use chrono::Utc;
use serde_json::{Value, json};

use crate::config::ContextPackage;
use crate::contract::Contract;
use crate::error::{Error, Result};
use crate::ids::{PlanId, PlanRef, SessionId, StepId};
use crate::manager::ManagerAdapter;
use crate::materialize::{context_hash, materialize_context};
use crate::model::{
    ApprovalDecision, DispatchContext, DispatchContextKind, Escalation, EscalationKind, Plan,
    PlanApproval, PlanRequest, PlanStep, PlanningResult, Task, WorkerDispatch, WorkerResult,
    WorkerStatus, ordered_steps,
};
use crate::project::ProjectPaths;
use crate::scope::{AppliedChange, apply_changes};
use crate::session::Session;
use crate::state::{SessionState, StepState};
use crate::verify::{VerificationOptions, VerificationOutcome, run_verification};
use crate::worker::WorkerAdapter;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Approve plans and record them, but never dispatch a Worker.
    DryRun,
    /// Dispatch one approved Worker step and verify it deterministically.
    Execute,
}

/// Evidence and outcome of executing one approved plan step.
#[derive(Clone, Debug)]
pub struct StepExecution {
    pub plan_id: PlanId,
    pub plan_version: u32,
    pub step_id: StepId,
    pub attempt: u32,
    pub context_hash: Option<String>,
    pub worker_result: Option<WorkerResult>,
    pub verification: Option<VerificationOutcome>,
    pub applied_changes: Vec<AppliedChange>,
    pub passed: bool,
    pub failure_reason: Option<String>,
}

/// Evidence from one failed attempt, reused as retry context and escalation
/// evidence.
#[derive(Clone, Debug)]
struct FailureEvidence {
    attempt: u32,
    reason: String,
    worker_status: Option<&'static str>,
    verification: Option<VerificationOutcome>,
}

impl FailureEvidence {
    fn new(
        attempt: u32,
        reason: String,
        worker_status: Option<&'static str>,
        verification: Option<VerificationOutcome>,
    ) -> Self {
        Self {
            attempt,
            reason,
            worker_status,
            verification,
        }
    }

    fn to_json(&self) -> Value {
        let mut value = json!({
            "attempt": self.attempt,
            "reason": self.reason,
        });
        if let Some(status) = self.worker_status {
            value["worker_status"] = json!(status);
        }
        if let Some(verification) = &self.verification {
            value["verification"] = json!({
                "command": verification.command,
                "exit_code": verification.exit_code,
                "passed": verification.passed,
                "timed_out": verification.timed_out,
                "output_tail": verification.output_tail,
            });
        }
        value
    }
}

fn worker_status_name(status: WorkerStatus) -> &'static str {
    match status {
        WorkerStatus::Success => "success",
        WorkerStatus::Failed => "failed",
        WorkerStatus::NeedsContext => "needs_context",
        WorkerStatus::NeedsHuman => "needs_human",
        WorkerStatus::Blocked => "blocked",
    }
}

fn render_retry_evidence(step_id: &StepId, failures: &[FailureEvidence]) -> String {
    let mut text = format!(
        "Previous attempt(s) for step `{step_id}` failed. Fix the cause using this evidence; \
         stay within the approved task and edit scope.\n"
    );
    for failure in failures {
        let _ = writeln!(
            text,
            "\nAttempt {} failed: {}",
            failure.attempt, failure.reason
        );
        if let Some(status) = failure.worker_status {
            let _ = writeln!(text, "Worker status: {status}");
        }
        if let Some(verification) = &failure.verification {
            let _ = writeln!(text, "Verification command: {}", verification.command);
            let _ = writeln!(
                text,
                "Verification exit code: {} (timed out: {})",
                verification.exit_code, verification.timed_out
            );
            if !verification.output_tail.trim().is_empty() {
                text.push_str("Verification output tail:\n");
                text.push_str(verification.output_tail.trim_end());
                text.push('\n');
            }
        }
    }
    text
}

fn can_retry(step: &PlanStep, attempt: u32) -> bool {
    attempt <= u32::from(step.max_retries)
}

pub struct Conductor<M: ManagerAdapter> {
    session: Session,
    manager: M,
    mode: ExecutionMode,
    worker: Option<Box<dyn WorkerAdapter>>,
    verification_options: VerificationOptions,
}

impl<M: ManagerAdapter> Conductor<M> {
    pub fn new(session: Session, manager: M, mode: ExecutionMode) -> Self {
        Self {
            session,
            manager,
            mode,
            worker: None,
            verification_options: VerificationOptions::default(),
        }
    }

    /// Attach the Worker adapter used for execution.
    pub fn with_worker(mut self, worker: impl WorkerAdapter + 'static) -> Self {
        self.worker = Some(Box::new(worker));
        self
    }

    /// Replace the Worker adapter used for execution.
    pub fn set_worker(&mut self, worker: impl WorkerAdapter + 'static) {
        self.worker = Some(Box::new(worker));
    }

    pub fn has_worker(&self) -> bool {
        self.worker.is_some()
    }

    pub fn set_verification_options(&mut self, options: VerificationOptions) {
        self.verification_options = options;
    }

    /// Create a new session and record the task.
    pub fn start(
        paths: ProjectPaths,
        manager: M,
        goal: &str,
        repo_root: &Path,
        mode: ExecutionMode,
    ) -> Result<(Self, Task)> {
        let mut session = Session::create(paths)?;
        let task = session.begin_task(goal, repo_root.display().to_string(), Vec::new())?;
        Ok((Self::new(session, manager, mode), task))
    }

    /// Open an existing session.
    pub fn open(
        paths: ProjectPaths,
        session_id: SessionId,
        manager: M,
        mode: ExecutionMode,
    ) -> Result<Self> {
        Ok(Self::new(Session::open(paths, session_id)?, manager, mode))
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub fn manager(&self) -> &M {
        &self.manager
    }

    pub fn mode(&self) -> ExecutionMode {
        self.mode
    }

    /// Ask the Manager for plans and record the result.
    ///
    /// Allowed from `GATHERING_CONTEXT` (first plan), `PLANNING` (after the
    /// human requested changes), `AWAITING_HUMAN` (after the human supplied
    /// missing information), and `REJECTED` (new direction after a rejection).
    pub fn plan(&mut self, goal: &str, context: &ContextPackage) -> Result<PlanningResult> {
        let task_id = self.session.task_id().cloned().ok_or_else(|| {
            Error::Invalid("session has no active task; call begin_task first".to_owned())
        })?;

        match self.session.state() {
            SessionState::GatheringContext
            | SessionState::AwaitingHuman
            | SessionState::Rejected => {
                self.session.transition(SessionState::Planning)?;
            }
            SessionState::Planning => {}
            other => {
                return Err(Error::Invalid(format!(
                    "cannot request planning while session is {other}"
                )));
            }
        }

        let mut constraints = context.constraints.clone();
        if let Some(feedback) = self.session.pending_changes_feedback()? {
            constraints.push(format!(
                "Human feedback on the previous proposal: {feedback}"
            ));
        }

        let request = PlanRequest {
            task_id: task_id.clone(),
            session_id: self.session.id().clone(),
            goal: goal.to_owned(),
            context_package: context.items.clone(),
            constraints,
            prior_attempts: Vec::new(),
        };

        self.session.record_plan_request(&request)?;
        let result = self.manager.propose(&request)?;

        if result.task_id != task_id {
            return Err(Error::Invalid(format!(
                "Manager returned task_id `{}`, expected `{task_id}`",
                result.task_id
            )));
        }

        self.session.record_planning_result(&result)?;

        if result.plans.is_empty() {
            self.session.transition(SessionState::AwaitingHuman)?;
        } else {
            self.session
                .transition(SessionState::AwaitingPlanApproval)?;
        }

        Ok(result)
    }

    /// Approve one exact plan version.
    ///
    /// In dry-run mode the session moves through `EXECUTING` to `PAUSED` so the
    /// approval is recorded but no Worker can be dispatched.
    pub fn approve(&mut self, plan_id: &PlanId, version: u32) -> Result<PlanApproval> {
        self.require_proposed_plan(plan_id, version)?;

        let task_id = self
            .session
            .task_id()
            .cloned()
            .ok_or_else(|| Error::Invalid("session has no active task".to_owned()))?;

        let approval = PlanApproval {
            task_id,
            plan_id: plan_id.clone(),
            plan_version: version,
            decision: ApprovalDecision::Approved,
            feedback: None,
            approved_at: Some(Utc::now()),
        };

        self.session.record_plan_approval(&approval)?;
        self.session.set_active_plan(Some(PlanRef {
            plan_id: plan_id.clone(),
            version,
        }))?;
        self.session.clear_steps()?;
        self.session.transition(SessionState::Executing)?;

        if self.mode == ExecutionMode::DryRun {
            self.session.pause("dry-run: Worker dispatch is disabled")?;
        }

        Ok(approval)
    }

    /// Record a change request and return to planning.
    pub fn request_changes(
        &mut self,
        plan_id: &PlanId,
        version: u32,
        feedback: &str,
    ) -> Result<PlanApproval> {
        self.require_proposed_plan(plan_id, version)?;

        let feedback = feedback.trim();
        if feedback.is_empty() {
            return Err(Error::Invalid(
                "request_changes requires non-blank feedback".to_owned(),
            ));
        }

        let task_id = self
            .session
            .task_id()
            .cloned()
            .ok_or_else(|| Error::Invalid("session has no active task".to_owned()))?;

        let approval = PlanApproval {
            task_id,
            plan_id: plan_id.clone(),
            plan_version: version,
            decision: ApprovalDecision::ChangesRequested,
            feedback: Some(feedback.to_owned()),
            approved_at: None,
        };

        self.session.record_plan_approval(&approval)?;
        self.session.transition(SessionState::Planning)?;

        Ok(approval)
    }

    /// Reject one proposed plan and end the current planning attempt.
    pub fn reject(
        &mut self,
        plan_id: &PlanId,
        version: u32,
        feedback: &str,
    ) -> Result<PlanApproval> {
        self.require_proposed_plan(plan_id, version)?;

        let feedback = feedback.trim();
        if feedback.is_empty() {
            return Err(Error::Invalid(
                "reject requires non-blank feedback".to_owned(),
            ));
        }

        let task_id = self
            .session
            .task_id()
            .cloned()
            .ok_or_else(|| Error::Invalid("session has no active task".to_owned()))?;

        let approval = PlanApproval {
            task_id,
            plan_id: plan_id.clone(),
            plan_version: version,
            decision: ApprovalDecision::Rejected,
            feedback: Some(feedback.to_owned()),
            approved_at: None,
        };

        self.session.record_plan_approval(&approval)?;
        self.session.transition(SessionState::Rejected)?;

        Ok(approval)
    }

    /// Validate and record a Worker dispatch for an approved step.
    ///
    /// Dry-run never dispatches a Worker. Actual execution goes through
    /// [`Conductor::execute_next_step`] or [`Conductor::execute_step`], which
    /// also calls the Worker adapter, applies scoped changes, and verifies.
    pub fn dispatch_worker(&mut self, dispatch: &WorkerDispatch) -> Result<()> {
        match self.mode {
            ExecutionMode::DryRun => Err(Error::Invalid(
                "dry-run mode forbids Worker dispatch".to_owned(),
            )),
            ExecutionMode::Execute => {
                self.validate_dispatch(dispatch)?;
                self.session.record_worker_dispatch(dispatch)?;
                Ok(())
            }
        }
    }

    /// Execute every currently ready step of the active approved plan in
    /// sequence. Stops after a step fails, pauses, or escalates to replanning.
    pub fn execute_ready_steps(&mut self) -> Result<Vec<StepExecution>> {
        let mut executions = Vec::new();
        while self.session.state() == SessionState::Executing {
            let execution = self.execute_next_step()?;
            let passed = execution.passed;
            executions.push(execution);
            if !passed {
                break;
            }
        }
        Ok(executions)
    }

    /// Execute the next ready step of the active approved plan (one Worker,
    /// one step, with bounded internal retries on failure). Dependencies must
    /// already be complete.
    pub fn execute_next_step(&mut self) -> Result<StepExecution> {
        self.execute_step_inner(None)
    }

    /// Execute one specific step of the active approved plan.
    pub fn execute_step(&mut self, step_id: &StepId) -> Result<StepExecution> {
        self.execute_step_inner(Some(step_id))
    }

    fn execute_step_inner(&mut self, requested: Option<&StepId>) -> Result<StepExecution> {
        if self.mode == ExecutionMode::DryRun {
            return Err(Error::Invalid(
                "dry-run mode forbids Worker dispatch".to_owned(),
            ));
        }
        if self.worker.is_none() {
            return Err(Error::Invalid(
                "no Worker adapter is configured; attach one with with_worker/set_worker"
                    .to_owned(),
            ));
        }
        if self.session.state() != SessionState::Executing {
            return Err(Error::Invalid(format!(
                "cannot execute a step while session is {}",
                self.session.state()
            )));
        }

        let task_id = self
            .session
            .task_id()
            .cloned()
            .ok_or_else(|| Error::Invalid("session has no active task".to_owned()))?;
        let task = self
            .session
            .task()?
            .ok_or_else(|| Error::Invalid("session has no recorded task".to_owned()))?;
        let active = self
            .session
            .active_plan()
            .cloned()
            .ok_or_else(|| Error::Invalid("session has no approved plan".to_owned()))?;
        if !self.session.has_approval(&active)? {
            return Err(Error::Invalid(format!(
                "plan `{}` v{} has no recorded approval",
                active.plan_id, active.version
            )));
        }
        let plan = self.session.plan_by_ref(&active)?.ok_or_else(|| {
            Error::Invalid(format!(
                "active plan `{}` v{} is not in the latest planning result",
                active.plan_id, active.version
            ))
        })?;

        let step = select_step(&plan, &self.session, requested)?.clone();
        for dependency in &step.depends_on {
            if self.session.step_state(dependency) != StepState::Completed {
                return Err(Error::Invalid(format!(
                    "step `{}` depends on `{dependency}`, which is not complete",
                    step.id
                )));
            }
        }

        let current_step_state = self.session.step_state(&step.id);
        match current_step_state {
            StepState::Pending => self.session.transition_step(&step.id, StepState::Ready)?,
            StepState::Ready => {}
            other => {
                return Err(Error::Invalid(format!(
                    "step `{}` is {other} and cannot be dispatched",
                    step.id
                )));
            }
        }

        let command = step
            .verification_command()
            .map(ToOwned::to_owned)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "step `{}` has no deterministic verification command",
                    step.id
                ))
            })?;

        let mut failures: Vec<FailureEvidence> = Vec::new();

        loop {
            let attempt = self.session.next_attempt(&step.id)?;
            let events = self.session.events()?;
            let mut context =
                materialize_context(Path::new(&task.repo_root), &step.context_refs, &events)?;
            if !failures.is_empty() {
                context.push(DispatchContext {
                    kind: DispatchContextKind::Note,
                    reference: Some(format!("retry-evidence-{attempt}")),
                    path: None,
                    name: None,
                    lines: None,
                    content: render_retry_evidence(&step.id, &failures),
                });
            }
            let hash = context_hash(&context)?;
            let item_hashes: Vec<Value> = context
                .iter()
                .map(|item| {
                    Ok(json!({
                        "kind": item.kind,
                        "ref": item.reference,
                        "path": item.path,
                        "name": item.name,
                        "lines": item.lines,
                        "hash": context_hash(std::slice::from_ref(item))?,
                    }))
                })
                .collect::<Result<Vec<_>>>()?;
            self.session.record_context_added(json!({
                "plan_id": active.plan_id.clone(),
                "plan_version": active.version,
                "step_id": step.id.clone(),
                "attempt": attempt,
                "context_hash": hash.clone(),
                "items": item_hashes,
            }))?;

            let dispatch = WorkerDispatch {
                task_id: task_id.clone(),
                session_id: self.session.id().clone(),
                plan_id: active.plan_id.clone(),
                plan_version: active.version,
                step_id: step.id.clone(),
                attempt,
                worker_task: step.worker_task.clone(),
                context,
                done_when: step.done_when.clone(),
                verification_criterion: step.verification_criterion.clone(),
                scope: step.scope.clone(),
            };
            self.validate_dispatch(&dispatch)?;
            dispatch.validate()?;

            self.session
                .transition_step(&step.id, StepState::Dispatched)?;
            self.session.record_worker_dispatch(&dispatch)?;

            let mut execution = StepExecution {
                plan_id: active.plan_id.clone(),
                plan_version: active.version,
                step_id: step.id.clone(),
                attempt,
                context_hash: Some(hash),
                worker_result: None,
                verification: None,
                applied_changes: Vec::new(),
                passed: false,
                failure_reason: None,
            };

            let worker_result = {
                let worker = self.worker.as_ref().expect("worker checked above");
                worker.execute(&dispatch)
            };
            let worker_result = match worker_result {
                Ok(result) => result,
                Err(error) => {
                    let reason = format!("Worker adapter failed: {error}");
                    self.session.transition_step(&step.id, StepState::Failed)?;
                    failures.push(FailureEvidence::new(attempt, reason.clone(), None, None));
                    if can_retry(&step, attempt) {
                        self.session
                            .transition_step(&step.id, StepState::Retrying)?;
                        continue;
                    }
                    execution.failure_reason = Some(reason.clone());
                    self.escalate_step_failure(
                        &active,
                        &step,
                        EscalationKind::Replan,
                        format!(
                            "step `{}` exhausted retries (max_retries={}) after {} attempt(s): {reason}",
                            step.id, step.max_retries, attempt
                        ),
                        &failures,
                    )?;
                    return Err(error);
                }
            };
            if let Err(error) = worker_result.validate_result_for_dispatch(&dispatch) {
                let reason = format!("WorkerResult rejected: {error}");
                self.session.transition_step(&step.id, StepState::Failed)?;
                failures.push(FailureEvidence::new(attempt, reason.clone(), None, None));
                if can_retry(&step, attempt) {
                    self.session
                        .transition_step(&step.id, StepState::Retrying)?;
                    continue;
                }
                execution.failure_reason = Some(reason.clone());
                self.escalate_step_failure(
                    &active,
                    &step,
                    EscalationKind::Replan,
                    format!(
                        "step `{}` exhausted retries (max_retries={}) after {} attempt(s): {reason}",
                        step.id, step.max_retries, attempt
                    ),
                    &failures,
                )?;
                return Err(error);
            }
            self.session.record_worker_result(&worker_result)?;
            execution.worker_result = Some(worker_result.clone());

            if worker_result.status != WorkerStatus::Success {
                let status = worker_status_name(worker_result.status);
                let reason = match worker_result.status {
                    WorkerStatus::NeedsContext => format!(
                        "Worker needs context: {}",
                        worker_result
                            .context_request
                            .as_deref()
                            .unwrap_or("(unspecified)")
                    ),
                    WorkerStatus::NeedsHuman => format!(
                        "Worker needs human input: {}",
                        worker_result.question.as_deref().unwrap_or("(unspecified)")
                    ),
                    WorkerStatus::Failed => format!(
                        "Worker failed: {}",
                        worker_result.error.as_deref().unwrap_or("(unspecified)")
                    ),
                    WorkerStatus::Blocked => format!(
                        "Worker blocked: {}",
                        worker_result.error.as_deref().unwrap_or("(unspecified)")
                    ),
                    WorkerStatus::Success => unreachable!(),
                };
                execution.failure_reason = Some(reason.clone());
                match worker_result.status {
                    WorkerStatus::NeedsContext => {
                        self.session
                            .transition_step(&step.id, StepState::NeedsContext)?;
                        self.session.pause(reason)?;
                        return Ok(execution);
                    }
                    WorkerStatus::NeedsHuman => {
                        self.session.transition_step(&step.id, StepState::Failed)?;
                        self.session.pause(reason)?;
                        return Ok(execution);
                    }
                    WorkerStatus::Blocked => {
                        self.session.transition_step(&step.id, StepState::Failed)?;
                        failures.push(FailureEvidence::new(
                            attempt,
                            reason.clone(),
                            Some(status),
                            None,
                        ));
                        self.escalate_step_failure(
                            &active,
                            &step,
                            EscalationKind::Replan,
                            format!("step `{}` was blocked: {reason}", step.id),
                            &failures,
                        )?;
                        return Ok(execution);
                    }
                    WorkerStatus::Failed => {
                        self.session.transition_step(&step.id, StepState::Failed)?;
                        failures.push(FailureEvidence::new(
                            attempt,
                            reason.clone(),
                            Some(status),
                            None,
                        ));
                        if can_retry(&step, attempt) {
                            self.session
                                .transition_step(&step.id, StepState::Retrying)?;
                            continue;
                        }
                        self.escalate_step_failure(
                            &active,
                            &step,
                            EscalationKind::Replan,
                            format!(
                                "step `{}` exhausted retries (max_retries={}) after {} attempt(s): {reason}",
                                step.id, step.max_retries, attempt
                            ),
                            &failures,
                        )?;
                        return Ok(execution);
                    }
                    WorkerStatus::Success => unreachable!(),
                }
            }

            // A Worker `success` is not proof of completion: verify scope and run
            // the deterministic command before marking the step complete.
            self.session.transition(SessionState::Verifying)?;
            self.session
                .transition_step(&step.id, StepState::Verifying)?;

            match apply_changes(
                Path::new(&task.repo_root),
                &step.scope,
                &worker_result.changes,
            ) {
                Ok(applied) => execution.applied_changes = applied,
                Err(error) => {
                    let reason = format!("edit scope or file application failed: {error}");
                    self.fail_verifying_step(&execution, &command, &reason)?;
                    execution.failure_reason = Some(reason.clone());
                    let verification = VerificationOutcome {
                        command: command.clone(),
                        exit_code: -1,
                        passed: false,
                        timed_out: false,
                        output_tail: reason.clone(),
                    };
                    failures.push(FailureEvidence::new(
                        attempt,
                        reason.clone(),
                        None,
                        Some(verification),
                    ));
                    if can_retry(&step, attempt) {
                        self.prepare_retry_after_verifying(&step.id)?;
                        continue;
                    }
                    self.escalate_step_failure(
                        &active,
                        &step,
                        EscalationKind::Replan,
                        format!(
                            "step `{}` exhausted retries (max_retries={}) after {} attempt(s): {reason}",
                            step.id, step.max_retries, attempt
                        ),
                        &failures,
                    )?;
                    return Ok(execution);
                }
            }

            let outcome = match run_verification(
                Path::new(&task.repo_root),
                &command,
                &self.verification_options,
            ) {
                Ok(outcome) => outcome,
                Err(error) => {
                    let reason = error.to_string();
                    self.fail_verifying_step(&execution, &command, &reason)?;
                    execution.failure_reason = Some(reason.clone());
                    let verification = VerificationOutcome {
                        command: command.clone(),
                        exit_code: -1,
                        passed: false,
                        timed_out: false,
                        output_tail: reason.clone(),
                    };
                    failures.push(FailureEvidence::new(
                        attempt,
                        reason.clone(),
                        None,
                        Some(verification),
                    ));
                    if can_retry(&step, attempt) {
                        self.prepare_retry_after_verifying(&step.id)?;
                        continue;
                    }
                    self.escalate_step_failure(
                        &active,
                        &step,
                        EscalationKind::Replan,
                        format!(
                            "step `{}` exhausted retries (max_retries={}) after {} attempt(s): {reason}",
                            step.id, step.max_retries, attempt
                        ),
                        &failures,
                    )?;
                    return Ok(execution);
                }
            };

            self.session.record_verification_result(json!({
                "plan_id": execution.plan_id.clone(),
                "plan_version": execution.plan_version,
                "step_id": execution.step_id.clone(),
                "attempt": execution.attempt,
                "command": outcome.command.clone(),
                "exit_code": outcome.exit_code,
                "passed": outcome.passed,
                "timed_out": outcome.timed_out,
                "output_tail": outcome.output_tail.clone(),
                "applied_changes": execution.applied_changes.clone(),
            }))?;
            execution.verification = Some(outcome.clone());

            if !outcome.passed {
                let reason = if outcome.timed_out {
                    format!("verification command timed out: {}", outcome.command)
                } else {
                    format!(
                        "verification command failed with exit code {}: {}",
                        outcome.exit_code, outcome.command
                    )
                };
                self.session.transition_step(&step.id, StepState::Failed)?;
                execution.failure_reason = Some(reason.clone());
                failures.push(FailureEvidence::new(
                    attempt,
                    reason.clone(),
                    None,
                    Some(outcome.clone()),
                ));
                if can_retry(&step, attempt) {
                    self.session
                        .transition_step(&step.id, StepState::Retrying)?;
                    self.session.transition(SessionState::Executing)?;
                    continue;
                }
                self.escalate_step_failure(
                    &active,
                    &step,
                    EscalationKind::Replan,
                    format!(
                        "step `{}` exhausted retries (max_retries={}) after {} attempt(s): {reason}",
                        step.id, step.max_retries, attempt
                    ),
                    &failures,
                )?;
                return Ok(execution);
            }

            self.session
                .transition_step(&step.id, StepState::Completed)?;
            let all_complete = plan
                .steps
                .iter()
                .all(|step| self.session.step_state(&step.id) == StepState::Completed);
            if all_complete {
                self.session.complete()?;
            } else {
                self.session.transition(SessionState::Executing)?;
            }
            execution.passed = true;
            return Ok(execution);
        }
    }

    fn validate_dispatch(&self, dispatch: &WorkerDispatch) -> Result<()> {
        dispatch.validate()?;
        if self.session.state() != SessionState::Executing {
            return Err(Error::Invalid(format!(
                "cannot dispatch a Worker while session is {}",
                self.session.state()
            )));
        }
        let task_id = self
            .session
            .task_id()
            .ok_or_else(|| Error::Invalid("session has no active task".to_owned()))?;
        if dispatch.task_id != *task_id {
            return Err(Error::Invalid(format!(
                "dispatch task_id `{}` does not match session task `{task_id}`",
                dispatch.task_id
            )));
        }
        if dispatch.session_id != *self.session.id() {
            return Err(Error::Invalid(format!(
                "dispatch session_id `{}` does not match session `{}`",
                dispatch.session_id,
                self.session.id()
            )));
        }
        let active = self.session.active_plan().ok_or_else(|| {
            Error::Invalid("no approved plan is active; refuse Worker dispatch".to_owned())
        })?;
        if dispatch.plan_id != active.plan_id || dispatch.plan_version != active.version {
            return Err(Error::Invalid(format!(
                "dispatch plan `{}` v{} does not match approved plan `{}` v{}",
                dispatch.plan_id, dispatch.plan_version, active.plan_id, active.version
            )));
        }
        if !self.session.has_approval(active)? {
            return Err(Error::Invalid(format!(
                "plan `{}` v{} has no recorded approval",
                active.plan_id, active.version
            )));
        }
        let plan = self.session.plan_by_ref(active)?.ok_or_else(|| {
            Error::Invalid("approved plan is not present in the latest planning result".to_owned())
        })?;
        let step = plan
            .steps
            .iter()
            .find(|step| step.id == dispatch.step_id)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "step `{}` is not part of approved plan `{}` v{}",
                    dispatch.step_id, active.plan_id, active.version
                ))
            })?;
        if dispatch.worker_task != step.worker_task
            || dispatch.done_when != step.done_when
            || dispatch.verification_criterion != step.verification_criterion
            || dispatch.scope != step.scope
        {
            return Err(Error::Invalid(
                "dispatch does not match the approved step task, criteria, or edit scope"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    fn fail_verifying_step(
        &mut self,
        execution: &StepExecution,
        command: &str,
        reason: &str,
    ) -> Result<()> {
        self.session.record_verification_result(json!({
            "plan_id": execution.plan_id.clone(),
            "plan_version": execution.plan_version,
            "step_id": execution.step_id.clone(),
            "attempt": execution.attempt,
            "command": command,
            "exit_code": -1,
            "passed": false,
            "timed_out": false,
            "output_tail": reason,
            "applied_changes": execution.applied_changes.clone(),
        }))?;
        if self.session.step_state(&execution.step_id) == StepState::Verifying {
            self.session
                .transition_step(&execution.step_id, StepState::Failed)?;
        }
        Ok(())
    }

    /// Move a verifier-failed step back into `RETRYING` and return the session
    /// to `EXECUTING` so the next attempt can be dispatched.
    fn prepare_retry_after_verifying(&mut self, step_id: &StepId) -> Result<()> {
        self.session.transition_step(step_id, StepState::Retrying)?;
        self.session.transition(SessionState::Executing)?;
        Ok(())
    }

    /// Record a structured Escalation for the Manager and move the failed step
    /// and session into `REPLANNING`.
    fn escalate_step_failure(
        &mut self,
        active: &PlanRef,
        step: &PlanStep,
        kind: EscalationKind,
        trigger: String,
        failures: &[FailureEvidence],
    ) -> Result<()> {
        let task_id = self
            .session
            .task_id()
            .cloned()
            .ok_or_else(|| Error::Invalid("session has no active task".to_owned()))?;
        let escalation = Escalation {
            task_id,
            plan_id: active.plan_id.clone(),
            plan_version: active.version,
            kind,
            trigger,
            step_id: Some(step.id.clone()),
            evidence: failures.iter().map(FailureEvidence::to_json).collect(),
            proposal: None,
        };
        self.session.record_escalation(&escalation)?;

        if self.session.step_state(&step.id) == StepState::Failed {
            self.session
                .transition_step(&step.id, StepState::Retrying)?;
        }
        if self.session.step_state(&step.id) == StepState::Retrying {
            self.session
                .transition_step(&step.id, StepState::Replanning)?;
        }
        if matches!(
            self.session.state(),
            SessionState::Executing | SessionState::Verifying
        ) {
            self.session.transition(SessionState::Replanning)?;
        }
        Ok(())
    }

    fn require_proposed_plan(&self, plan_id: &PlanId, version: u32) -> Result<()> {
        if self.session.state() != SessionState::AwaitingPlanApproval {
            return Err(Error::Invalid(format!(
                "session is {}, not awaiting plan approval",
                self.session.state()
            )));
        }

        let result = self
            .session
            .latest_planning_result()?
            .ok_or_else(|| Error::Invalid("no planning result is available".to_owned()))?;

        if !result
            .plans
            .iter()
            .any(|plan| plan.plan_id == *plan_id && plan.version == version)
        {
            return Err(Error::Invalid(format!(
                "plan `{plan_id}` v{version} was not proposed in the latest planning result"
            )));
        }

        Ok(())
    }
}

fn select_step<'a>(
    plan: &'a Plan,
    session: &Session,
    requested: Option<&StepId>,
) -> Result<&'a PlanStep> {
    if let Some(step_id) = requested {
        return plan
            .steps
            .iter()
            .find(|step| step.id == *step_id)
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "step `{step_id}` is not part of plan `{}` v{}",
                    plan.plan_id, plan.version
                ))
            });
    }

    for step in ordered_steps(plan)? {
        let state = session.step_state(&step.id);
        let pending = matches!(state, StepState::Pending | StepState::Ready);
        let deps_complete = step
            .depends_on
            .iter()
            .all(|dependency| session.step_state(dependency) == StepState::Completed);
        if pending && deps_complete {
            return Ok(step);
        }
    }

    if plan
        .steps
        .iter()
        .all(|step| session.step_state(&step.id) == StepState::Completed)
    {
        Err(Error::Invalid(
            "all steps in the active plan are already complete".to_owned(),
        ))
    } else {
        Err(Error::Invalid(
            "no step is ready; complete pending dependencies first".to_owned(),
        ))
    }
}
