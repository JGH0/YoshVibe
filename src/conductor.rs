//! Phase 2 Conductor workflow: plan, approve, request changes, reject.
//!
//! Execution is deliberately absent. `ExecutionMode::DryRun` is the Phase 2
//! default and refuses every Worker dispatch; approval still records the active
//! plan and pauses the session so the decision is resumable.

use std::path::Path;

use chrono::Utc;

use crate::config::ContextPackage;
use crate::error::{Error, Result};
use crate::ids::{PlanId, PlanRef, SessionId};
use crate::manager::ManagerAdapter;
use crate::model::{
    ApprovalDecision, PlanApproval, PlanRequest, PlanningResult, Task, WorkerDispatch,
};
use crate::project::ProjectPaths;
use crate::session::Session;
use crate::state::SessionState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Approve plans and record them, but never dispatch a Worker.
    DryRun,
    /// Reserved for Phase 3. A real Worker adapter is not implemented yet.
    Execute,
}

pub struct Conductor<M: ManagerAdapter> {
    session: Session,
    manager: M,
    mode: ExecutionMode,
}

impl<M: ManagerAdapter> Conductor<M> {
    pub fn new(session: Session, manager: M, mode: ExecutionMode) -> Self {
        Self {
            session,
            manager,
            mode,
        }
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

    /// Phase 2 guard: dry-run never dispatches a Worker.
    pub fn dispatch_worker(&mut self, _dispatch: &WorkerDispatch) -> Result<()> {
        match self.mode {
            ExecutionMode::DryRun => Err(Error::Invalid(
                "dry-run mode forbids Worker dispatch".to_owned(),
            )),
            ExecutionMode::Execute => Err(Error::Invalid(
                "Worker execution is not implemented in Phase 2".to_owned(),
            )),
        }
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
