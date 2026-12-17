//! Session and step state machines from `spec/STATE_MACHINE.md`.
//!
//! Only transitions listed here are permitted. State changes are persisted in
//! `state.json` by [`crate::session::Session`].

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// High-level lifecycle state of a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SessionState {
    New,
    GatheringContext,
    Planning,
    AwaitingPlanApproval,
    AwaitingHuman,
    Executing,
    Paused,
    Replanning,
    Verifying,
    Completed,
    Rejected,
}

impl SessionState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::New => "NEW",
            Self::GatheringContext => "GATHERING_CONTEXT",
            Self::Planning => "PLANNING",
            Self::AwaitingPlanApproval => "AWAITING_PLAN_APPROVAL",
            Self::AwaitingHuman => "AWAITING_HUMAN",
            Self::Executing => "EXECUTING",
            Self::Paused => "PAUSED",
            Self::Replanning => "REPLANNING",
            Self::Verifying => "VERIFYING",
            Self::Completed => "COMPLETED",
            Self::Rejected => "REJECTED",
        }
    }

    /// Whether `next` is an allowed transition from `self`.
    pub const fn can_transition_to(self, next: Self) -> bool {
        use SessionState::*;
        matches!(
            (self, next),
            (New, GatheringContext)
                | (GatheringContext, Planning)
                | (Planning, AwaitingPlanApproval)
                | (Planning, AwaitingHuman)
                | (AwaitingPlanApproval, Planning)
                | (AwaitingPlanApproval, AwaitingHuman)
                | (AwaitingPlanApproval, Rejected)
                | (AwaitingPlanApproval, Executing)
                | (AwaitingHuman, Planning)
                | (AwaitingHuman, Executing)
                | (Executing, Paused)
                | (Executing, Replanning)
                | (Executing, Verifying)
                | (Paused, Executing)
                | (Paused, AwaitingHuman)
                | (Replanning, AwaitingPlanApproval)
                | (Replanning, AwaitingHuman)
                | (Verifying, Executing)
                | (Verifying, Completed)
                | (Verifying, Replanning)
                | (Verifying, Paused)
                | (Rejected, Planning)
                | (Rejected, AwaitingHuman)
        )
    }

    pub fn transition(self, next: Self) -> Result<Self> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(Error::SessionTransition {
                from: self,
                to: next,
            })
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed)
    }
}

impl fmt::Display for SessionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// State of one plan step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum StepState {
    Pending,
    Ready,
    Dispatched,
    Verifying,
    Completed,
    NeedsContext,
    Failed,
    Retrying,
    Replanning,
    Paused,
}

impl StepState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "PENDING",
            Self::Ready => "READY",
            Self::Dispatched => "DISPATCHED",
            Self::Verifying => "VERIFYING",
            Self::Completed => "COMPLETED",
            Self::NeedsContext => "NEEDS_CONTEXT",
            Self::Failed => "FAILED",
            Self::Retrying => "RETRYING",
            Self::Replanning => "REPLANNING",
            Self::Paused => "PAUSED",
        }
    }

    pub const fn can_transition_to(self, next: Self) -> bool {
        use StepState::*;
        matches!(
            (self, next),
            (Pending, Ready)
                | (Pending, Paused)
                | (Ready, Dispatched)
                | (Ready, Paused)
                | (Dispatched, Verifying)
                | (Dispatched, NeedsContext)
                | (Dispatched, Failed)
                | (Dispatched, Paused)
                | (Verifying, Completed)
                | (Verifying, Failed)
                | (Verifying, Paused)
                | (NeedsContext, Ready)
                | (NeedsContext, Paused)
                | (Failed, Retrying)
                | (Failed, Paused)
                | (Retrying, Dispatched)
                | (Retrying, Replanning)
                | (Retrying, Paused)
                | (Replanning, Pending)
                | (Paused, Ready)
                | (Paused, Pending)
        )
    }

    pub fn transition(self, next: Self) -> Result<Self> {
        if self.can_transition_to(next) {
            Ok(next)
        } else {
            Err(Error::StepTransition {
                from: self,
                to: next,
            })
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed)
    }
}

impl fmt::Display for StepState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
