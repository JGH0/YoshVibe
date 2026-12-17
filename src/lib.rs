//! YoshVibe (`yvibe`) — terminal-first hierarchical multi-agent development framework.
//!
//! Implemented so far:
//!
//! - Phase 1: contract types, two-layer validation, append-only event log,
//!   structured state, and checked state machines.
//! - Phase 2: Conductor context packaging, Manager model adapters, plan
//!   presentation, and approval/changes/rejection workflow.
//! - Phase 3: Worker model adapters, literal context materialisation, edit
//!   scope enforcement, single-step dispatch, WorkerResult validation, and
//!   deterministic verification.
//! - Phase 4: topological sequential multi-step execution, bounded retries
//!   with failure evidence, and Manager escalation on exhausted failures.
//! - Phase 5: evidence-bearing replanning with mandatory reapproval,
//!   preservation of completed work, pause/resume with pending human
//!   questions, and summary/state/event-log restoration.
//!
//! The JSON Schemas in `spec/schemas/` are embedded at compile time and remain
//! the authority for message shape. Types add ergonomics and a second layer of
//! semantic checks; they do not replace schema validation.

pub mod chat;
pub mod conductor;
pub mod config;
pub mod context;
pub mod contract;
pub mod credentials;
pub mod error;
pub mod event_log;
pub mod ids;
pub mod manager;
pub mod materialize;
pub mod model;
pub mod project;
pub mod provider;
pub mod render;
pub mod scope;
pub mod session;
pub mod state;
pub mod verify;
pub mod worker;

pub use chat::{ChatOptions, run_chat};
pub use conductor::{Conductor, ExecutionMode, StepExecution};
pub use config::{ContextOptions, ContextPackage, build_context};
pub use contract::Contract;
pub use credentials::Credentials;
pub use error::{Error, Result};
pub use event_log::EventLog;
pub use ids::{EventId, PlanId, PlanRef, QuestionId, SessionId, StepId, TaskId};
pub use manager::{ManagerAdapter, ModelRouter, OllamaConfig, OpenAiConfig};
pub use materialize::{context_hash, materialize_context};
pub use model::*;
pub use project::ProjectPaths;
pub use provider::{
    ModelCaps, ModelRef, ModelRole, PROVIDER_TEMPLATES, ProjectConfig, ProviderConfig,
    ProviderKind, list_models, resolve_api_key, valid_id,
};
pub use render::{format_planning_result, format_step_execution};
pub use scope::{
    AppliedChange, ChangeAction, apply_changes, glob_matches, is_path_allowed,
    normalize_relative_path, validate_changes,
};
pub use session::{STATE_SCHEMA_VERSION, Session, SessionRecord};
pub use state::{SessionState, StepState};
pub use verify::{VerificationOptions, VerificationOutcome, run_verification};
pub use worker::{OllamaWorker, OpenAiWorker, WorkerAdapter, WorkerRouter};
