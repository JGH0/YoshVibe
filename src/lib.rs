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
//! - Phase 6: token/cost usage by role and session, context-package size and
//!   curation-savings measurement, prompt-injection defenses/tests, and audit
//!   output for plan decisions and scope enforcement.
//!
//! The JSON Schemas in `spec/schemas/` are embedded at compile time and remain
//! the authority for message shape. Types add ergonomics and a second layer of
//! semantic checks; they do not replace schema validation.

pub mod audit;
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
pub mod usage;
pub mod verify;
pub mod worker;

pub use audit::{AuditEntry, AuditKind, audit_entries, format_audit_entries, format_audit_report};
pub use chat::{ChatOptions, run_chat};
pub use conductor::{Conductor, ExecutionMode, StepExecution};
pub use config::{
    ContextOptions, ContextPackage, ContextPackageSize, build_context, estimate_repository_tokens,
};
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
    ModelCaps, ModelPricing, ModelRef, ModelRole, PROVIDER_TEMPLATES, ProjectConfig,
    ProviderConfig, ProviderKind, list_models, pricing_for_provider, pricing_for_provider_id,
    resolve_api_key, valid_id,
};
pub use render::{format_planning_result, format_step_execution};
pub use scope::{
    AppliedChange, ChangeAction, ScopeCheck, apply_changes, audit_scope, glob_matches,
    is_path_allowed, normalize_relative_path, validate_changes,
};
pub use session::{STATE_SCHEMA_VERSION, Session, SessionRecord};
pub use state::{SessionState, StepState};
pub use usage::{
    APPROX_BYTES_PER_TOKEN, CallUsage, ContextMeasurement, ContextStats, ContextTarget, RoleUsage,
    Tracked, UsageSummary, estimate_tokens,
};
pub use verify::{VerificationOptions, VerificationOutcome, run_verification};
pub use worker::{OllamaWorker, OpenAiWorker, WorkerAdapter, WorkerRouter};
