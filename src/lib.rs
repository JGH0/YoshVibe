//! YoshVibe (`yvibe`) — terminal-first hierarchical multi-agent development framework.
//!
//! Implemented so far:
//!
//! - Phase 1: contract types, two-layer validation, append-only event log,
//!   structured state, and checked state machines.
//! - Phase 2 (in progress): Conductor context packaging, an Ollama Manager
//!   adapter, plan presentation, and approval/changes/rejection workflow.
//!   Worker execution remains disabled.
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
pub mod model;
pub mod project;
pub mod provider;
pub mod render;
pub mod session;
pub mod state;

pub use chat::{ChatOptions, run_chat};
pub use conductor::{Conductor, ExecutionMode};
pub use config::{ContextOptions, ContextPackage, build_context};
pub use contract::Contract;
pub use credentials::Credentials;
pub use error::{Error, Result};
pub use event_log::EventLog;
pub use ids::{EventId, PlanId, PlanRef, QuestionId, SessionId, StepId, TaskId};
pub use manager::{ManagerAdapter, ModelRouter, OllamaConfig, OpenAiConfig};
pub use model::*;
pub use project::ProjectPaths;
pub use provider::{
    ModelCaps, ModelRef, ModelRole, PROVIDER_TEMPLATES, ProjectConfig, ProviderConfig,
    ProviderKind, list_models, resolve_api_key, valid_id,
};
pub use render::format_planning_result;
pub use session::{STATE_SCHEMA_VERSION, Session, SessionRecord};
pub use state::{SessionState, StepState};
