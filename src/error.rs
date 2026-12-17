use crate::state::{SessionState, StepState};

/// Errors produced at contract, state-machine, and persistence boundaries.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The value did not satisfy its JSON Schema.
    #[error("{contract}: schema validation failed: {details}")]
    Schema {
        contract: &'static str,
        details: String,
    },

    /// The value satisfied the schema but could not be decoded into its Rust type.
    #[error("{contract}: could not decode message: {message}")]
    Decode {
        contract: &'static str,
        message: String,
    },

    /// The value satisfied the schema but violated a semantic contract rule.
    #[error("{contract}: invalid: {message}")]
    Semantic {
        contract: &'static str,
        message: String,
    },

    /// Caller supplied something that is invalid independently of a contract.
    #[error("invalid input: {0}")]
    Invalid(String),

    /// The Manager model adapter failed.
    #[error("model adapter error: {0}")]
    Manager(String),

    /// The Worker model adapter failed.
    #[error("worker adapter error: {0}")]
    Worker(String),

    /// A deterministic verification command failed to run.
    #[error("verification error: {0}")]
    Verification(String),

    /// A session state transition is not permitted by `spec/STATE_MACHINE.md`.
    #[error("invalid session state transition: {from} -> {to}")]
    SessionTransition {
        from: SessionState,
        to: SessionState,
    },

    /// A step state transition is not permitted by `spec/STATE_MACHINE.md`.
    #[error("invalid step state transition: {from} -> {to}")]
    StepTransition { from: StepState, to: StepState },

    /// The requested session does not exist on disk.
    #[error("session not found: {0}")]
    SessionNotFound(String),

    /// Structured session state on disk is unreadable or inconsistent.
    #[error("corrupt session state at {path}: {message}")]
    CorruptState { path: String, message: String },

    /// An append-only event log line is unreadable or fails validation.
    #[error("corrupt event log at {path}:{line}: {message}")]
    CorruptLog {
        path: String,
        line: usize,
        message: String,
    },

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

impl Error {
    pub(crate) fn semantic(contract: &'static str, message: impl Into<String>) -> Self {
        Self::Semantic {
            contract,
            message: message.into(),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
