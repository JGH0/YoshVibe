//! Stable identifiers.
//!
//! IDs are transparent string newtypes so they serialise exactly as the JSON
//! Schemas expect. The Conductor generates task/session/event IDs; plan and step
//! IDs originate from the Manager and are validated before use.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            /// Generate a new random, prefixed identifier.
            #[allow(clippy::new_without_default)]
            pub fn new() -> Self {
                Self(format!("{}-{}", $prefix, uuid::Uuid::new_v4()))
            }

            /// Wrap an existing string without generating a new identifier.
            pub fn from_string(value: impl Into<String>) -> Self {
                Self(value.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn into_string(self) -> String {
                self.0
            }

            /// Whether this identifier is safe to use as a single path component.
            ///
            /// IDs are frequently used as directory names. Reject separators,
            /// traversal components, and control characters even though schema
            /// validation only requires a non-empty string.
            pub fn is_path_safe(&self) -> bool {
                let value = self.0.as_str();
                !value.is_empty()
                    && value.len() <= 128
                    && value != "."
                    && value != ".."
                    && value
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                &self.0
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_owned())
            }
        }

        impl FromStr for $name {
            type Err = Error;

            fn from_str(value: &str) -> Result<Self> {
                if value.trim().is_empty() {
                    return Err(Error::Invalid(format!(
                        "{} must not be empty",
                        stringify!($name)
                    )));
                }
                Ok(Self(value.to_owned()))
            }
        }
    };
}

define_id!(
    /// Identifies one user task inside a session.
    TaskId,
    "task"
);
define_id!(
    /// Identifies one Conductor session.
    SessionId,
    "sess"
);
define_id!(
    /// Identifies a plan proposed by the Manager.
    PlanId,
    "plan"
);
define_id!(
    /// Identifies a step inside a plan.
    StepId,
    "step"
);
define_id!(
    /// Identifies an entry in the append-only session event log.
    EventId,
    "evt"
);
define_id!(
    /// Identifies a question asked to the human.
    QuestionId,
    "q"
);

impl EventId {
    /// Build the deterministic per-session event identifier for `seq`.
    pub fn from_seq(seq: u64) -> Self {
        Self(format!("evt-{seq:08}"))
    }

    /// Extract the sequence number from an identifier built by [`EventId::from_seq`].
    pub fn seq(&self) -> Option<u64> {
        self.0.strip_prefix("evt-")?.parse().ok()
    }
}

/// Binds approval and execution to one exact, immutable plan version.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRef {
    pub plan_id: PlanId,
    pub version: u32,
}
