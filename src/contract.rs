//! Contract validation at agent boundaries.
//!
//! Every message is validated in two layers:
//!
//! 1. JSON Schema (embedded from `spec/schemas/`, compiled once and cached).
//! 2. Semantic rules that JSON Schema cannot express (dependency cycles,
//!    approval/decision consistency, status-specific fields, and so on).
//!
//! Validation is applied both to incoming values and to values the Conductor
//! emits, so a bug cannot write a malformed message into the event log.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use jsonschema::Validator;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::error::{Error, Result};

/// A message contract backed by one JSON Schema.
pub trait Contract: Serialize + DeserializeOwned + Sized {
    /// Contract name, used in diagnostics and the validator cache.
    const NAME: &'static str;
    /// Embedded schema source.
    const SCHEMA: &'static str;

    /// Rules that JSON Schema cannot express.
    fn validate_semantics(&self) -> Result<()> {
        Ok(())
    }

    /// Validate and decode an incoming JSON value.
    fn from_json_value(value: &Value) -> Result<Self> {
        validate_against_schema(Self::NAME, Self::SCHEMA, value)?;
        let decoded: Self =
            serde_json::from_value(value.clone()).map_err(|error| Error::Decode {
                contract: Self::NAME,
                message: error.to_string(),
            })?;
        decoded.validate_semantics()?;
        Ok(decoded)
    }

    /// Validate and decode an incoming JSON string.
    fn from_json_str(source: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(source)?;
        Self::from_json_value(&value)
    }

    /// Validate a JSON value without keeping the decoded message.
    fn validate_json(value: &Value) -> Result<()> {
        Self::from_json_value(value).map(|_| ())
    }

    /// Serialise an outgoing message and validate it before it leaves the Conductor.
    fn to_json_value(&self) -> Result<Value> {
        let value = serde_json::to_value(self)?;
        validate_against_schema(Self::NAME, Self::SCHEMA, &value)?;
        self.validate_semantics()?;
        Ok(value)
    }

    /// Validate an in-memory message as if it were outgoing.
    fn validate(&self) -> Result<()> {
        self.to_json_value().map(|_| ())
    }

    fn to_json_string(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.to_json_value()?)?)
    }

    fn to_json_string_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(&self.to_json_value()?)?)
    }
}

fn validator_for(name: &'static str, schema_source: &'static str) -> Result<Arc<Validator>> {
    static CACHE: OnceLock<Mutex<HashMap<&'static str, Arc<Validator>>>> = OnceLock::new();

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if let Some(validator) = cache.get(name) {
        return Ok(Arc::clone(validator));
    }

    let schema: Value = serde_json::from_str(schema_source).map_err(|error| {
        Error::Invalid(format!(
            "embedded schema `{name}` is not valid JSON: {error}"
        ))
    })?;

    // `format` is annotation-only in draft 2020-12 by default; the contracts rely
    // on `date-time` being checked.
    let validator = jsonschema::draft202012::options()
        .should_validate_formats(true)
        .build(&schema)
        .map_err(|error| {
            Error::Invalid(format!(
                "embedded schema `{name}` failed to compile: {error}"
            ))
        })?;

    let validator = Arc::new(validator);
    cache.insert(name, Arc::clone(&validator));
    Ok(validator)
}

fn validate_against_schema(
    name: &'static str,
    schema_source: &'static str,
    value: &Value,
) -> Result<()> {
    let validator = validator_for(name, schema_source)?;
    let errors: Vec<String> = validator
        .iter_errors(value)
        .map(|error| {
            let path = error.instance_path().to_string();
            if path.is_empty() {
                error.to_string()
            } else {
                format!("{path}: {error}")
            }
        })
        .collect();

    if errors.is_empty() {
        Ok(())
    } else {
        Err(Error::Schema {
            contract: name,
            details: errors.join("; "),
        })
    }
}
