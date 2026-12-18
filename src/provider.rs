//! Model providers, role-based model chains, project config, and credentials.
//!
//! Shareable project configuration lives in `.yvibe/config.json`. API keys are
//! never written there; they come from a provider's environment variable or
//! from `$XDG_CONFIG_HOME/yvibe/credentials.json` (created with `0600`).

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::project::ProjectPaths;

/// Version of the on-disk `.yvibe/config.json` shape.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

/// Default maximum tokens generated per Manager attempt.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 8192;
/// Default model context window in tokens.
pub const DEFAULT_CONTEXT_WINDOW: u32 = 32768;

/// Wire protocol used by a provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Ollama's native `/api/chat` endpoint with JSON-schema formats.
    Ollama,
    /// OpenAI-compatible `/chat/completions` and `/models` endpoints.
    OpenAiCompatible,
}

impl ProviderKind {
    pub const fn requires_key(self) -> bool {
        matches!(self, Self::OpenAiCompatible)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Ollama => "Ollama",
            Self::OpenAiCompatible => "OpenAI-compatible",
        }
    }
}

/// One configured model provider.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    pub id: String,
    pub label: String,
    pub kind: ProviderKind,
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
}

impl ProviderConfig {
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        kind: ProviderKind,
        base_url: impl Into<String>,
        api_key_env: Option<String>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            kind,
            base_url: normalize_base_url(&base_url.into()),
            api_key_env,
        }
    }

    pub fn display_name(&self) -> String {
        format!("{} ({})", self.label, self.id)
    }
}

/// One model on one provider.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
}

impl ModelRef {
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }

    pub fn label(&self) -> String {
        format!("{}/{}", self.provider, self.model)
    }
}

/// A role whose model chain can be configured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// The Conductor — coordinates the session, packages context, and presents plans.
    Conductor,
    /// The Manager — strong planning and reasoning model.
    Manager,
    /// Workers — implementation models that execute narrowly scoped tasks.
    Worker,
}

impl ModelRole {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Conductor => "Conductor",
            Self::Manager => "Manager",
            Self::Worker => "Worker",
        }
    }

    pub const fn description(self) -> &'static str {
        match self {
            Self::Conductor => "context packaging and coordination (future)",
            Self::Manager => "planning and replanning",
            Self::Worker => "scoped implementation",
        }
    }
}

/// Approximate token pricing for a provider (USD per one million tokens).
///
/// These are rough defaults matching the provider presets; usage is still
/// recorded in tokens when a provider has no known price.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPricing {
    pub input_per_million_usd: f64,
    pub output_per_million_usd: f64,
}

impl Default for ModelPricing {
    fn default() -> Self {
        Self {
            input_per_million_usd: 0.0,
            output_per_million_usd: 0.0,
        }
    }
}

impl ModelPricing {
    pub const fn new(input_per_million_usd: f64, output_per_million_usd: f64) -> Self {
        Self {
            input_per_million_usd,
            output_per_million_usd,
        }
    }

    pub fn cost_usd(&self, input_tokens: u64, output_tokens: u64) -> f64 {
        (input_tokens as f64 / 1_000_000.0 * self.input_per_million_usd)
            + (output_tokens as f64 / 1_000_000.0 * self.output_per_million_usd)
    }
}

/// Pricing defaults for known provider presets.
pub fn pricing_for_provider_id(id: &str, kind: ProviderKind) -> ModelPricing {
    match id {
        "openrouter" => ModelPricing::new(0.50, 1.50),
        "deepseek" => ModelPricing::new(0.14, 0.28),
        "google-ai" => ModelPricing::new(0.075, 0.30),
        "ollama-local" => ModelPricing::default(),
        _ => match kind {
            ProviderKind::Ollama => ModelPricing::default(),
            ProviderKind::OpenAiCompatible => ModelPricing::new(0.50, 1.50),
        },
    }
}

/// Pricing for one configured provider.
pub fn pricing_for_provider(provider: &ProviderConfig) -> ModelPricing {
    pricing_for_provider_id(&provider.id, provider.kind)
}

/// Ordered model chains per role. The first model is primary; the rest are
/// fallbacks tried in order when a call fails.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleModels {
    #[serde(default)]
    pub conductor: Vec<ModelRef>,
    #[serde(default)]
    pub manager: Vec<ModelRef>,
    #[serde(default)]
    pub worker: Vec<ModelRef>,
}

impl RoleModels {
    pub fn get(&self, role: ModelRole) -> &[ModelRef] {
        match role {
            ModelRole::Conductor => &self.conductor,
            ModelRole::Manager => &self.manager,
            ModelRole::Worker => &self.worker,
        }
    }

    pub fn set(&mut self, role: ModelRole, models: Vec<ModelRef>) {
        match role {
            ModelRole::Conductor => self.conductor = models,
            ModelRole::Manager => self.manager = models,
            ModelRole::Worker => self.worker = models,
        }
    }
}

/// Token caps applied to model calls for this project.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCaps {
    /// Maximum tokens generated per Manager attempt (includes reasoning tokens).
    pub max_output_tokens: u32,
    /// Model context window in tokens.
    pub context_window: u32,
}

impl Default for ModelCaps {
    fn default() -> Self {
        Self {
            max_output_tokens: DEFAULT_MAX_OUTPUT_TOKENS,
            context_window: DEFAULT_CONTEXT_WINDOW,
        }
    }
}

/// Shareable project configuration from `.yvibe/config.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectConfig {
    pub schema_version: u32,
    pub providers: Vec<ProviderConfig>,
    pub roles: RoleModels,
    #[serde(default)]
    pub caps: ModelCaps,
}

impl ProjectConfig {
    /// Build the default config using the current local Ollama settings.
    pub fn default_for(model: &str, host: &str) -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            providers: vec![ProviderConfig::new(
                "ollama-local",
                "Ollama (local)",
                ProviderKind::Ollama,
                normalize_base_url(host),
                None,
            )],
            roles: RoleModels {
                conductor: vec![ModelRef::new("ollama-local", model)],
                manager: vec![ModelRef::new("ollama-local", model)],
                worker: Vec::new(),
            },
            caps: ModelCaps::default(),
        }
    }

    pub fn load(paths: &ProjectPaths) -> Result<Option<Self>> {
        let path = paths.config_path();
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };

        let config: Self = serde_json::from_slice(&bytes).map_err(|error| Error::CorruptState {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
        config.validate()?;
        Ok(Some(config))
    }

    pub fn load_or_default(paths: &ProjectPaths, model: &str, host: &str) -> Result<(Self, bool)> {
        match Self::load(paths)? {
            Some(config) => Ok((config, false)),
            None => Ok((Self::default_for(model, host), true)),
        }
    }

    pub fn save(&self, paths: &ProjectPaths) -> Result<()> {
        self.validate()?;
        fs::create_dir_all(paths.yvibe_dir())?;
        let path = paths.config_path();
        let temporary = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(&temporary, bytes)?;
        fs::rename(&temporary, &path)?;
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != CONFIG_SCHEMA_VERSION {
            return Err(Error::Invalid(format!(
                "unsupported model config schema version {}",
                self.schema_version
            )));
        }

        let mut provider_ids = HashSet::new();
        for provider in &self.providers {
            if !valid_id(&provider.id) {
                return Err(Error::Invalid(format!(
                    "provider id `{}` must use letters, digits, `-`, `_`, or `.`",
                    provider.id
                )));
            }
            if !provider_ids.insert(provider.id.as_str()) {
                return Err(Error::Invalid(format!(
                    "duplicate provider id `{}`",
                    provider.id
                )));
            }
            if provider.base_url.trim().is_empty() {
                return Err(Error::Invalid(format!(
                    "provider `{}` has an empty base URL",
                    provider.id
                )));
            }
            if !provider.base_url.starts_with("http://")
                && !provider.base_url.starts_with("https://")
            {
                return Err(Error::Invalid(format!(
                    "provider `{}` base URL must start with http:// or https://",
                    provider.id
                )));
            }
            if let Some(env_name) = &provider.api_key_env {
                if env_name.trim().is_empty() {
                    return Err(Error::Invalid(format!(
                        "provider `{}` has an empty api_key_env",
                        provider.id
                    )));
                }
            }
        }

        if self.caps.max_output_tokens == 0 {
            return Err(Error::Invalid(
                "max_output_tokens must be greater than zero".to_owned(),
            ));
        }
        if self.caps.context_window == 0 {
            return Err(Error::Invalid(
                "context_window must be greater than zero".to_owned(),
            ));
        }
        if self.caps.max_output_tokens > self.caps.context_window {
            return Err(Error::Invalid(format!(
                "max_output_tokens ({}) cannot exceed context_window ({})",
                self.caps.max_output_tokens, self.caps.context_window
            )));
        }

        for role in [ModelRole::Conductor, ModelRole::Manager, ModelRole::Worker] {
            let mut seen = HashSet::new();
            for model in self.roles.get(role) {
                if model.model.trim().is_empty() {
                    return Err(Error::Invalid(format!(
                        "{} has a model with an empty name",
                        role.label()
                    )));
                }
                if !provider_ids.contains(model.provider.as_str()) {
                    return Err(Error::Invalid(format!(
                        "{} model `{}` references unknown provider `{}`",
                        role.label(),
                        model.model,
                        model.provider
                    )));
                }
                if !seen.insert((model.provider.as_str(), model.model.as_str())) {
                    return Err(Error::Invalid(format!(
                        "{} chain contains duplicate model `{}`",
                        role.label(),
                        model.label()
                    )));
                }
            }
        }

        Ok(())
    }

    pub fn provider(&self, id: &str) -> Option<&ProviderConfig> {
        self.providers.iter().find(|provider| provider.id == id)
    }

    pub fn upsert_provider(&mut self, provider: ProviderConfig) {
        if let Some(existing) = self
            .providers
            .iter_mut()
            .find(|existing| existing.id == provider.id)
        {
            *existing = provider;
        } else {
            self.providers.push(provider);
        }
    }

    pub fn models(&self, role: ModelRole) -> &[ModelRef] {
        self.roles.get(role)
    }

    pub fn set_models(&mut self, role: ModelRole, models: Vec<ModelRef>) {
        self.roles.set(role, models);
    }

    /// Estimated cost in USD for one model's token counts.
    pub fn cost_for_model(&self, model: &ModelRef, input_tokens: u64, output_tokens: u64) -> f64 {
        self.provider(&model.provider)
            .map(|provider| pricing_for_provider(provider).cost_usd(input_tokens, output_tokens))
            .unwrap_or(0.0)
    }

    /// Estimated cost in USD using the primary configured model for a role.
    pub fn cost_for_role(&self, role: ModelRole, input_tokens: u64, output_tokens: u64) -> f64 {
        self.models(role)
            .first()
            .map(|model| self.cost_for_model(model, input_tokens, output_tokens))
            .unwrap_or(0.0)
    }

    pub fn set_caps(&mut self, caps: ModelCaps) -> Result<()> {
        let previous = self.caps;
        self.caps = caps;
        if let Err(error) = self.validate() {
            self.caps = previous;
            return Err(error);
        }
        Ok(())
    }

    /// Apply explicit command-line Ollama overrides in memory.
    ///
    /// `--model` replaces the Manager primary with a local Ollama model;
    /// `--host` updates the local Ollama provider's base URL.
    pub fn apply_ollama_overrides(&mut self, model: Option<&str>, host: Option<&str>) {
        if let Some(host) = host {
            let provider = self
                .providers
                .iter_mut()
                .find(|provider| provider.id == "ollama-local");
            match provider {
                Some(provider) => provider.base_url = normalize_base_url(host),
                None => self.providers.push(ProviderConfig::new(
                    "ollama-local",
                    "Ollama (local)",
                    ProviderKind::Ollama,
                    normalize_base_url(host),
                    None,
                )),
            }
        }
        if let Some(model) = model {
            if self.provider("ollama-local").is_none() {
                self.providers.push(ProviderConfig::new(
                    "ollama-local",
                    "Ollama (local)",
                    ProviderKind::Ollama,
                    normalize_base_url("http://127.0.0.1:11434"),
                    None,
                ));
            }
            let mut chain = self.roles.manager.clone();
            let replacement = ModelRef::new("ollama-local", model);
            if let Some(position) = chain
                .iter()
                .position(|entry| entry.provider == "ollama-local")
            {
                chain[position] = replacement;
            } else {
                chain.insert(0, replacement);
            }
            let mut seen = HashSet::new();
            chain.retain(|entry| seen.insert(entry.clone()));
            self.roles.manager = chain;
        }
    }
}

/// API keys stored outside the repository.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Credentials {
    #[serde(default)]
    keys: BTreeMap<String, String>,
}

impl Credentials {
    pub fn load() -> Result<Self> {
        Self::load_from(&Self::default_path()?)
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::default());
            }
            Err(error) => return Err(error.into()),
        };
        serde_json::from_slice(&bytes).map_err(|error| Error::CorruptState {
            path: path.display().to_string(),
            message: error.to_string(),
        })
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::default_path()?)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
            }
        }

        let temporary = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(self)?;

        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }

        Ok(())
    }

    pub fn default_path() -> Result<PathBuf> {
        if let Some(directory) = env::var_os("XDG_CONFIG_HOME") {
            if !directory.is_empty() {
                return Ok(PathBuf::from(directory).join("yvibe/credentials.json"));
            }
        }
        if let Some(home) = env::var_os("HOME") {
            if !home.is_empty() {
                return Ok(PathBuf::from(home).join(".config/yvibe/credentials.json"));
            }
        }
        Err(Error::Invalid(
            "cannot determine a config directory for credentials; set XDG_CONFIG_HOME or HOME"
                .to_owned(),
        ))
    }

    pub fn get(&self, provider_id: &str) -> Option<&str> {
        self.keys.get(provider_id).map(String::as_str)
    }

    pub fn set(&mut self, provider_id: impl Into<String>, key: impl Into<String>) {
        self.keys.insert(provider_id.into(), key.into());
    }

    pub fn remove(&mut self, provider_id: &str) {
        self.keys.remove(provider_id);
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Resolve a provider key: its environment variable first, then the local
/// credentials file.
pub fn resolve_api_key(provider: &ProviderConfig, credentials: &Credentials) -> Option<String> {
    if let Some(env_name) = &provider.api_key_env {
        if let Ok(value) = env::var(env_name) {
            let value = value.trim();
            if !value.is_empty() {
                return Some(value.to_owned());
            }
        }
    }
    credentials.get(&provider.id).map(ToOwned::to_owned)
}

/// A provider preset offered by `/connect`.
#[derive(Clone, Copy, Debug)]
pub struct ProviderTemplate {
    pub id: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    pub kind: ProviderKind,
    pub api_key_env: Option<&'static str>,
}

pub const PROVIDER_TEMPLATES: &[ProviderTemplate] = &[
    ProviderTemplate {
        id: "openrouter",
        label: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        kind: ProviderKind::OpenAiCompatible,
        api_key_env: Some("OPENROUTER_API_KEY"),
    },
    ProviderTemplate {
        id: "deepseek",
        label: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        kind: ProviderKind::OpenAiCompatible,
        api_key_env: Some("DEEPSEEK_API_KEY"),
    },
    ProviderTemplate {
        id: "google-ai",
        label: "Google AI (Gemini)",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        kind: ProviderKind::OpenAiCompatible,
        api_key_env: Some("GEMINI_API_KEY"),
    },
    ProviderTemplate {
        id: "custom-openai",
        label: "Custom OpenAI-compatible",
        base_url: "",
        kind: ProviderKind::OpenAiCompatible,
        api_key_env: None,
    },
    ProviderTemplate {
        id: "ollama-local",
        label: "Ollama (local)",
        base_url: "http://127.0.0.1:11434",
        kind: ProviderKind::Ollama,
        api_key_env: None,
    },
];

/// List models exposed by one provider.
pub fn list_models(
    provider: &ProviderConfig,
    api_key: Option<&str>,
    timeout: Duration,
) -> Result<Vec<String>> {
    let client = Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|error| Error::Manager(format!("could not build HTTP client: {error}")))?;

    let url = match provider.kind {
        ProviderKind::Ollama => format!("{}/api/tags", provider.base_url),
        ProviderKind::OpenAiCompatible => format!("{}/models", provider.base_url),
    };

    let mut request = client.get(&url).header(USER_AGENT, user_agent());
    if let Some(key) = api_key {
        request = request.header(AUTHORIZATION, format!("Bearer {key}"));
    }

    let response = request.send().map_err(|error| {
        Error::Manager(format!(
            "could not list models from `{}` at {url}: {error}",
            provider.id
        ))
    })?;
    let status = response.status();
    let text = response
        .text()
        .map_err(|error| Error::Manager(format!("could not read model list: {error}")))?;

    if !status.is_success() {
        return Err(Error::Manager(format!(
            "`{}` returned HTTP {status} while listing models: {}",
            provider.id,
            truncate(&text, 500)
        )));
    }

    let value: Value = serde_json::from_str(&text)
        .map_err(|error| Error::Manager(format!("invalid model list JSON: {error}")))?;

    let mut models: Vec<String> = match provider.kind {
        ProviderKind::Ollama => value
            .get("models")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.get("name").and_then(Value::as_str))
            .map(ToOwned::to_owned)
            .collect(),
        ProviderKind::OpenAiCompatible => value
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.get("id").and_then(Value::as_str))
            .map(ToOwned::to_owned)
            .collect(),
    };

    models.sort();
    models.dedup();
    Ok(models)
}

pub fn normalize_base_url(url: &str) -> String {
    let url = url.trim().trim_end_matches('/');
    if url.contains("://") {
        url.to_owned()
    } else {
        format!("http://{url}")
    }
}

pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
}

pub fn user_agent() -> String {
    format!("yvibe/{}", env!("CARGO_PKG_VERSION"))
}

fn truncate(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_points_at_local_ollama() {
        let config = ProjectConfig::default_for("flint-1.1:latest", "127.0.0.1:11434");
        assert_eq!(config.roles.manager.len(), 1);
        assert_eq!(config.roles.manager[0].provider, "ollama-local");
        assert_eq!(
            config.provider("ollama-local").unwrap().base_url,
            "http://127.0.0.1:11434"
        );
        config.validate().unwrap();
    }

    #[test]
    fn model_override_replaces_the_local_primary() {
        let mut config = ProjectConfig::default_for("old", "127.0.0.1:11434");
        config
            .roles
            .manager
            .push(ModelRef::new("ollama-local", "backup"));
        config.apply_ollama_overrides(Some("new"), Some("localhost:11434"));
        assert_eq!(config.roles.manager[0].model, "new");
        assert!(
            config
                .roles
                .manager
                .iter()
                .any(|model| model.model == "backup")
        );
        assert_eq!(
            config.provider("ollama-local").unwrap().base_url,
            "http://localhost:11434"
        );
    }

    #[test]
    fn duplicate_models_are_rejected() {
        let mut config = ProjectConfig::default_for("flint", "127.0.0.1:11434");
        config
            .roles
            .manager
            .push(ModelRef::new("ollama-local", "flint"));
        assert!(config.validate().is_err());
    }

    #[test]
    fn credentials_round_trip_with_restricted_permissions() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("credentials.json");
        let mut credentials = Credentials::default();
        credentials.set("openrouter", "secret");
        credentials.save_to(&path).unwrap();

        let loaded = Credentials::load_from(&path).unwrap();
        assert_eq!(loaded.get("openrouter"), Some("secret"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn provider_ids_are_validated() {
        assert!(valid_id("ollama-local"));
        assert!(valid_id("google-ai"));
        assert!(!valid_id("../escape"));
        assert!(!valid_id("has space"));
    }

    #[test]
    fn config_round_trips_through_the_project_layout() {
        let directory = tempfile::tempdir().unwrap();
        let paths = ProjectPaths::new(directory.path());
        paths.ensure_layout().unwrap();

        let mut config = ProjectConfig::default_for("flint-1.1:latest", "127.0.0.1:11434");
        config.upsert_provider(ProviderConfig::new(
            "openrouter",
            "OpenRouter",
            ProviderKind::OpenAiCompatible,
            "https://openrouter.ai/api/v1",
            Some("OPENROUTER_API_KEY".to_owned()),
        ));
        config
            .roles
            .manager
            .push(ModelRef::new("openrouter", "vendor/model"));
        config.save(&paths).unwrap();

        let loaded = ProjectConfig::load(&paths).unwrap().expect("saved config");
        assert_eq!(loaded, config);
        assert!(paths.config_path().exists());
        assert!(paths.config_path().ends_with(".yvibe/config.json"));
    }

    #[test]
    fn caps_default_and_are_validated() {
        let config = ProjectConfig::default_for("flint", "127.0.0.1:11434");
        assert_eq!(config.caps.max_output_tokens, 8192);
        assert_eq!(config.caps.context_window, 32768);

        let mut config = config;
        assert!(
            config
                .set_caps(ModelCaps {
                    max_output_tokens: 0,
                    context_window: 32768,
                })
                .is_err()
        );
        assert!(
            config
                .set_caps(ModelCaps {
                    max_output_tokens: 40000,
                    context_window: 32768,
                })
                .is_err()
        );
        assert_eq!(config.caps, ModelCaps::default());

        config
            .set_caps(ModelCaps {
                max_output_tokens: 16384,
                context_window: 65536,
            })
            .unwrap();
        assert_eq!(config.caps.max_output_tokens, 16384);
        assert_eq!(config.caps.context_window, 65536);
    }

    #[test]
    fn model_referencing_an_unknown_provider_is_rejected() {
        let mut config = ProjectConfig::default_for("flint", "127.0.0.1:11434");
        config.roles.manager.push(ModelRef::new("missing", "model"));
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains("unknown provider"), "{error}");
    }
}
