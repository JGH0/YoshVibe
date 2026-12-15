//! Manager model adapters.
//!
//! Phase 2 talks to a local Ollama instance. The Manager receives only the
//! curated `PlanRequest` context; it has no tools and no repository access.
//! Ollama is asked for schema-constrained JSON (the `PlanningResult` schema is
//! sent as `format`), and every response is validated locally. Invalid
//! responses are sent back for bounded repair attempts.

use std::fmt::Write as _;
use std::str::FromStr;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contract::Contract;
use crate::error::{Error, Result};
use crate::ids::TaskId;
use crate::model::{PlanRequest, PlanningResult};

pub const DEFAULT_OLLAMA_HOST: &str = "http://127.0.0.1:11434";
pub const DEFAULT_MANAGER_MODEL: &str = "flint-1.1:latest";

/// Adapter boundary between the Conductor and a planning model.
pub trait ManagerAdapter {
    fn propose(&self, request: &PlanRequest) -> Result<PlanningResult>;
}

#[derive(Clone, Debug)]
pub struct OllamaConfig {
    pub host: String,
    pub model: String,
    pub think: bool,
    pub timeout: Duration,
    pub max_repairs: usize,
    pub temperature: f32,
    pub num_predict: u32,
    pub num_ctx: u32,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_OLLAMA_HOST.to_owned(),
            model: DEFAULT_MANAGER_MODEL.to_owned(),
            think: false,
            timeout: Duration::from_secs(600),
            max_repairs: 2,
            temperature: 0.1,
            num_predict: 2048,
            num_ctx: 32768,
        }
    }
}

impl OllamaConfig {
    /// Read configuration overrides from the environment.
    ///
    /// - `YVIBE_OLLAMA_HOST` or `OLLAMA_HOST`
    /// - `YVIBE_MANAGER_MODEL` (default `flint-1.1:latest`)
    /// - `YVIBE_MANAGER_THINK` (`true`/`false`)
    /// - `YVIBE_MANAGER_TIMEOUT_SECS`
    /// - `YVIBE_MANAGER_MAX_REPAIRS`
    /// - `YVIBE_MANAGER_TEMPERATURE`
    /// - `YVIBE_MANAGER_NUM_PREDICT`
    /// - `YVIBE_MANAGER_NUM_CTX`
    pub fn from_env() -> Self {
        let mut config = Self::default();

        if let Some(host) =
            env_non_empty("YVIBE_OLLAMA_HOST").or_else(|| env_non_empty("OLLAMA_HOST"))
        {
            config.host = host;
        }
        if let Some(model) = env_non_empty("YVIBE_MANAGER_MODEL") {
            config.model = model;
        }
        if let Some(think) = env_parse::<bool>("YVIBE_MANAGER_THINK") {
            config.think = think;
        }
        if let Some(seconds) = env_parse::<u64>("YVIBE_MANAGER_TIMEOUT_SECS") {
            config.timeout = Duration::from_secs(seconds);
        }
        if let Some(repairs) = env_parse::<usize>("YVIBE_MANAGER_MAX_REPAIRS") {
            config.max_repairs = repairs;
        }
        if let Some(temperature) = env_parse::<f32>("YVIBE_MANAGER_TEMPERATURE") {
            config.temperature = temperature;
        }
        if let Some(predict) = env_parse::<u32>("YVIBE_MANAGER_NUM_PREDICT") {
            config.num_predict = predict;
        }
        if let Some(num_ctx) = env_parse::<u32>("YVIBE_MANAGER_NUM_CTX") {
            config.num_ctx = num_ctx;
        }

        config
    }
}

/// Ollama-backed Manager adapter using `/api/chat`.
#[derive(Clone)]
pub struct OllamaManager {
    client: reqwest::blocking::Client,
    host: String,
    model: String,
    think: bool,
    max_repairs: usize,
    temperature: f32,
    num_predict: u32,
    num_ctx: u32,
    schema: Value,
}

impl OllamaManager {
    pub fn new(config: OllamaConfig) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|error| Error::Manager(format!("could not build HTTP client: {error}")))?;

        let schema: Value = serde_json::from_str(PlanningResult::SCHEMA)
            .map_err(|error| Error::Manager(format!("invalid embedded schema: {error}")))?;

        let host = if config.host.trim().is_empty() {
            DEFAULT_OLLAMA_HOST.to_owned()
        } else {
            normalize_host(&config.host)
        };

        Ok(Self {
            client,
            host,
            model: config.model,
            think: config.think,
            max_repairs: config.max_repairs,
            temperature: config.temperature,
            num_predict: config.num_predict,
            num_ctx: config.num_ctx,
            schema,
        })
    }

    pub fn from_env() -> Result<Self> {
        Self::new(OllamaConfig::from_env())
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn think_enabled(&self) -> bool {
        self.think
    }

    fn chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let request = ChatRequest {
            model: &self.model,
            messages,
            stream: false,
            think: self.think,
            format: &self.schema,
            options: ChatOptions {
                temperature: self.temperature,
                num_predict: self.num_predict,
                num_ctx: self.num_ctx,
            },
        };

        let url = format!("{}/api/chat", self.host);
        let body = serde_json::to_vec(&request)?;
        let response = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .map_err(|error| {
                Error::Manager(format!(
                    "could not reach Ollama at {url}: {error}. Is `ollama serve` running?"
                ))
            })?;

        let status = response.status();
        let text = response
            .text()
            .map_err(|error| Error::Manager(format!("could not read Ollama response: {error}")))?;

        if !status.is_success() {
            return Err(Error::Manager(format!(
                "Ollama returned HTTP {status}: {}",
                truncate_for_error(&text, 800)
            )));
        }

        let parsed: ChatResponse = serde_json::from_str(&text)
            .map_err(|error| Error::Manager(format!("invalid Ollama response JSON: {error}")))?;

        Ok(parsed.message.content)
    }
}

impl ManagerAdapter for OllamaManager {
    fn propose(&self, request: &PlanRequest) -> Result<PlanningResult> {
        propose_with_repair(|messages| self.chat(messages), self.max_repairs, request)
    }
}

/// OpenAI-compatible Manager adapter.
///
/// Serves OpenRouter, DeepSeek, Google AI's OpenAI-compatible endpoint, and
/// any custom endpoint that speaks `/chat/completions`.
#[derive(Clone)]
pub struct OpenAiManager {
    client: reqwest::blocking::Client,
    base_url: String,
    label: String,
    model: String,
    api_key: Option<String>,
    max_repairs: usize,
    temperature: f32,
    num_predict: u32,
}

impl OpenAiManager {
    pub fn new(config: OpenAiConfig) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(config.timeout)
            .build()
            .map_err(|error| Error::Manager(format!("could not build HTTP client: {error}")))?;

        Ok(Self {
            client,
            base_url: normalize_host(&config.base_url),
            label: config.label,
            model: config.model,
            api_key: config.api_key,
            max_repairs: config.max_repairs,
            temperature: config.temperature,
            num_predict: config.num_predict,
        })
    }

    fn chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let Some(api_key) = &self.api_key else {
            return Err(Error::Manager(format!(
                "`{}` has no API key; connect it again with /connect",
                self.label
            )));
        };

        let mut messages = messages.to_vec();
        if let Some(system) = messages.first_mut() {
            system.content.push_str("\n\nJSON SCHEMA:\n");
            system.content.push_str(PlanningResult::SCHEMA);
        }

        let request = OpenAiRequest {
            model: &self.model,
            messages: &messages,
            stream: false,
            temperature: self.temperature,
            max_tokens: self.num_predict,
            response_format: ResponseFormat {
                kind: "json_object",
            },
        };

        let url = format!("{}/chat/completions", self.base_url);
        let body = serde_json::to_vec(&request)?;
        let response = self
            .client
            .post(&url)
            .header(CONTENT_TYPE, "application/json")
            .header(AUTHORIZATION, format!("Bearer {api_key}"))
            .body(body)
            .send()
            .map_err(|error| {
                Error::Manager(format!(
                    "could not reach `{}` at {url} for model `{}`: {error}",
                    self.label, self.model
                ))
            })?;

        let status = response.status();
        let text = response.text().map_err(|error| {
            Error::Manager(format!("could not read `{}` response: {error}", self.label))
        })?;

        if !status.is_success() {
            return Err(Error::Manager(format!(
                "`{}` returned HTTP {status} for model `{}`: {}",
                self.label,
                self.model,
                truncate_for_error(&text, 800)
            )));
        }

        let parsed: OpenAiResponse = serde_json::from_str(&text).map_err(|error| {
            Error::Manager(format!("invalid `{}` response JSON: {error}", self.label))
        })?;

        parsed
            .choices
            .into_iter()
            .next()
            .map(|choice| choice.message.content)
            .ok_or_else(|| {
                Error::Manager(format!("`{}` returned no completion choices", self.label))
            })
    }
}

impl ManagerAdapter for OpenAiManager {
    fn propose(&self, request: &PlanRequest) -> Result<PlanningResult> {
        propose_with_repair(|messages| self.chat(messages), self.max_repairs, request)
    }
}

/// Configuration for an OpenAI-compatible endpoint.
#[derive(Clone, Debug)]
pub struct OpenAiConfig {
    pub base_url: String,
    pub label: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub max_repairs: usize,
    pub temperature: f32,
    pub num_predict: u32,
}

/// Tries an ordered list of models, falling back when one fails to respond or
/// returns an unusable result.
pub struct ModelRouter {
    routes: Vec<Route>,
}

struct Route {
    label: String,
    manager: Box<dyn ManagerAdapter>,
}

struct MissingKeyManager {
    label: String,
}

impl ManagerAdapter for MissingKeyManager {
    fn propose(&self, _request: &PlanRequest) -> Result<PlanningResult> {
        Err(Error::Manager(format!(
            "`{}` has no API key; connect it with /connect",
            self.label
        )))
    }
}

impl ModelRouter {
    /// Build a router for one role from project configuration.
    pub fn from_config(
        config: &crate::provider::ProjectConfig,
        role: crate::provider::ModelRole,
        options: &OllamaConfig,
        credentials: &crate::provider::Credentials,
    ) -> Result<Self> {
        let mut routes = Vec::new();

        for model in config.models(role) {
            let provider = config.provider(&model.provider).ok_or_else(|| {
                Error::Invalid(format!(
                    "model `{}` references unknown provider `{}`",
                    model.label(),
                    model.provider
                ))
            })?;

            let label = format!("{}/{}", provider.label, model.model);
            let manager: Box<dyn ManagerAdapter> = match provider.kind {
                crate::provider::ProviderKind::Ollama => {
                    Box::new(OllamaManager::new(OllamaConfig {
                        host: provider.base_url.clone(),
                        model: model.model.clone(),
                        think: options.think,
                        timeout: options.timeout,
                        max_repairs: options.max_repairs,
                        temperature: options.temperature,
                        num_predict: options.num_predict,
                        num_ctx: options.num_ctx,
                    })?)
                }
                crate::provider::ProviderKind::OpenAiCompatible => {
                    match crate::provider::resolve_api_key(provider, credentials) {
                        Some(api_key) => Box::new(OpenAiManager::new(OpenAiConfig {
                            base_url: provider.base_url.clone(),
                            label: provider.label.clone(),
                            model: model.model.clone(),
                            api_key: Some(api_key),
                            timeout: options.timeout,
                            max_repairs: options.max_repairs,
                            temperature: options.temperature,
                            num_predict: options.num_predict,
                        })?),
                        None => Box::new(MissingKeyManager {
                            label: label.clone(),
                        }),
                    }
                }
            };

            routes.push(Route { label, manager });
        }

        if routes.is_empty() {
            return Err(Error::Invalid(format!(
                "no {} model is configured; use /models to choose one",
                role.label()
            )));
        }

        Ok(Self { routes })
    }

    pub fn labels(&self) -> impl Iterator<Item = &str> {
        self.routes.iter().map(|route| route.label.as_str())
    }
}

impl ManagerAdapter for ModelRouter {
    fn propose(&self, request: &PlanRequest) -> Result<PlanningResult> {
        let mut failures = Vec::new();

        for route in &self.routes {
            match route.manager.propose(request) {
                Ok(result) => return Ok(result),
                Err(error) => failures.push(format!("{}: {error}", route.label)),
            }
        }

        Err(Error::Manager(format!(
            "every configured model failed:\n- {}",
            failures.join("\n- ")
        )))
    }
}

fn propose_with_repair(
    chat: impl Fn(&[ChatMessage]) -> Result<String>,
    max_repairs: usize,
    request: &PlanRequest,
) -> Result<PlanningResult> {
    let mut messages = vec![
        ChatMessage {
            role: "system",
            content: SYSTEM_PROMPT.to_owned(),
        },
        ChatMessage {
            role: "user",
            content: render_user_prompt(request),
        },
    ];

    let mut last_error: Option<Error> = None;

    for attempt in 0..=max_repairs {
        let content = chat(&messages)?;
        match decode_planning_result(&content, &request.task_id) {
            Ok(result) => return Ok(result),
            Err(error) => {
                let message = error.to_string();
                last_error = Some(error);
                if attempt < max_repairs {
                    messages.push(ChatMessage {
                        role: "assistant",
                        content,
                    });
                    messages.push(ChatMessage {
                        role: "user",
                        content: repair_prompt(&message, &request.task_id),
                    });
                }
            }
        }
    }

    Err(last_error
        .unwrap_or_else(|| Error::Manager("Manager returned no usable planning result".to_owned())))
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    think: bool,
    format: &'a Value,
    options: ChatOptions,
}

#[derive(Clone, Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct ChatOptions {
    temperature: f32,
    num_predict: u32,
    num_ctx: u32,
}

#[derive(Serialize)]
struct OpenAiRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    temperature: f32,
    max_tokens: u32,
    response_format: ResponseFormat,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct OpenAiResponse {
    #[serde(default)]
    choices: Vec<OpenAiChoice>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessage,
}

#[derive(Deserialize)]
struct OpenAiMessage {
    #[serde(default)]
    content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    message: ChatResponseMessage,
}

#[derive(Deserialize)]
struct ChatResponseMessage {
    #[serde(default)]
    content: String,
}

const SYSTEM_PROMPT: &str = r#"You are the Manager in YoshVibe, a hierarchical multi-agent development framework.
You plan; you do not implement. You have no tools, no shell, no filesystem, and no repository access. Use only the context supplied by the Conductor. Never invent files, symbols, or facts that are not supported by the supplied context.

Respond with exactly one JSON object that conforms to the PlanningResult schema. Do not output prose, markdown, or code fences. The response is parsed mechanically.

Rules:
1. If you can produce one or more reliable executable plans from the supplied context, set status to "plans_proposed", include at least one plan, and set blocker to null.
2. If you cannot, set status to "insufficient_information", set plans to [], set recommendation to null, and provide a non-empty blocker plus missing_information.
3. Never combine status "insufficient_information" with a non-empty plans array.
4. Prefer one plan. Return multiple plans only when there are genuinely different viable approaches. Do not manufacture alternatives.
5. Each plan needs plan_id, version >= 1, title, summary, goal, approach, at least one step, assumptions, risks, advantages, disadvantages, and open_questions.
6. Each step needs a unique id matching [A-Za-z0-9_-]+, a concrete worker_task, context_refs drawn from the supplied context, a checkable done_when, verify in {mechanical, manager, both}, a verification_criterion, depends_on referencing existing step IDs without cycles, max_retries in 0..=5, and scope with allow_edit and deny_edit.
7. Keep each step small enough for one Worker. Do not plan changes outside the declared edit scope.
8. The result task_id must equal the supplied TASK ID.
9. Do not add fields that are not in the schema. Every string must be non-blank.
10. If a blocking open question exists, make it explicit; do not hide uncertainty.
"#;

fn render_user_prompt(request: &PlanRequest) -> String {
    let mut prompt = String::new();

    let _ = writeln!(prompt, "TASK ID: {}", request.task_id);
    let _ = writeln!(prompt, "SESSION ID: {}", request.session_id);
    let _ = writeln!(prompt, "GOAL:\n{}\n", request.goal);

    prompt.push_str("CONSTRAINTS:\n");
    if request.constraints.is_empty() {
        prompt.push_str("- (none)\n");
    } else {
        for constraint in &request.constraints {
            let _ = writeln!(prompt, "- {constraint}");
        }
    }
    prompt.push('\n');

    prompt.push_str("PRIOR ATTEMPTS:\n");
    if request.prior_attempts.is_empty() {
        prompt.push_str("- (none)\n");
    } else {
        for attempt in &request.prior_attempts {
            let step = attempt
                .step_id
                .as_ref()
                .map(|step| format!(" step {step}"))
                .unwrap_or_default();
            let _ = writeln!(prompt, "- {:?}{step}: {}", attempt.outcome, attempt.summary);
        }
    }
    prompt.push('\n');

    prompt.push_str("SUPPLIED CONTEXT:\n");
    for item in &request.context_package {
        let reference = item.reference.as_deref().unwrap_or("-");
        let _ = writeln!(
            prompt,
            "\n--- [{}] {} (ref: {}) ---",
            item.kind.as_str(),
            item.label,
            reference
        );
        prompt.push_str(&item.content);
        if !prompt.ends_with('\n') {
            prompt.push('\n');
        }
    }

    let _ = write!(
        prompt,
        "\nReturn the PlanningResult JSON now. The task_id must be {}.\n",
        request.task_id
    );

    prompt
}

fn repair_prompt(error: &str, task_id: &TaskId) -> String {
    format!(
        "That response was rejected: {error}\n\n\
         Return a corrected PlanningResult JSON object only, with task_id \"{task_id}\".\n\
         Remember: status \"plans_proposed\" requires at least one plan and blocker null; \
         status \"insufficient_information\" requires plans [] and recommendation null; \
         every plan needs at least one step; depends_on must only reference existing step IDs \
         and must not contain cycles. Do not output prose or markdown."
    )
}

fn decode_planning_result(content: &str, expected_task: &TaskId) -> Result<PlanningResult> {
    let json = extract_json(content);
    let result = PlanningResult::from_json_str(&json)?;
    if result.task_id != *expected_task {
        return Err(Error::Invalid(format!(
            "Manager returned task_id `{}`, expected `{expected_task}`",
            result.task_id
        )));
    }
    Ok(result)
}

fn extract_json(content: &str) -> String {
    let mut trimmed = content.trim();

    if let Some(rest) = trimmed.strip_prefix("```json") {
        trimmed = rest;
    } else if let Some(rest) = trimmed.strip_prefix("```") {
        trimmed = rest;
    }
    if let Some(rest) = trimmed.strip_suffix("```") {
        trimmed = rest;
    }

    let trimmed = trimmed.trim();
    match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end >= start => trimmed[start..=end].to_owned(),
        _ => trimmed.to_owned(),
    }
}

fn normalize_host(host: &str) -> String {
    let host = host.trim().trim_end_matches('/');
    if host.contains("://") {
        host.to_owned()
    } else {
        format!("http://{host}")
    }
}

fn truncate_for_error(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn env_parse<T: FromStr>(name: &str) -> Option<T> {
    env_non_empty(name).and_then(|value| value.parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{SessionId, TaskId};
    use crate::provider::{
        Credentials, ModelRef, ModelRole, ProjectConfig, ProviderConfig, ProviderKind,
    };

    #[test]
    fn extract_json_strips_fences_and_prose() {
        assert_eq!(extract_json("```json\n{\"a\": 1}\n```"), "{\"a\": 1}");
        assert_eq!(extract_json("Here: {\"a\": 1} done"), "{\"a\": 1}");
    }

    #[test]
    fn host_is_normalised() {
        assert_eq!(normalize_host("127.0.0.1:11434"), "http://127.0.0.1:11434");
        assert_eq!(
            normalize_host("http://localhost:11434/"),
            "http://localhost:11434"
        );
    }

    struct Failing(&'static str);

    impl ManagerAdapter for Failing {
        fn propose(&self, _request: &PlanRequest) -> Result<PlanningResult> {
            Err(Error::Manager(self.0.to_owned()))
        }
    }

    fn request() -> PlanRequest {
        PlanRequest {
            task_id: TaskId::from_string("task-test"),
            session_id: SessionId::from_string("sess-test"),
            goal: "Test the router".to_owned(),
            context_package: Vec::new(),
            constraints: Vec::new(),
            prior_attempts: Vec::new(),
        }
    }

    #[test]
    fn router_tries_every_model_in_order_before_failing() {
        let router = ModelRouter {
            routes: vec![
                Route {
                    label: "first".to_owned(),
                    manager: Box::new(Failing("offline")),
                },
                Route {
                    label: "second".to_owned(),
                    manager: Box::new(Failing("bad json")),
                },
            ],
        };

        let error = router.propose(&request()).unwrap_err().to_string();
        let first = error.find("first").expect("first failure");
        let second = error.find("second").expect("second failure");
        assert!(
            first < second,
            "failures should be reported in order: {error}"
        );
        assert!(error.contains("offline"), "{error}");
        assert!(error.contains("bad json"), "{error}");
    }

    #[test]
    fn missing_api_key_is_reported_without_preventing_construction() {
        let mut config = ProjectConfig::default_for("flint-1.1:latest", "127.0.0.1:11434");
        config.roles.manager = vec![ModelRef::new("remote", "some-model")];
        config.upsert_provider(ProviderConfig::new(
            "remote",
            "Remote",
            ProviderKind::OpenAiCompatible,
            "https://example.invalid/v1",
            Some("YVIBE_TEST_KEY_THAT_IS_NOT_SET".to_owned()),
        ));

        let router = ModelRouter::from_config(
            &config,
            ModelRole::Manager,
            &OllamaConfig::default(),
            &Credentials::default(),
        )
        .expect("router construction should succeed");

        let error = router.propose(&request()).unwrap_err().to_string();
        assert!(error.contains("no API key"), "{error}");
    }
}
