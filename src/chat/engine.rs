//! Background planning engine for the chat interface.
//!
//! The UI never blocks on a model call. It sends [`ChatCommand`] values to this
//! engine thread and receives [`ChatEvent`] values back. The engine owns the
//! `Conductor`, which in turn owns the session and a `ModelRouter` built from
//! the project's role-based model chains.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use crate::conductor::{Conductor, ExecutionMode};
use crate::config::{ContextOptions, ContextPackage, build_context};
use crate::error::{Error, Result};
use crate::ids::SessionId;
use crate::manager::{ModelRouter, OllamaConfig, generate_chat_title};
use crate::model::PlanningResult;
use crate::project::ProjectPaths;
use crate::provider::{
    Credentials, ModelCaps, ModelRef, ModelRole, ProjectConfig, ProviderConfig, list_models,
    resolve_api_key,
};
use crate::render::{format_planning_result, format_step_execution};
use crate::state::SessionState;
use crate::worker::WorkerRouter;

/// A user action from the chat UI.
#[derive(Debug)]
pub enum ChatCommand {
    Submit(String),
    Quit,
    /// Fetch the models a provider exposes.
    ListModels {
        provider: String,
    },
    /// Persist a provider (and optionally its API key) and reload the router.
    SaveProvider {
        provider: ProviderConfig,
        api_key: Option<String>,
    },
    /// Persist the model chain for one role and reload the router.
    SetRoleModels {
        role: ModelRole,
        models: Vec<ModelRef>,
    },
    /// Persist token caps and rebuild the router with them.
    SetCaps {
        max_output_tokens: u32,
        context_window: u32,
    },
    /// Compact the chat session history.
    Compact {
        keep_first: usize,
        keep_last: usize,
    },
}

/// An update from the engine to the chat UI.
#[derive(Debug)]
pub enum ChatEvent {
    /// Session identity, sent when a session is created or resumed.
    Session {
        id: String,
        dir: String,
        resumed: bool,
    },
    /// A message to append to the conversation.
    Assistant(String),
    /// A transient activity message describing what the Conductor is doing.
    Status(String),
    /// Updated chat title, generated independently by the Conductor role.
    Title(String),
    /// Whether a Manager call is currently in flight.
    Busy(bool),
    /// Current session state and active plan, if any.
    Meta {
        state: String,
        active_plan: Option<String>,
    },
    /// The effective model configuration after startup or a change.
    Config(ProjectConfig),
    /// A provider's model list, for the `/models` picker.
    Models {
        provider: String,
        models: Vec<String>,
    },
    /// A provider model list could not be loaded.
    ModelsFailed { provider: String, error: String },
    /// Token usage update from a model call.
    TokenUsage {
        role: ModelRole,
        input_tokens: u32,
        output_tokens: u32,
    },
    /// Request to compact the chat session.
    Compact { keep_first: usize, keep_last: usize },
    /// A recoverable error to display in the conversation.
    Error(String),
    /// The engine has stopped.
    Exiting,
}

/// Everything the engine needs to start.
pub struct EngineConfig {
    pub project: PathBuf,
    pub config: ProjectConfig,
    pub credentials: Credentials,
    pub options: OllamaConfig,
    pub session: Option<SessionId>,
    pub context_paths: Vec<PathBuf>,
    pub constraints: Vec<String>,
}

/// Spawn the engine thread and return the UI-side channel ends.
pub fn spawn_engine(config: EngineConfig) -> Result<(Sender<ChatCommand>, Receiver<ChatEvent>)> {
    let (command_tx, command_rx) = channel();
    let (event_tx, event_rx) = channel();

    thread::Builder::new()
        .name("yvibe-engine".to_owned())
        .spawn(move || {
            let mut engine = Engine::new(config, event_tx);
            engine.run(command_rx);
        })?;

    Ok((command_tx, event_rx))
}

struct Engine {
    project: PathBuf,
    config: ProjectConfig,
    credentials: Credentials,
    options: OllamaConfig,
    context_paths: Vec<PathBuf>,
    extra_constraints: Vec<String>,
    conductor: Option<Conductor<ModelRouter>>,
    goal: Option<String>,
    notes: Vec<String>,
    latest: Option<PlanningResult>,
    events: Sender<ChatEvent>,
    startup_session: Option<SessionId>,
    title_started: bool,
    title_generation: Arc<AtomicU64>,
}

impl Engine {
    fn new(config: EngineConfig, events: Sender<ChatEvent>) -> Self {
        Self {
            project: config.project,
            config: config.config,
            credentials: config.credentials,
            options: config.options,
            context_paths: config.context_paths,
            extra_constraints: config.constraints,
            conductor: None,
            goal: None,
            notes: Vec::new(),
            latest: None,
            events,
            startup_session: config.session,
            title_started: false,
            title_generation: Arc::new(AtomicU64::new(0)),
        }
    }

    fn run(&mut self, commands: Receiver<ChatCommand>) {
        if let Err(error) = self.startup() {
            self.report_error(error);
        }

        for command in commands {
            match command {
                ChatCommand::Submit(text) => {
                    if matches!(text.trim(), "/quit" | "/exit") {
                        break;
                    }
                    if let Err(error) = self.handle_text(&text) {
                        self.report_error(error);
                    }
                }
                ChatCommand::ListModels { provider } => {
                    if let Err(error) = self.list_provider_models(&provider) {
                        self.report_error(error);
                    }
                }
                ChatCommand::SaveProvider { provider, api_key } => {
                    if let Err(error) = self.save_provider(provider, api_key) {
                        self.report_error(error);
                    }
                }
                ChatCommand::SetRoleModels { role, models } => {
                    if let Err(error) = self.set_role_models(role, models) {
                        self.report_error(error);
                    }
                }
                ChatCommand::SetCaps {
                    max_output_tokens,
                    context_window,
                } => {
                    if let Err(error) = self.set_caps(ModelCaps {
                        max_output_tokens,
                        context_window,
                    }) {
                        self.report_error(error);
                    }
                }
                ChatCommand::Compact {
                    keep_first,
                    keep_last,
                } => {
                    self.emit(ChatEvent::Compact {
                        keep_first,
                        keep_last,
                    });
                }
                ChatCommand::Quit => break,
            }
        }

        let _ = self.events.send(ChatEvent::Exiting);
    }

    fn startup(&mut self) -> Result<()> {
        self.emit(ChatEvent::Config(self.config.clone()));

        // Fail early with a clear message if no usable chain exists.
        self.router()?;

        if let Some(session_id) = self.startup_session.take() {
            match self.resume(&session_id) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    self.emit(ChatEvent::Assistant(format!(
                        "Could not resume session `{session_id}`: {error}\n\
                         You can still describe a new task to start a fresh session."
                    )));
                }
            }
        }

        self.send_meta();
        Ok(())
    }

    fn router(&self) -> Result<ModelRouter> {
        ModelRouter::from_config(
            &self.config,
            ModelRole::Manager,
            &self.options,
            &self.credentials,
        )
    }

    fn attach_worker(&self, conductor: Conductor<ModelRouter>) -> Result<Conductor<ModelRouter>> {
        if self.config.models(ModelRole::Worker).is_empty() {
            return Ok(conductor);
        }
        let worker = WorkerRouter::from_config(&self.config, &self.options, &self.credentials)?;
        Ok(conductor.with_worker(worker))
    }

    fn resume(&mut self, session_id: &SessionId) -> Result<()> {
        let conductor = self.attach_worker(Conductor::open(
            ProjectPaths::new(&self.project),
            session_id.clone(),
            self.router()?,
            ExecutionMode::Execute,
        )?)?;

        if let Some(task) = conductor.session().task()? {
            self.goal = Some(task.text);
        }
        self.latest = conductor.session().latest_planning_result()?;

        self.emit(ChatEvent::Session {
            id: conductor.session().id().to_string(),
            dir: conductor.session().session_dir().display().to_string(),
            resumed: true,
        });

        let state = conductor.session().state();
        let summary = conductor.session().summary().unwrap_or_default();
        self.emit(ChatEvent::Assistant(format!(
            "Resumed session `{}` in state {state}.\n\n{summary}",
            conductor.session().id()
        )));
        if let Ok(Some(question)) = conductor.session().pending_human_question() {
            self.emit(ChatEvent::Assistant(format!(
                "Pending human question `{}`: {}",
                question.question_id, question.text
            )));
        } else if state == SessionState::Paused {
            self.emit(ChatEvent::Assistant(
                "This session is paused. Type /resume to continue executing the approved plan."
                    .to_owned(),
            ));
        }

        if let Some(result) = &self.latest {
            self.emit(ChatEvent::Assistant(format_planning_result(result)));
            if state == SessionState::AwaitingPlanApproval {
                self.emit(ChatEvent::Assistant(review_hint(result)));
            }
        } else {
            self.emit(ChatEvent::Assistant(
                "No completed plan is recorded yet. Send a correction or /retry to ask the \
                 Manager again."
                    .to_owned(),
            ));
        }

        self.conductor = Some(conductor);
        self.title_started = true;
        self.send_meta();
        Ok(())
    }

    fn maybe_generate_title(&mut self, text: &str) {
        if self.title_started || text.trim().is_empty() {
            return;
        }
        self.title_started = true;
        let generation = self.title_generation.fetch_add(1, Ordering::SeqCst) + 1;
        let config = self.config.clone();
        let options = self.options.clone();
        let credentials = self.credentials.clone();
        let events = self.events.clone();
        let message = text.trim().to_owned();
        let fallback = fallback_title(&message);
        let generation_counter = Arc::clone(&self.title_generation);
        let _ = thread::Builder::new()
            .name("yvibe-title".to_owned())
            .spawn(move || {
                let title = generate_chat_title(&config, &options, &credentials, &message)
                    .unwrap_or(fallback);
                if generation_counter.load(Ordering::SeqCst) == generation {
                    let _ = events.send(ChatEvent::Title(title));
                }
            });
    }

    fn handle_text(&mut self, raw: &str) -> Result<()> {
        let text = raw.trim();
        if text.is_empty() {
            return Ok(());
        }

        // Debug: echo received command
        // self.emit(ChatEvent::Assistant(format!("[debug] Received: '{}'", text)));

        if text == "/help" {
            self.emit(ChatEvent::Assistant(help_text()));
            return Ok(());
        }
        if text == "/new" {
            self.new_session();
            return Ok(());
        }
        if text == "/models" || text == "/connect" || text == "/cap" {
            // The UI opens a modal for these; refresh its snapshot in case the
            // command was typed directly.
            self.emit(ChatEvent::Config(self.config.clone()));
            return Ok(());
        }
        if let Some(rest) = text.strip_prefix("/cap ") {
            return self.set_caps_command(rest);
        }

        if self.conductor.is_none() {
            if text.starts_with('/') {
                self.emit(ChatEvent::Assistant(
                    "There is no active session yet. Describe the task you want planned."
                        .to_owned(),
                ));
                return Ok(());
            }
            self.maybe_generate_title(text);
            if let Some(reply) = direct_reply(text) {
                self.emit(ChatEvent::Assistant(reply));
                return Ok(());
            }
            return self.start(text);
        }

        if text == "/status" {
            return self.status();
        }
        if text == "/plan" {
            return self.show_plan();
        }
        if text == "/retry" {
            return self.retry();
        }
        if text == "/resume" {
            return self.resume_execution();
        }
        if text == "/compaction" || text == "/compact" {
            // self.emit(ChatEvent::Assistant("[debug] Matched /compaction, calling compact_session".to_owned()));
            return self.compact_session();
        }

        if text.starts_with('/') {
            self.emit(ChatEvent::Assistant(format!(
                "Unknown command `{text}`.\n\n{}",
                help_text()
            )));
            return Ok(());
        }

        self.maybe_generate_title(text);
        if let Some(reply) = direct_reply(text) {
            self.emit(ChatEvent::Assistant(reply));
            return Ok(());
        }

        let state = self
            .conductor
            .as_ref()
            .expect("conductor checked above")
            .session()
            .state();

        match state {
            SessionState::AwaitingPlanApproval => self.handle_review(text),
            SessionState::AwaitingHuman => {
                let paused_execution = self
                    .conductor
                    .as_ref()
                    .is_some_and(|conductor| conductor.has_paused_execution());
                if paused_execution {
                    self.answer_and_resume(text)
                } else {
                    let has_question = self
                        .conductor
                        .as_ref()
                        .is_some_and(|conductor| conductor.session().pending_question().is_some());
                    if has_question {
                        let conductor = self.conductor.as_mut().ok_or_else(|| {
                            Error::Invalid("session is not initialised".to_owned())
                        })?;
                        conductor.answer_human(text)?;
                    }
                    self.notes.push(text.to_owned());
                    self.replan()
                }
            }
            SessionState::Rejected | SessionState::Planning | SessionState::Replanning => {
                self.notes.push(text.to_owned());
                self.replan()
            }
            SessionState::GatheringContext => self.replan(),
            SessionState::Paused => {
                self.emit(ChatEvent::Assistant(
                    "This session is paused. Type /resume to continue executing the approved plan, \
                     or /status for details."
                        .to_owned(),
                ));
                Ok(())
            }
            SessionState::Completed => {
                self.emit(ChatEvent::Assistant(
                    "This session has no further automatic step. Type /status for details or /new \
                     to plan another task."
                        .to_owned(),
                ));
                Ok(())
            }
            SessionState::Executing | SessionState::Verifying => {
                self.emit(ChatEvent::Assistant(
                    "The session is in an execution phase. Type /status for details.".to_owned(),
                ));
                Ok(())
            }
            SessionState::New => {
                self.emit(ChatEvent::Assistant(
                    "This session has no task yet. Describe the task you want planned.".to_owned(),
                ));
                Ok(())
            }
        }
    }

    fn start(&mut self, task: &str) -> Result<()> {
        let paths = ProjectPaths::new(&self.project);
        let (conductor, task_record) = Conductor::start(
            paths,
            self.router()?,
            task,
            &self.project,
            ExecutionMode::Execute,
        )?;
        let conductor = self.attach_worker(conductor)?;

        self.emit(ChatEvent::Session {
            id: conductor.session().id().to_string(),
            dir: conductor.session().session_dir().display().to_string(),
            resumed: false,
        });
        self.emit(ChatEvent::Assistant(format!(
            "Session `{}` created. Planning now; the Manager only sees the context I supply.",
            conductor.session().id()
        )));

        self.goal = Some(task_record.text);
        self.notes.clear();
        self.latest = None;
        self.conductor = Some(conductor);
        self.send_meta();
        self.replan()
    }

    fn replan(&mut self) -> Result<()> {
        let Some(goal) = self.goal.clone() else {
            self.emit(ChatEvent::Assistant(
                "There is no task to plan. Describe the task first.".to_owned(),
            ));
            return Ok(());
        };

        self.emit(ChatEvent::Status("collecting project context…".to_owned()));
        let context = self.build_context(&goal)?;
        let revised = self.latest.is_some() || !self.notes.is_empty();
        self.emit(ChatEvent::Status(if revised {
            "asking manager for a revised plan…".to_owned()
        } else {
            "asking manager for a concrete plan…".to_owned()
        }));
        self.emit(ChatEvent::Busy(true));
        self.emit(ChatEvent::Meta {
            state: "PLANNING".to_owned(),
            active_plan: None,
        });

        let conductor = self
            .conductor
            .as_mut()
            .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;

        let result = match conductor.plan(&goal, &context) {
            Ok(result) => result,
            Err(error) => {
                self.emit(ChatEvent::Busy(false));
                return Err(error);
            }
        };

        self.emit(ChatEvent::Busy(false));
        self.latest = Some(result.clone());
        self.emit(ChatEvent::Assistant(format_planning_result(&result)));
        self.emit(ChatEvent::Assistant(review_hint(&result)));
        // Emit estimated token usage for the Manager
        let prompt_tokens = estimate_prompt_tokens(&goal, &context);
        let response_tokens = estimate_response_tokens(&result);
        self.emit(ChatEvent::TokenUsage {
            role: ModelRole::Manager,
            input_tokens: prompt_tokens,
            output_tokens: response_tokens,
        });
        self.send_meta();
        Ok(())
    }

    fn build_context(&self, goal: &str) -> Result<ContextPackage> {
        let mut combined = goal.to_owned();
        for note in &self.notes {
            combined.push('\n');
            combined.push_str(note);
        }

        let mut context = build_context(
            &self.project,
            &combined,
            &self.context_paths,
            &ContextOptions::default(),
        )?;
        context.constraints.extend(self.extra_constraints.clone());
        for note in &self.notes {
            context.constraints.push(format!("Human note: {note}"));
        }
        Ok(context)
    }

    fn compact_session(&mut self) -> Result<()> {
        if self.conductor.is_none() {
            self.emit(ChatEvent::Assistant(
                "No active session to compact. Start a session first.".to_owned(),
            ));
            return Ok(());
        }
        // Default: keep first 2 and last 3 messages
        self.emit(ChatEvent::Compact {
            keep_first: 2,
            keep_last: 3,
        });
        Ok(())
    }

    fn handle_review(&mut self, text: &str) -> Result<()> {
        let Some(result) = self.latest.clone() else {
            self.emit(ChatEvent::Assistant(
                "No proposal is available to review. Type /retry to ask the Manager again."
                    .to_owned(),
            ));
            return Ok(());
        };

        match parse_review_action(text, result.plans.len()) {
            ReviewAction::Approve(index) => self.approve(index),
            ReviewAction::Changes(index, feedback) => self.request_changes(index, &feedback),
            ReviewAction::Reject(index, reason) => self.reject(index, &reason),
            ReviewAction::Unclear(message) => {
                self.emit(ChatEvent::Assistant(message));
                Ok(())
            }
        }
    }

    fn approve(&mut self, index: usize) -> Result<()> {
        let Some(plan) = self.plan_at(index) else {
            self.emit(ChatEvent::Assistant(format!(
                "Plan {index} does not exist. There are {} plan(s).",
                self.latest.as_ref().map_or(0, |result| result.plans.len())
            )));
            return Ok(());
        };
        let plan_id = plan.plan_id.clone();
        let version = plan.version;
        let next_worker_task = plan.steps.first().map(|step| step.worker_task.clone());

        self.emit(ChatEvent::Status(format!(
            "recording approval for plan `{plan_id}` v{version}…"
        )));
        {
            let conductor = self
                .conductor
                .as_mut()
                .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
            conductor.approve(&plan_id, version)?;
        }

        if let Some(task) = next_worker_task {
            let summary = task.lines().next().unwrap_or(&task).trim();
            self.emit(ChatEvent::Status(format!(
                "executing approved plan, starting with: {summary}"
            )));
        }
        self.emit(ChatEvent::Busy(true));
        let executions = {
            let conductor = self
                .conductor
                .as_mut()
                .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
            match conductor.execute_ready_steps() {
                Ok(executions) => executions,
                Err(error) => {
                    self.emit(ChatEvent::Busy(false));
                    return Err(error);
                }
            }
        };
        self.emit(ChatEvent::Busy(false));
        let passed = executions.iter().all(|execution| execution.passed);
        let state = self
            .conductor
            .as_ref()
            .expect("conductor initialised above")
            .session()
            .state();
        let rendered = executions
            .iter()
            .map(format_step_execution)
            .collect::<Vec<_>>()
            .join("\n");
        let detail = if rendered.is_empty() {
            "No pending steps needed; completed work was preserved.".to_owned()
        } else {
            rendered
        };
        self.emit(ChatEvent::Assistant(format!(
            "Approved plan `{plan_id}` v{version}.\n\n{detail}"
        )));
        if passed && state == SessionState::Completed {
            self.emit(ChatEvent::Assistant(
                "Plan completed and verified. Type /new to plan another task, or /quit to exit."
                    .to_owned(),
            ));
        } else if !passed {
            self.emit(ChatEvent::Assistant(format!(
                "Session state: {state}. Type /status for details."
            )));
        }
        self.send_meta();
        Ok(())
    }

    fn request_changes(&mut self, index: usize, feedback: &str) -> Result<()> {
        let feedback = feedback.trim();
        if feedback.is_empty() {
            self.emit(ChatEvent::Assistant(
                "Tell me what should change, for example: /changes 1 keep it to one step."
                    .to_owned(),
            ));
            return Ok(());
        }

        let Some(plan) = self.plan_at(index) else {
            self.emit(ChatEvent::Assistant(format!(
                "Plan {index} does not exist. There are {} plan(s).",
                self.latest.as_ref().map_or(0, |result| result.plans.len())
            )));
            return Ok(());
        };
        let plan_id = plan.plan_id.clone();
        let version = plan.version;

        let conductor = self
            .conductor
            .as_mut()
            .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
        conductor.request_changes(&plan_id, version, feedback)?;

        self.emit(ChatEvent::Assistant(format!(
            "Change requested on plan `{plan_id}` v{version}. Asking the Manager for a revision."
        )));
        self.send_meta();
        self.replan()
    }

    fn reject(&mut self, index: usize, reason: &str) -> Result<()> {
        let reason = reason.trim();
        if reason.is_empty() {
            self.emit(ChatEvent::Assistant(
                "A rejection needs a reason, for example: /reject 1 this approach is too broad."
                    .to_owned(),
            ));
            return Ok(());
        }

        let Some(plan) = self.plan_at(index) else {
            self.emit(ChatEvent::Assistant(format!(
                "Plan {index} does not exist. There are {} plan(s).",
                self.latest.as_ref().map_or(0, |result| result.plans.len())
            )));
            return Ok(());
        };
        let plan_id = plan.plan_id.clone();
        let version = plan.version;

        let conductor = self
            .conductor
            .as_mut()
            .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
        conductor.reject(&plan_id, version, reason)?;

        self.emit(ChatEvent::Assistant(format!(
            "Rejected plan `{plan_id}` v{version}.\n\n\
             Send new direction to replan, or /new to start a different task."
        )));
        self.send_meta();
        Ok(())
    }

    fn retry(&mut self) -> Result<()> {
        let Some(conductor) = &self.conductor else {
            self.emit(ChatEvent::Assistant(
                "There is no active session. Describe a task first.".to_owned(),
            ));
            return Ok(());
        };

        let state = conductor.session().state();
        let paused_execution = conductor.has_paused_execution();
        match state {
            SessionState::AwaitingPlanApproval => {
                self.emit(ChatEvent::Assistant(
                    "A plan is already awaiting your review. Approve it or send feedback."
                        .to_owned(),
                ));
                Ok(())
            }
            SessionState::Paused => {
                if paused_execution {
                    self.resume_execution()
                } else {
                    self.emit(ChatEvent::Assistant(
                        "This session has no further automatic step. Type /resume if the plan was \
                         paused, /status for details, or /new to plan another task."
                            .to_owned(),
                    ));
                    Ok(())
                }
            }
            SessionState::AwaitingHuman if paused_execution => {
                self.emit(ChatEvent::Assistant(
                    "Answer the pending human question first; the plan resumes after that."
                        .to_owned(),
                ));
                Ok(())
            }
            SessionState::Completed => {
                self.emit(ChatEvent::Assistant(
                    "This session has no further automatic step. Type /status for details or /new \
                     to plan another task."
                        .to_owned(),
                ));
                Ok(())
            }
            _ => self.replan(),
        }
    }

    fn resume_execution(&mut self) -> Result<()> {
        {
            let conductor = self
                .conductor
                .as_mut()
                .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
            conductor.resume()?;
        }
        self.execute_after_resume()
    }

    fn answer_and_resume(&mut self, answer: &str) -> Result<()> {
        {
            let conductor = self
                .conductor
                .as_mut()
                .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
            conductor.answer_human(answer)?;
            conductor.resume()?;
        }
        self.execute_after_resume()
    }

    fn execute_after_resume(&mut self) -> Result<()> {
        self.emit(ChatEvent::Status(
            "resuming approved plan from persisted state…".to_owned(),
        ));
        self.emit(ChatEvent::Busy(true));
        let executions = {
            let conductor = self
                .conductor
                .as_mut()
                .ok_or_else(|| Error::Invalid("session is not initialised".to_owned()))?;
            match conductor.execute_ready_steps() {
                Ok(executions) => executions,
                Err(error) => {
                    self.emit(ChatEvent::Busy(false));
                    return Err(error);
                }
            }
        };
        self.emit(ChatEvent::Busy(false));
        let state = self
            .conductor
            .as_ref()
            .expect("conductor initialised above")
            .session()
            .state();
        let rendered = executions
            .iter()
            .map(format_step_execution)
            .collect::<Vec<_>>()
            .join("\n");
        if rendered.is_empty() {
            self.emit(ChatEvent::Assistant(format!(
                "Resumed plan execution. Session state: {state}."
            )));
        } else {
            self.emit(ChatEvent::Assistant(rendered));
        }
        if state == SessionState::Completed {
            self.emit(ChatEvent::Assistant(
                "Plan completed and verified. Type /new to plan another task, or /quit to exit."
                    .to_owned(),
            ));
        }
        self.send_meta();
        Ok(())
    }

    fn status(&self) -> Result<()> {
        let Some(conductor) = &self.conductor else {
            self.emit(ChatEvent::Assistant(
                "No active session. Describe a task to start one.".to_owned(),
            ));
            return Ok(());
        };

        let session = conductor.session();
        let mut message = format!(
            "Session: {}\nState: {}\nEvents: {}",
            session.id(),
            session.state(),
            session.events()?.len()
        );
        if let Some(task) = session.task()? {
            message.push_str(&format!("\nTask: {}", task.text));
        }
        if let Some(plan) = session.active_plan() {
            message.push_str(&format!(
                "\nActive plan: {} v{}",
                plan.plan_id, plan.version
            ));
            if let Ok(Some(plan_details)) = session.plan_by_ref(plan) {
                for step in plan_details.steps {
                    message.push_str(&format!(
                        "\n  Step {}: {}",
                        step.id,
                        session.step_state(&step.id)
                    ));
                }
            }
        } else {
            message.push_str("\nActive plan: none");
        }
        if let Some(question_id) = session.pending_question() {
            message.push_str(&format!("\nPending question: {question_id}"));
            if let Ok(Some(question)) = session.pending_human_question() {
                message.push_str(&format!("\n  {}", question.text));
            }
        }
        if let Ok(Some(escalation)) = session.latest_escalation() {
            message.push_str(&format!(
                "\nLatest escalation: {:?} — {}",
                escalation.kind, escalation.trigger
            ));
        }
        message.push_str(&format!(
            "\nSession dir: {}",
            session.session_dir().display()
        ));
        message.push_str(&format!(
            "\nSummary: {}",
            ProjectPaths::new(&self.project)
                .summary_path(session.id())
                .display()
        ));
        message.push_str(&format!(
            "\nCaps: output {} tokens per attempt, context window {} tokens",
            self.options.num_predict, self.options.num_ctx
        ));
        message.push_str("\n\nModels:");
        for role in [ModelRole::Manager, ModelRole::Worker] {
            let chain = self
                .config
                .models(role)
                .iter()
                .map(ModelRef::label)
                .collect::<Vec<_>>();
            message.push_str(&format!(
                "\n  {}: {}",
                role.label(),
                if chain.is_empty() {
                    "(none)".to_owned()
                } else {
                    chain.join(" → ")
                }
            ));
        }

        self.emit(ChatEvent::Assistant(message));
        Ok(())
    }

    fn show_plan(&self) -> Result<()> {
        match &self.latest {
            Some(result) => {
                self.emit(ChatEvent::Assistant(format_planning_result(result)));
                self.emit(ChatEvent::Assistant(review_hint(result)));
            }
            None => self.emit(ChatEvent::Assistant(
                "No planning result is recorded yet. Describe a task or type /retry.".to_owned(),
            )),
        }
        Ok(())
    }

    fn list_provider_models(&self, provider_id: &str) -> Result<()> {
        let Some(provider) = self.config.provider(provider_id) else {
            self.emit(ChatEvent::ModelsFailed {
                provider: provider_id.to_owned(),
                error: format!("unknown provider `{provider_id}`"),
            });
            return Ok(());
        };

        let api_key = resolve_api_key(provider, &self.credentials);
        match list_models(provider, api_key.as_deref(), Duration::from_secs(30)) {
            Ok(models) => self.emit(ChatEvent::Models {
                provider: provider_id.to_owned(),
                models,
            }),
            Err(error) => self.emit(ChatEvent::ModelsFailed {
                provider: provider_id.to_owned(),
                error: error.to_string(),
            }),
        }
        Ok(())
    }

    fn save_provider(&mut self, provider: ProviderConfig, api_key: Option<String>) -> Result<()> {
        let id = provider.id.clone();
        self.config.upsert_provider(provider);
        self.config.validate()?;

        if let Some(key) = api_key.filter(|key| !key.trim().is_empty()) {
            self.credentials.set(id.clone(), key.trim().to_owned());
            if let Err(error) = self.credentials.save() {
                self.emit(ChatEvent::Assistant(format!(
                    "Provider `{id}` was saved, but the API key could not be stored: {error}\n\
                     Set the provider's environment variable instead."
                )));
            }
        }

        self.persist_config()?;
        self.refresh_router()?;
        self.emit(ChatEvent::Config(self.config.clone()));
        self.emit(ChatEvent::Assistant(format!(
            "Connected provider `{id}`. Use /models to add its models to a role."
        )));
        Ok(())
    }

    fn set_role_models(&mut self, role: ModelRole, models: Vec<ModelRef>) -> Result<()> {
        self.config.set_models(role, models);
        self.config.validate()?;
        self.persist_config()?;

        if matches!(role, ModelRole::Manager | ModelRole::Worker) {
            self.refresh_router()?;
        }

        self.emit(ChatEvent::Config(self.config.clone()));
        let chain = self
            .config
            .models(role)
            .iter()
            .map(ModelRef::label)
            .collect::<Vec<_>>();
        self.emit(ChatEvent::Assistant(format!(
            "{} models saved: {}",
            role.label(),
            if chain.is_empty() {
                "(none)".to_owned()
            } else {
                chain.join(" → ")
            }
        )));
        Ok(())
    }

    fn set_caps(&mut self, caps: ModelCaps) -> Result<()> {
        self.config.set_caps(caps)?;
        self.persist_config()?;
        self.options.num_predict = caps.max_output_tokens;
        self.options.num_ctx = caps.context_window;
        self.refresh_router()?;
        self.emit(ChatEvent::Config(self.config.clone()));
        self.emit(ChatEvent::Assistant(format!(
            "Token caps saved: output {} tokens per attempt, context window {} tokens.",
            caps.max_output_tokens, caps.context_window
        )));
        Ok(())
    }

    fn set_caps_command(&mut self, rest: &str) -> Result<()> {
        let values: Vec<&str> = rest.split_whitespace().collect();
        let parse = |value: &str, name: &str| {
            value.parse::<u32>().map_err(|_| {
                Error::Invalid(format!(
                    "{name} must be a positive integer, got `{value}`. Usage: /cap <output> [context]"
                ))
            })
        };
        let max_output_tokens = match values.first() {
            Some(value) => parse(value, "output cap")?,
            None => self.config.caps.max_output_tokens,
        };
        let context_window = match values.get(1) {
            Some(value) => parse(value, "context cap")?,
            None => self.config.caps.context_window,
        };
        if values.len() > 2 {
            return Err(Error::Invalid("Usage: /cap <output> [context]".to_owned()));
        }
        self.set_caps(ModelCaps {
            max_output_tokens,
            context_window,
        })
    }

    fn persist_config(&self) -> Result<()> {
        let paths = ProjectPaths::new(&self.project);
        paths.ensure_layout()?;
        self.config.save(&paths)
    }

    /// Rebuild the Manager router and, if a session is open, reopen it with the
    /// new chain while preserving conversation state.
    fn refresh_router(&mut self) -> Result<()> {
        if self.conductor.is_none() {
            return Ok(());
        }

        let session_id = self
            .conductor
            .as_ref()
            .expect("conductor checked above")
            .session()
            .id()
            .clone();

        let conductor = self.attach_worker(Conductor::open(
            ProjectPaths::new(&self.project),
            session_id,
            self.router()?,
            ExecutionMode::Execute,
        )?)?;

        self.conductor = Some(conductor);
        Ok(())
    }

    fn new_session(&mut self) {
        self.conductor = None;
        self.goal = None;
        self.notes.clear();
        self.latest = None;
        self.title_started = false;
        self.title_generation.fetch_add(1, Ordering::SeqCst);
        self.emit(ChatEvent::Assistant(
            "Started a fresh session. Describe the task you want planned.".to_owned(),
        ));
        self.send_meta();
    }

    fn plan_at(&self, index: usize) -> Option<&crate::model::Plan> {
        self.latest
            .as_ref()
            .and_then(|result| result.plans.get(index.saturating_sub(1)))
    }

    fn send_meta(&self) {
        let (state, active_plan) = match &self.conductor {
            Some(conductor) => (
                conductor.session().state().to_string(),
                conductor
                    .session()
                    .active_plan()
                    .map(|plan| format!("{} v{}", plan.plan_id, plan.version)),
            ),
            None => ("WAITING_FOR_TASK".to_owned(), None),
        };
        let _ = self.events.send(ChatEvent::Meta { state, active_plan });
    }

    fn report_error(&self, error: Error) {
        let _ = self.events.send(ChatEvent::Busy(false));
        let _ = self.events.send(ChatEvent::Error(error.to_string()));
        self.send_meta();
    }

    fn emit(&self, event: ChatEvent) {
        let _ = self.events.send(event);
    }
}

#[derive(Debug, PartialEq, Eq)]
enum ReviewAction {
    Approve(usize),
    Changes(usize, String),
    Reject(usize, String),
    Unclear(String),
}

/// Interpret one line of review input.
///
/// Indices are 1-based, matching the order presented to the human.
fn parse_review_action(text: &str, plan_count: usize) -> ReviewAction {
    let text = text.trim();

    if let Some(rest) = text.strip_prefix("/approve") {
        return match parse_leading_index(rest) {
            Some((index, "")) => validate_index(index, plan_count, ReviewAction::Approve),
            Some((index, extra)) => ReviewAction::Unclear(format!(
                "Unexpected text after /approve {}: `{extra}`",
                index
            )),
            None if plan_count == 1 => ReviewAction::Approve(1),
            None => {
                ReviewAction::Unclear("There are several plans. Use /approve <number>.".to_owned())
            }
        };
    }

    if let Some(rest) = text.strip_prefix("/changes") {
        return parse_changes(rest, plan_count);
    }

    if let Some(rest) = text.strip_prefix("/reject") {
        return parse_reject(rest, plan_count);
    }

    if let Ok(index) = text.parse::<usize>() {
        return validate_index(index, plan_count, ReviewAction::Approve);
    }

    let lower = text.to_ascii_lowercase();
    if matches!(lower.as_str(), "approve" | "approved" | "yes" | "y" | "ok") {
        return if plan_count == 1 {
            ReviewAction::Approve(1)
        } else {
            ReviewAction::Unclear("There are several plans. Use /approve <number>.".to_owned())
        };
    }

    if plan_count == 1 {
        ReviewAction::Changes(1, text.to_owned())
    } else {
        ReviewAction::Unclear(format!(
            "There are {plan_count} plans. Use /changes <number> <feedback> to choose one, \
             or /approve <number> to approve one."
        ))
    }
}

fn parse_changes(rest: &str, plan_count: usize) -> ReviewAction {
    let rest = rest.trim();
    if rest.is_empty() {
        return ReviewAction::Unclear(
            "Usage: /changes <number> <feedback>, or just type feedback with one plan.".to_owned(),
        );
    }

    match parse_leading_index(rest) {
        Some((index, feedback)) if (1..=plan_count).contains(&index) => {
            if feedback.is_empty() {
                ReviewAction::Unclear(format!(
                    "Tell me what should change in plan {index}: /changes {index} <feedback>."
                ))
            } else {
                ReviewAction::Changes(index, feedback.to_owned())
            }
        }
        Some((index, _)) => ReviewAction::Unclear(format!(
            "Plan {index} does not exist. There are {plan_count} plan(s)."
        )),
        None if plan_count == 1 => ReviewAction::Changes(1, rest.to_owned()),
        None => ReviewAction::Unclear(
            "There are several plans. Use /changes <number> <feedback>.".to_owned(),
        ),
    }
}

fn parse_reject(rest: &str, plan_count: usize) -> ReviewAction {
    let rest = rest.trim();
    if rest.is_empty() {
        return ReviewAction::Unclear(
            "A rejection needs a reason: /reject <number> <reason>.".to_owned(),
        );
    }

    match parse_leading_index(rest) {
        Some((index, reason)) if (1..=plan_count).contains(&index) => {
            if reason.is_empty() {
                ReviewAction::Unclear(format!("Add a reason: /reject {index} <reason>."))
            } else {
                ReviewAction::Reject(index, reason.to_owned())
            }
        }
        Some((index, _)) => ReviewAction::Unclear(format!(
            "Plan {index} does not exist. There are {plan_count} plan(s)."
        )),
        None if plan_count == 1 => ReviewAction::Reject(1, rest.to_owned()),
        None => ReviewAction::Unclear(
            "There are several plans. Use /reject <number> <reason>.".to_owned(),
        ),
    }
}

fn parse_leading_index(text: &str) -> Option<(usize, &str)> {
    let text = text.trim_start();
    let end = text
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(text.len());
    if end == 0 {
        return None;
    }
    let index = text[..end].parse().ok()?;
    let rest = text[end..].trim_start();
    Some((index, rest))
}

fn validate_index(
    index: usize,
    plan_count: usize,
    build: impl FnOnce(usize) -> ReviewAction,
) -> ReviewAction {
    if (1..=plan_count).contains(&index) {
        build(index)
    } else {
        ReviewAction::Unclear(format!(
            "Plan {index} does not exist. There are {plan_count} plan(s)."
        ))
    }
}

fn review_hint(result: &PlanningResult) -> String {
    if result.plans.is_empty() {
        return "Provide the missing information and press Enter, or type /new to start over."
            .to_owned();
    }
    if result.plans.len() == 1 {
        "Type a plan number or `approve` to approve it, type feedback to request changes, \
         or use /reject <reason>."
            .to_owned()
    } else {
        format!(
            "Type 1-{} to approve a plan, or use /changes <number> <feedback> or \
             /reject <number> <reason>.",
            result.plans.len()
        )
    }
}

fn help_text() -> String {
    "\
Commands:
  /approve [n]          Approve plan n (or the only plan)
  /changes [n] <text>   Ask the Manager to revise a plan
  /reject [n] <reason>  Reject a proposed plan
  /retry                Ask the Manager again
  /resume               Resume a paused approved plan
  /plan                 Show the latest proposal
  /models               Choose models per role, with fallbacks
  /connect              Add or update a model provider
  /cap [output] [ctx]   Set output-token and context-window caps
  /compaction           Compact chat history (keep first 2, last 3 messages)
  /status               Show session state and active plan
  /new                  Start a new session
  /quit                 Exit

With one plan, plain text is treated as a change request. With several plans,
use /changes <n> <text>. A bare plan number approves that plan."
        .to_owned()
}

/// Answer identity, capability, and smalltalk questions locally instead of
/// asking the Manager to plan a response.
fn direct_reply(text: &str) -> Option<String> {
    let trimmed = text.trim().to_ascii_lowercase();
    let normalized = trimmed
        .trim_matches(|character: char| {
            character.is_ascii_punctuation() || character.is_whitespace()
        })
        .to_owned();
    if normalized.is_empty() {
        return None;
    }

    let greeting = matches!(
        normalized.as_str(),
        "hi" | "hello"
            | "hey"
            | "yo"
            | "hiya"
            | "greetings"
            | "good morning"
            | "good afternoon"
            | "good evening"
    );
    let identity = normalized.contains("who are you")
        || normalized.contains("what are you")
        || normalized.contains("who r u")
        || normalized.contains("tell me about yourself")
        || normalized.contains("what is your name")
        || normalized.contains("what's your name")
        || normalized.contains("what is yoshvibe")
        || normalized.contains("what's yoshvibe")
        || normalized.contains("what can you do")
        || normalized.contains("what do you do")
        || normalized.contains("how do you work")
        || normalized.contains("how does this work");
    let thanks = matches!(
        normalized.as_str(),
        "thanks" | "thank you" | "thanks!" | "thx" | "ty"
    );

    if identity {
        return Some(
            "I'm the Conductor of YoshVibe, a hierarchical multi-agent development framework.\n\
             I own the conversation, the session, and repository context. When a task needs a \
             concrete plan, I package only the relevant context and ask the Manager to propose \
             one; nothing executes until you approve an exact plan version. After approval I \
             dispatch one Worker for the next approved step and verify its changes.\n\n\
             This was answered locally, without calling the Manager. Use /help to see commands."
                .to_owned(),
        );
    }
    let capability_question = (trimmed.contains('?')
        || normalized.starts_with("what ")
        || normalized.starts_with("which ")
        || normalized.starts_with("do you ")
        || normalized.starts_with("can you ")
        || normalized.starts_with("could you ")
        || normalized.starts_with("are you able"))
        && [
            "tool",
            "capabilit",
            "access",
            "permission",
            "command",
            "shell",
            "filesystem",
            "file system",
            "edit file",
            "read file",
            "what do you have",
            "able to",
        ]
        .iter()
        .any(|keyword| normalized.contains(keyword));
    if capability_question {
        return Some(
            "Right now I work only through YoshVibe's built-in Conductor features:\n\
             - reading this repository to materialise approved step context\n\
             - dispatching one Worker for an approved step, enforcing edit scope, applying its \
               scoped file changes, and running the step's deterministic verification command\n\
             - creating or resuming sessions and recording plans, approvals, changes, and rejections\n\
             - configuring providers, model chains, and token caps (/connect, /models, /cap)\n\
             - session status, plan review, and history commands\n\n\
             I have no shell beyond running the approved step's deterministic verification \
             command, and no web access. The Manager has no tools at all — it receives only the \
             context I send. Workers only see materialised context and have no repository \
             browsing tools.\n\n\
             This was answered locally, without calling the Manager."
                .to_owned(),
        );
    }
    if greeting {
        return Some(
            "Hello! I'm the Conductor of YoshVibe. Describe the task you want planned, or type \
             /help for commands."
                .to_owned(),
        );
    }
    if thanks {
        return Some("You're welcome. Send another task or /help for commands.".to_owned());
    }
    None
}

/// Deterministic fallback used if the Conductor title call fails.
fn fallback_title(text: &str) -> String {
    let line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    let mut words: Vec<&str> = line.split_whitespace().take(6).collect();
    if let Some(last) = words.last_mut() {
        *last = last.trim_end_matches(['?', '!', '.', ',', ';', ':']);
    }
    let title = words
        .into_iter()
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let title = if title.is_empty() {
        "New Chat".to_owned()
    } else {
        title
    };
    let mut clipped: String = title.chars().take(48).collect();
    if title.chars().count() > 48 {
        let trimmed = clipped.trim_end().to_owned();
        clipped = trimmed;
        clipped.push('…');
    }
    clipped
}

/// Rough token estimation (approx 4 chars per token for English).
fn estimate_prompt_tokens(goal: &str, context: &ContextPackage) -> u32 {
    let mut total = goal.len();
    for item in &context.items {
        total += item.content.len();
    }
    for c in &context.constraints {
        total += c.len();
    }
    // System prompt + schema overhead
    total += 3000;
    (total / 4) as u32
}

/// Rough token estimation for planning response.
fn estimate_response_tokens(result: &PlanningResult) -> u32 {
    let mut total = 0;
    for plan in &result.plans {
        total += plan.title.len();
        total += plan.summary.len();
        total += plan.goal.len();
        total += plan.approach.len();
        for step in &plan.steps {
            total += step.worker_task.len();
            total += step.done_when.len();
            total += step.verification_criterion.len();
        }
        total += plan.assumptions.iter().map(|s| s.len()).sum::<usize>();
        total += plan.risks.iter().map(|s| s.len()).sum::<usize>();
        total += plan.advantages.iter().map(|s| s.len()).sum::<usize>();
        total += plan.disadvantages.iter().map(|s| s.len()).sum::<usize>();
        for q in &plan.open_questions {
            total += q.text.len();
        }
    }
    if let Some(rec) = &result.recommendation {
        total += rec.reasoning.len();
    }
    total += result
        .missing_information
        .iter()
        .map(|s| s.len())
        .sum::<usize>();
    if let Some(b) = &result.blocker {
        total += b.len();
    }
    (total / 4) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_plan_plain_text_is_a_change_request() {
        assert_eq!(
            parse_review_action("please keep it to one step", 1),
            ReviewAction::Changes(1, "please keep it to one step".to_owned())
        );
    }

    #[test]
    fn bare_number_approves() {
        assert_eq!(parse_review_action("2", 3), ReviewAction::Approve(2));
        assert!(matches!(
            parse_review_action("4", 3),
            ReviewAction::Unclear(_)
        ));
    }

    #[test]
    fn explicit_approve_requires_a_number_for_multiple_plans() {
        assert_eq!(parse_review_action("/approve", 1), ReviewAction::Approve(1));
        assert!(matches!(
            parse_review_action("/approve", 2),
            ReviewAction::Unclear(_)
        ));
        assert_eq!(
            parse_review_action("/approve 2", 3),
            ReviewAction::Approve(2)
        );
    }

    #[test]
    fn changes_can_name_a_plan_or_default_to_one() {
        assert_eq!(
            parse_review_action("/changes 2 split step 1", 2),
            ReviewAction::Changes(2, "split step 1".to_owned())
        );
        assert_eq!(
            parse_review_action("/changes split step 1", 1),
            ReviewAction::Changes(1, "split step 1".to_owned())
        );
        assert!(matches!(
            parse_review_action("/changes split step 1", 2),
            ReviewAction::Unclear(_)
        ));
    }

    #[test]
    fn reject_requires_a_reason() {
        assert_eq!(
            parse_review_action("/reject 1 too broad", 1),
            ReviewAction::Reject(1, "too broad".to_owned())
        );
        assert_eq!(
            parse_review_action("/reject too broad", 1),
            ReviewAction::Reject(1, "too broad".to_owned())
        );
        assert!(matches!(
            parse_review_action("/reject", 1),
            ReviewAction::Unclear(_)
        ));
    }

    #[test]
    fn approval_words_work_for_one_plan() {
        assert_eq!(parse_review_action("yes", 1), ReviewAction::Approve(1));
        assert_eq!(parse_review_action("approve", 1), ReviewAction::Approve(1));
    }

    #[test]
    fn identity_and_greeting_questions_are_answered_locally() {
        let reply = direct_reply("hello who are you?").expect("identity reply");
        assert!(reply.contains("Conductor"), "{reply}");
        assert!(direct_reply("who are you?").is_some());
        assert!(direct_reply("what can you do").is_some());
        assert!(direct_reply("hello").is_some());
        assert!(direct_reply("thanks!").is_some());
        assert!(direct_reply("add a REST API endpoint").is_none());
    }

    #[test]
    fn capability_questions_are_answered_locally() {
        let reply =
            direct_reply("what tools do you have at your disposal?").expect("capability reply");
        assert!(reply.contains("no shell"), "{reply}");
        assert!(reply.contains("Manager has no tools"), "{reply}");
        assert!(direct_reply("can you edit files?").is_some());
        assert!(direct_reply("add a tool for parsing JSON").is_none());
    }

    #[test]
    fn fallback_title_summarises_the_first_message() {
        assert_eq!(
            fallback_title("what tools do you have at your disposal?"),
            "what tools do you have at"
        );
        assert_eq!(fallback_title("   "), "New Chat");
    }
}
