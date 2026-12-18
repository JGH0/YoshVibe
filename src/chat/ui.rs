//! Full-screen chat interface.
//!
//! The layout mirrors a terminal chat client: a scrolling conversation, a
//! status line, and a message box. Manager calls run on the engine thread, so
//! the spinner and input stay responsive while a local model is thinking.

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::Duration;

use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::{DefaultTerminal, Frame};
use unicode_width::UnicodeWidthChar;

use super::engine::{ChatCommand, ChatEvent, EngineConfig, spawn_engine};
use crate::context::{ChatSession, RoleTokenUsage};
use crate::error::{Error, Result};
use crate::ids::SessionId;
use crate::manager::OllamaConfig;
use crate::model::{ChatMessage as ModelChatMessage, Role as ModelMessageRole};
use crate::project::ProjectPaths;
use crate::provider::{
    Credentials, ModelCaps, ModelRef, ModelRole, PROVIDER_TEMPLATES, ProjectConfig, ProviderConfig,
    ProviderKind, valid_id,
};
use crate::usage::ContextStats;

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Options for the interactive chat command.
pub struct ChatOptions {
    pub project: PathBuf,
    pub session: Option<SessionId>,
    pub context_paths: Vec<PathBuf>,
    pub constraints: Vec<String>,
    pub manager: OllamaConfig,
    /// Explicit `--model` override for the local Ollama primary.
    pub model_override: Option<String>,
    /// Explicit `--host` override for the local Ollama provider.
    pub host_override: Option<String>,
}

/// Run the interactive chat UI until the user exits.
pub fn run_chat(options: ChatOptions) -> Result<()> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err(Error::Invalid(
            "the chat interface needs an interactive terminal; use `yvibe plan` or \
             `yvibe show` in scripts"
                .to_owned(),
        ));
    }

    let ChatOptions {
        project,
        session,
        context_paths,
        constraints,
        mut manager,
        model_override,
        host_override,
    } = options;
    let paths = ProjectPaths::new(&project);
    let (mut config, _) = ProjectConfig::load_or_default(&paths, &manager.model, &manager.host)?;
    config.apply_ollama_overrides(model_override.as_deref(), host_override.as_deref());
    config.validate()?;
    manager.apply_caps(config.caps);

    let credentials = Credentials::load().unwrap_or_default();

    let session_for_engine = session.clone();
    let (commands, events) = spawn_engine(EngineConfig {
        project,
        config: config.clone(),
        credentials,
        options: manager,
        session: session_for_engine,
        context_paths,
        constraints,
    })?;

    let mut terminal = ratatui::init();
    let result = ChatApp::new(commands, config, session).run(&mut terminal, events);
    ratatui::restore();
    result
}

struct CommandSpec {
    name: &'static str,
    description: &'static str,
    takes_args: bool,
}

const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "/help",
        description: "Show available commands",
        takes_args: false,
    },
    CommandSpec {
        name: "/cap",
        description: "Set output-token and context-window caps",
        takes_args: false,
    },
    CommandSpec {
        name: "/models",
        description: "Choose models per role, with fallbacks",
        takes_args: false,
    },
    CommandSpec {
        name: "/connect",
        description: "Add or update a model provider",
        takes_args: false,
    },
    CommandSpec {
        name: "/new",
        description: "Start a new session",
        takes_args: false,
    },
    CommandSpec {
        name: "/plan",
        description: "Show the latest plan proposal",
        takes_args: false,
    },
    CommandSpec {
        name: "/approve",
        description: "Approve plan n (or the only plan)",
        takes_args: true,
    },
    CommandSpec {
        name: "/changes",
        description: "Ask the Manager to revise a plan",
        takes_args: true,
    },
    CommandSpec {
        name: "/reject",
        description: "Reject a proposed plan",
        takes_args: true,
    },
    CommandSpec {
        name: "/retry",
        description: "Ask the Manager again",
        takes_args: false,
    },
    CommandSpec {
        name: "/resume",
        description: "Resume a paused approved plan",
        takes_args: false,
    },
    CommandSpec {
        name: "/compaction",
        description: "Compact chat history (keep first 2, last 3)",
        takes_args: false,
    },
    CommandSpec {
        name: "/status",
        description: "Show session state, active plan, and caps",
        takes_args: false,
    },
    CommandSpec {
        name: "/quit",
        description: "Exit YoshVibe",
        takes_args: false,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
    Status,
    System,
    Error,
}

impl Role {
    const fn label(self) -> &'static str {
        match self {
            Self::User => "you",
            Self::Assistant => "yvibe",
            Self::Status => "status",
            Self::System => "system",
            Self::Error => "error",
        }
    }

    fn role_style(self) -> Style {
        let colour = match self {
            Self::User => Color::Cyan,
            Self::Assistant => Color::Green,
            Self::Status => Color::Cyan,
            Self::System => Color::Yellow,
            Self::Error => Color::Red,
        };
        Style::default().fg(colour).add_modifier(Modifier::BOLD)
    }

    fn body_style(self) -> Style {
        match self {
            Self::Status => Style::default().fg(Color::Gray),
            Self::System => Style::default().fg(Color::Yellow),
            Self::Error => Style::default().fg(Color::LightRed),
            _ => Style::default(),
        }
    }

    #[allow(dead_code)]
    fn to_model(self) -> ModelMessageRole {
        match self {
            Self::User => ModelMessageRole::User,
            Self::Assistant => ModelMessageRole::Assistant,
            Self::Status | Self::System => ModelMessageRole::System,
            Self::Error => ModelMessageRole::User, // Error messages shown as user for storage
        }
    }
}

struct ChatMessage {
    role: Role,
    text: String,
}

impl ChatMessage {
    fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
        }
    }

    #[allow(dead_code)]
    fn to_model(&self) -> ModelChatMessage {
        ModelChatMessage {
            role: self.role.to_model(),
            content: self.text.clone(),
            tokens: None,
        }
    }
}

#[derive(Default)]
struct Input {
    chars: Vec<char>,
    cursor: usize,
}

impl Input {
    fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    fn text(&self) -> String {
        self.chars.iter().collect()
    }

    fn take(&mut self) -> String {
        let text: String = self.chars.iter().collect();
        self.chars.clear();
        self.cursor = 0;
        text
    }

    fn insert_char(&mut self, character: char) {
        if character == '\n' || character == '\r' {
            return;
        }
        self.chars.insert(self.cursor, character);
        self.cursor += 1;
    }

    fn insert_str(&mut self, text: &str) {
        for character in text.chars() {
            if character == '\n' || character == '\r' {
                self.insert_char(' ');
            } else {
                self.insert_char(character);
            }
        }
    }

    fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.chars.remove(self.cursor);
        }
    }

    fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    fn left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    fn right(&mut self) {
        if self.cursor < self.chars.len() {
            self.cursor += 1;
        }
    }

    fn home(&mut self) {
        self.cursor = 0;
    }

    fn end(&mut self) {
        self.cursor = self.chars.len();
    }
}

struct ChatApp {
    messages: Vec<ChatMessage>,
    input: Input,
    commands: Sender<ChatCommand>,
    busy: bool,
    spinner: usize,
    session: Option<String>,
    session_dir: Option<String>,
    state: String,
    active_plan: Option<String>,
    scroll: usize,
    max_scroll: usize,
    viewport: usize,
    follow: bool,
    should_quit: bool,
    engine_alive: bool,
    config: ProjectConfig,
    overlay: Option<Overlay>,
    /// Token usage for the current session (by role)
    token_usage: BTreeMap<ModelRole, RoleTokenUsage>,
    /// Context-package size/savings summary for the current session.
    context_stats: ContextStats,
    /// Current chat session for persistence
    chat_session: Option<ChatSession>,
    /// Project root for chat persistence
    project_root: Option<PathBuf>,
    /// Context window size for percentage calculation
    context_window: u32,
    /// Show right context panel
    show_context_panel: bool,
    /// Current activity shown next to the spinner while busy.
    current_activity: Option<String>,
    /// Highlighted slash-command suggestion.
    suggestion_index: usize,
    /// True after Esc dismisses the suggestion popup until the input changes.
    suggestions_dismissed: bool,
    /// Title generated before a chat session file exists.
    pending_title: Option<String>,
}

impl ChatApp {
    fn new(
        commands: Sender<ChatCommand>,
        config: ProjectConfig,
        session: Option<SessionId>,
    ) -> Self {
        let project_root = std::env::current_dir().ok();
        let chat_session = session.and_then(|sid| {
            project_root
                .as_ref()
                .and_then(|root| ChatSession::load(root, &sid).ok().flatten())
        });

        let mut token_usage = BTreeMap::new();
        let context_window = config.caps.context_window;
        if let Some(s) = &chat_session {
            for (role, usage) in &s.token_usage.by_role {
                let provider_role = match *role {
                    ModelMessageRole::System => ModelRole::Conductor,
                    ModelMessageRole::User => ModelRole::Manager, // User messages counted as Manager
                    ModelMessageRole::Assistant => ModelRole::Manager,
                    ModelMessageRole::Tool => ModelRole::Worker,
                };
                token_usage.insert(provider_role, usage.clone());
            }
        }

        Self {
            messages: vec![
                ChatMessage::new(
                    Role::Assistant,
                    "YoshVibe is ready. Describe the task you want planned. \
                     The Manager receives only the context I choose to send, and nothing \
                     executes until you approve an exact plan version.",
                ),
                ChatMessage::new(
                    Role::System,
                    "Dry-run planning only. /models picks models per role, /connect adds a \
                     provider, /cap sets token caps, /compaction compacts history, and /help \
                     lists all commands.",
                ),
            ],
            input: Input::default(),
            commands,
            busy: false,
            spinner: 0,
            session: None,
            session_dir: None,
            state: "WAITING_FOR_TASK".to_owned(),
            active_plan: None,
            scroll: 0,
            max_scroll: 0,
            viewport: 0,
            follow: true,
            should_quit: false,
            engine_alive: true,
            config,
            overlay: None,
            token_usage,
            context_stats: ContextStats::default(),
            chat_session,
            project_root,
            context_window,
            show_context_panel: true,
            current_activity: None,
            suggestion_index: 0,
            suggestions_dismissed: false,
            pending_title: None,
        }
    }

    fn run(&mut self, terminal: &mut DefaultTerminal, events: Receiver<ChatEvent>) -> Result<()> {
        loop {
            terminal.draw(|frame| self.render(frame))?;

            if event::poll(Duration::from_millis(80))? {
                match event::read()? {
                    Event::Key(key) if key.kind == KeyEventKind::Press => self.handle_key(key),
                    Event::Paste(text) => {
                        if !self.busy {
                            self.input.insert_str(&text);
                            self.follow = true;
                        }
                    }
                    Event::Resize(_, _) => {}
                    _ => {}
                }
            }

            self.drain_events(&events);
            if self.should_quit {
                break;
            }
        }

        let _ = self.commands.send(ChatCommand::Quit);
        Ok(())
    }

    fn drain_events(&mut self, events: &Receiver<ChatEvent>) {
        loop {
            match events.try_recv() {
                Ok(event) => self.handle_event(event),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if self.engine_alive {
                        self.engine_alive = false;
                        self.busy = false;
                        self.messages.push(ChatMessage::new(
                            Role::Error,
                            "The planning engine stopped unexpectedly. Press Ctrl+C to exit.",
                        ));
                        self.follow = true;
                    }
                    break;
                }
            }
        }
    }

    fn handle_event(&mut self, event: ChatEvent) {
        match event {
            ChatEvent::Session { id, dir, resumed } => {
                self.session = Some(id.clone());
                self.session_dir = Some(dir.clone());
                if !resumed {
                    // New session created - initialize chat session
                    if let Some(root) = &self.project_root {
                        let title = self
                            .pending_title
                            .take()
                            .unwrap_or_else(|| "New Chat".to_owned());
                        self.chat_session = Some(ChatSession::new(
                            SessionId::from_string(id),
                            root.clone(),
                            title,
                        ));
                    }
                } else if self.chat_session.is_none() {
                    // Resumed session - load chat history
                    if let Some(root) = &self.project_root {
                        self.chat_session = ChatSession::load(root, &SessionId::from_string(id))
                            .ok()
                            .flatten();
                    }
                }
            }
            ChatEvent::Assistant(text) => {
                self.messages.push(ChatMessage::new(Role::Assistant, text));
                self.follow = true;
            }
            ChatEvent::Status(text) => {
                self.current_activity = Some(text.clone());
                self.messages.push(ChatMessage::new(Role::Status, text));
                self.follow = true;
            }
            ChatEvent::Title(title) => {
                if let Some(session) = &mut self.chat_session {
                    session.title = title;
                    if let Some(root) = &self.project_root {
                        let _ = session.save(root);
                    }
                } else if title == "New Chat" {
                    self.pending_title = None;
                } else {
                    self.pending_title = Some(title);
                }
            }
            ChatEvent::Busy(busy) => {
                self.busy = busy;
                if busy {
                    self.follow = true;
                } else {
                    self.current_activity = None;
                }
            }
            ChatEvent::Meta { state, active_plan } => {
                if state == "WAITING_FOR_TASK" {
                    self.session = None;
                    self.session_dir = None;
                    self.chat_session = None;
                    self.pending_title = None;
                }
                self.state = state;
                self.active_plan = active_plan;
            }
            ChatEvent::Config(config) => {
                self.context_window = config.caps.context_window;
                self.config = config.clone();
                if let Some(Overlay::Models(models)) = &mut self.overlay {
                    models.on_config(config);
                }
            }
            ChatEvent::Models { provider, models } => {
                if let Some(Overlay::Models(overlay)) = &mut self.overlay {
                    overlay.on_models(&provider, models);
                }
            }
            ChatEvent::ModelsFailed { provider, error } => {
                if let Some(Overlay::Models(overlay)) = &mut self.overlay {
                    overlay.on_models_failed(&provider, &error);
                } else {
                    self.messages.push(ChatMessage::new(
                        Role::Error,
                        format!("Could not load models from `{provider}`: {error}"),
                    ));
                    self.follow = true;
                }
            }
            ChatEvent::Error(text) => {
                self.current_activity = None;
                self.messages.push(ChatMessage::new(Role::Error, text));
                self.follow = true;
            }
            ChatEvent::TokenUsage { usage, context } => {
                self.token_usage.clear();
                for (role, role_usage) in &usage.by_role {
                    self.token_usage.insert(
                        *role,
                        RoleTokenUsage {
                            input_tokens: role_usage.input_tokens,
                            output_tokens: role_usage.output_tokens,
                            cost_usd: role_usage.cost_usd,
                            call_count: role_usage.calls,
                        },
                    );
                }
                self.context_stats = context;
                // Persist the current session snapshot to the chat file.
                if let (Some(session), Some(root)) = (&mut self.chat_session, &self.project_root) {
                    let mut chat_usage = crate::context::TokenUsage::default();
                    for (role, role_usage) in &usage.by_role {
                        let message_role = match role {
                            ModelRole::Conductor => ModelMessageRole::System,
                            ModelRole::Manager => ModelMessageRole::Assistant,
                            ModelRole::Worker => ModelMessageRole::Tool,
                        };
                        chat_usage.by_role.insert(
                            message_role,
                            RoleTokenUsage {
                                input_tokens: role_usage.input_tokens,
                                output_tokens: role_usage.output_tokens,
                                cost_usd: role_usage.cost_usd,
                                call_count: role_usage.calls,
                            },
                        );
                    }
                    chat_usage.total_input = usage.total_input_tokens;
                    chat_usage.total_output = usage.total_output_tokens;
                    chat_usage.total_cost_usd = usage.total_cost_usd;
                    session.token_usage = chat_usage;
                    let _ = session.save(root);
                }
            }
            ChatEvent::Compact {
                keep_first,
                keep_last,
            } => {
                if let (Some(session), Some(root)) = (&mut self.chat_session, &self.project_root) {
                    session.compact(keep_first, keep_last, "Compacted older messages".to_owned());
                    // Rebuild UI messages from compacted session
                    self.messages.clear();
                    for msg in &session.messages {
                        self.messages.push(ChatMessage::new(
                            match msg.role {
                                ModelMessageRole::System => Role::System,
                                ModelMessageRole::User => Role::User,
                                ModelMessageRole::Assistant => Role::Assistant,
                                ModelMessageRole::Tool => Role::Error,
                            },
                            msg.content.clone(),
                        ));
                    }
                    let _ = session.save(root);
                    self.messages.push(ChatMessage::new(
                        Role::System,
                        format!(
                            "Session compacted (kept first {} and last {} messages)",
                            keep_first, keep_last
                        ),
                    ));
                    self.follow = true;
                } else {
                    self.messages.push(ChatMessage::new(
                        Role::System,
                        "No active session to compact.".to_owned(),
                    ));
                }
            }
            ChatEvent::Exiting => {
                self.should_quit = true;
            }
        }
    }

    fn handle_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }

        if self.overlay.is_some() {
            self.handle_overlay_key(key);
            return;
        }

        if key.modifiers.contains(KeyModifiers::CONTROL) {
            if let KeyCode::Char('u') = key.code {
                if !self.busy {
                    self.input = Input::default();
                }
            }
            return;
        }

        let suggestions = self.matching_commands();
        let popup = !suggestions.is_empty();

        match key.code {
            KeyCode::Enter => {
                if popup {
                    let spec = suggestions[self.suggestion_index.min(suggestions.len() - 1)];
                    let current = self.input.text();
                    if current.trim() == spec.name {
                        self.submit();
                    } else if spec.takes_args {
                        self.set_input(&format!("{} ", spec.name));
                        self.suggestions_dismissed = true;
                    } else {
                        self.set_input(spec.name);
                        self.submit();
                    }
                } else {
                    self.submit();
                }
            }
            KeyCode::Esc => {
                if popup {
                    self.suggestions_dismissed = true;
                } else if !self.busy {
                    self.input = Input::default();
                    self.reset_suggestions();
                }
            }
            KeyCode::Tab if popup => {
                let spec = suggestions[self.suggestion_index.min(suggestions.len() - 1)];
                if spec.takes_args {
                    self.set_input(&format!("{} ", spec.name));
                } else {
                    self.set_input(spec.name);
                }
                self.suggestions_dismissed = true;
            }
            KeyCode::Backspace => {
                if !self.busy {
                    self.input.backspace();
                    self.reset_suggestions();
                }
            }
            KeyCode::Delete => {
                if !self.busy {
                    self.input.delete();
                    self.reset_suggestions();
                }
            }
            KeyCode::Left => {
                if !self.busy {
                    self.input.left();
                }
            }
            KeyCode::Right => {
                if !self.busy {
                    self.input.right();
                }
            }
            KeyCode::Home => {
                if !self.busy {
                    self.input.home();
                }
            }
            KeyCode::End => {
                if !self.busy {
                    self.input.end();
                }
            }
            KeyCode::Up => {
                if popup {
                    self.suggestion_index = self.suggestion_index.saturating_sub(1);
                } else {
                    self.scroll_up(1);
                }
            }
            KeyCode::Down => {
                if popup {
                    self.suggestion_index = (self.suggestion_index + 1).min(suggestions.len() - 1);
                } else {
                    self.scroll_down(1);
                }
            }
            KeyCode::PageUp => self.scroll_up(self.viewport.max(1)),
            KeyCode::PageDown => self.scroll_down(self.viewport.max(1)),
            KeyCode::Char(character)
                if !self.busy
                    && !key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                self.input.insert_char(character);
                self.reset_suggestions();
            }
            _ => {}
        }
    }

    fn matching_commands(&self) -> Vec<&'static CommandSpec> {
        if self.busy || self.suggestions_dismissed {
            return Vec::new();
        }
        let text = self.input.text();
        if !text.starts_with('/') || text.chars().any(char::is_whitespace) {
            return Vec::new();
        }
        COMMANDS
            .iter()
            .filter(|command| command.name.starts_with(text.as_str()))
            .collect()
    }

    fn reset_suggestions(&mut self) {
        self.suggestion_index = 0;
        self.suggestions_dismissed = false;
    }

    fn set_input(&mut self, text: &str) {
        self.input = Input::default();
        self.input.insert_str(text);
        self.reset_suggestions();
    }

    fn scroll_up(&mut self, amount: usize) {
        self.follow = false;
        self.scroll = self.scroll.saturating_sub(amount);
    }

    fn scroll_down(&mut self, amount: usize) {
        if self.scroll >= self.max_scroll {
            self.follow = true;
            return;
        }
        self.scroll = (self.scroll + amount).min(self.max_scroll);
        if self.scroll >= self.max_scroll {
            self.follow = true;
        }
    }

    fn submit(&mut self) {
        if self.busy || !self.engine_alive || self.input.is_empty() {
            return;
        }

        let text = self.input.take();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }

        self.messages
            .push(ChatMessage::new(Role::User, text.clone()));
        self.follow = true;
        self.scroll = self.max_scroll;

        if matches!(trimmed, "/quit" | "/exit") {
            self.should_quit = true;
            let _ = self.commands.send(ChatCommand::Quit);
            return;
        }

        if trimmed == "/models" {
            self.overlay = Some(Overlay::Models(ModelsOverlay::new(self.config.clone())));
            return;
        }

        if trimmed == "/connect" {
            self.overlay = Some(Overlay::Connect(ConnectOverlay::new()));
            return;
        }

        if trimmed == "/cap" {
            self.overlay = Some(Overlay::Caps(CapsOverlay::new(self.config.caps)));
            return;
        }

        if self.commands.send(ChatCommand::Submit(text)).is_err() {
            self.engine_alive = false;
            self.messages.push(ChatMessage::new(
                Role::Error,
                "The planning engine is not available. Press Ctrl+C to exit.",
            ));
        }
    }

    fn render(&mut self, frame: &mut Frame) {
        self.spinner = (self.spinner + 1) % SPINNER.len();

        let suggestions = self.matching_commands();
        let popup_height = if suggestions.is_empty() {
            0
        } else {
            suggestions.len().min(6) as u16 + 2
        };

        let area = frame.area();
        let main_width = if self.show_context_panel && area.width > 80 {
            (area.width * 4) / 5
        } else {
            area.width
        };

        let chunks =
            Layout::horizontal([Constraint::Length(main_width), Constraint::Min(20)]).split(area);

        let mut constraints = vec![Constraint::Length(1), Constraint::Min(1)];
        if popup_height > 0 {
            constraints.push(Constraint::Length(popup_height));
        }
        constraints.extend([
            Constraint::Length(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ]);
        let main_chunks = Layout::vertical(constraints).split(chunks[0]);

        let mut row = 0;
        self.render_header(frame, main_chunks[row]);
        row += 1;
        self.render_history(frame, main_chunks[row]);
        row += 1;
        if popup_height > 0 {
            self.render_suggestions(frame, main_chunks[row], &suggestions);
            row += 1;
        }
        self.render_status(frame, main_chunks[row]);
        row += 1;
        self.render_input(frame, main_chunks[row]);
        row += 1;
        self.render_footer(frame, main_chunks[row]);

        if self.show_context_panel && area.width > 80 {
            self.render_context_panel(frame, chunks[1]);
        }

        self.render_overlay(frame);
    }

    fn render_suggestions(
        &self,
        frame: &mut Frame,
        area: Rect,
        suggestions: &[&'static CommandSpec],
    ) {
        if area.height < 3 || area.width < 12 {
            return;
        }
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::DarkGray))
            .title(Span::styled(
                " Commands ",
                Style::default().fg(Color::DarkGray),
            ));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        if inner.width == 0 || inner.height == 0 {
            return;
        }

        let rows = inner.height as usize;
        let selected = self.suggestion_index.min(suggestions.len() - 1);
        let start = window_start(selected, suggestions.len(), rows);
        let mut lines: Vec<Line<'static>> = Vec::new();
        for (offset, command) in suggestions.iter().skip(start).take(rows).enumerate() {
            let index = start + offset;
            let highlighted = index == selected;
            let name_style = if highlighted {
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Gray)
            };
            lines.push(Line::from(vec![
                Span::styled(
                    if highlighted { "› " } else { "  " },
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(format!("{:<12}", command.name), name_style),
                Span::styled(
                    clip(command.description, inner.width.saturating_sub(14) as usize),
                    Style::default().fg(Color::DarkGray),
                ),
            ]));
        }
        frame.render_widget(Paragraph::new(lines), inner);
    }

    fn handle_overlay_key(&mut self, key: KeyEvent) {
        let send = match self.overlay.as_mut() {
            Some(Overlay::Models(models)) => models.on_key(key),
            Some(Overlay::Connect(connect)) => connect.on_key(key),
            Some(Overlay::Caps(caps)) => caps.on_key(key),
            None => OverlayAction::None,
        };

        match send {
            OverlayAction::None => {}
            OverlayAction::Close => self.overlay = None,
            OverlayAction::Send(command) => {
                if self.commands.send(command).is_err() {
                    self.engine_alive = false;
                }
            }
            OverlayAction::SendClose(command) => {
                if self.commands.send(command).is_err() {
                    self.engine_alive = false;
                }
                self.overlay = None;
            }
        }
    }

    fn render_overlay(&self, frame: &mut Frame) {
        let Some(overlay) = &self.overlay else {
            return;
        };

        let area = centered_rect(frame.area(), 78, 22);
        if area.width < 20 || area.height < 6 {
            return;
        }
        frame.render_widget(Clear, area);

        match overlay {
            Overlay::Models(models) => models.render(frame, area),
            Overlay::Connect(connect) => connect.render(frame, area),
            Overlay::Caps(caps) => caps.render(frame, area),
        }
    }

    fn render_header(&self, frame: &mut Frame, area: Rect) {
        let mut spans = vec![Span::styled(
            " YoshVibe ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )];

        if let Some(session) = &self.session {
            spans.push(Span::styled(
                format!("{}  ", short_session(session)),
                Style::default().fg(Color::DarkGray),
            ));
        }
        spans.push(Span::styled(self.state.clone(), state_style(&self.state)));

        if let Some(plan) = &self.active_plan {
            spans.push(Span::styled(
                format!("  ·  {plan}"),
                Style::default().fg(Color::Gray),
            ));
        }

        frame.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn render_history(&mut self, frame: &mut Frame, area: Rect) {
        let text = self.history_text();
        let paragraph = Paragraph::new(text).wrap(Wrap { trim: false });
        let line_count = paragraph.line_count(area.width);
        self.viewport = area.height as usize;
        self.max_scroll = line_count.saturating_sub(self.viewport);

        if self.follow {
            self.scroll = self.max_scroll;
        } else {
            self.scroll = self.scroll.min(self.max_scroll);
        }

        let offset = self.scroll.min(u16::MAX as usize) as u16;
        frame.render_widget(paragraph.scroll((offset, 0)), area);
    }

    fn history_text(&self) -> Text<'static> {
        let mut lines: Vec<Line<'static>> = Vec::new();

        for (index, message) in self.messages.iter().enumerate() {
            if index > 0 {
                lines.push(Line::default());
            }
            lines.push(Line::from(Span::styled(
                format!("▌ {}", message.role.label()),
                message.role.role_style(),
            )));
            for line in message.text.trim_end_matches('\n').split('\n') {
                lines.push(Line::from(Span::styled(
                    line.to_owned(),
                    message.role.body_style(),
                )));
            }
        }

        Text::from(lines)
    }

    fn render_status(&self, frame: &mut Frame, area: Rect) {
        let mut spans = Vec::new();

        if self.busy {
            let activity = self
                .current_activity
                .as_deref()
                .unwrap_or("Manager is thinking…");
            spans.push(Span::styled(
                format!("{} {activity}", SPINNER[self.spinner]),
                Style::default().fg(Color::Yellow),
            ));
        } else {
            spans.push(Span::styled(self.hint(), Style::default().fg(Color::Gray)));
        }

        if let Some(dir) = &self.session_dir {
            spans.push(Span::styled(
                format!("   {dir}"),
                Style::default().fg(Color::DarkGray),
            ));
        }

        frame.render_widget(Paragraph::new(Line::from(spans)), area);
    }

    fn hint(&self) -> String {
        if !self.engine_alive {
            return "Engine stopped. Press Ctrl+C to exit.".to_owned();
        }

        match self.state.as_str() {
            "WAITING_FOR_TASK" | "NEW" => {
                "Describe the task you want planned · /help for commands".to_owned()
            }
            "AWAITING_PLAN_APPROVAL" => {
                "Type a plan number to approve · type feedback to request changes · /help"
                    .to_owned()
            }
            "AWAITING_HUMAN" => "Provide the missing information, or /new to start over".to_owned(),
            "PLANNING" | "GATHERING_CONTEXT" => {
                "Type a correction and press Enter to replan · /retry".to_owned()
            }
            "REJECTED" => "Send new direction to replan, or /new".to_owned(),
            "REPLANNING" => {
                "Execution escalated · /retry to ask Manager for a revised plan".to_owned()
            }
            "PAUSED" => "Paused · /resume to continue · /new for another task · /status".to_owned(),
            "COMPLETED" => "Task complete · /new for another task".to_owned(),
            _ => " /help for commands · /quit to exit".to_owned(),
        }
    }

    fn render_input(&self, frame: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::DarkGray))
            .title(Span::styled(
                " Message ",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        if inner.width == 0 || inner.height == 0 {
            return;
        }

        let spans = self.input_spans(inner.width as usize);
        frame.render_widget(Paragraph::new(Line::from(spans)), inner);
    }

    fn input_spans(&self, width: usize) -> Vec<Span<'static>> {
        let mut spans = vec![Span::styled("› ", Style::default().fg(Color::Cyan))];

        let available = width.saturating_sub(2).max(1);

        if self.input.is_empty() {
            if self.busy {
                spans.push(Span::styled(
                    "Waiting for the Manager…",
                    Style::default().fg(Color::DarkGray),
                ));
            } else {
                spans.push(Span::styled(
                    " ",
                    Style::default().add_modifier(Modifier::REVERSED),
                ));
                spans.push(Span::styled(
                    "Describe a task or type /help…",
                    Style::default().fg(Color::DarkGray),
                ));
            }
            return spans;
        }

        let chars = &self.input.chars;
        let cursor = self.input.cursor;

        let mut start = 0;
        while start < cursor && display_width(&chars[start..cursor]) > available.saturating_sub(1) {
            start += 1;
        }

        let mut visible = Vec::new();
        let mut used = 0;
        for &character in chars.iter().skip(start) {
            let character_width = character.width().unwrap_or(0).max(1);
            if used + character_width > available {
                break;
            }
            visible.push(character);
            used += character_width;
        }

        let cursor_relative = cursor.saturating_sub(start).min(visible.len());
        let before: String = visible[..cursor_relative].iter().collect();
        let cursor_character = visible.get(cursor_relative).copied();
        let after: String = if cursor_relative < visible.len() {
            visible[cursor_relative + 1..].iter().collect()
        } else {
            String::new()
        };

        if !before.is_empty() {
            spans.push(Span::raw(before));
        }
        spans.push(Span::styled(
            cursor_character
                .map(|character| character.to_string())
                .unwrap_or_else(|| " ".to_owned()),
            Style::default().add_modifier(Modifier::REVERSED),
        ));
        if !after.is_empty() {
            spans.push(Span::raw(after));
        }

        spans
    }

    fn render_footer(&self, frame: &mut Frame, area: Rect) {
        let footer = Line::from(vec![
            Span::styled(
                " Enter ",
                Style::default().fg(Color::Black).bg(Color::DarkGray),
            ),
            Span::styled(" send   ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                " ↑↓ ",
                Style::default().fg(Color::Black).bg(Color::DarkGray),
            ),
            Span::styled(" scroll   ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                " PgUp/PgDn ",
                Style::default().fg(Color::Black).bg(Color::DarkGray),
            ),
            Span::styled(" page   ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                " Ctrl+U ",
                Style::default().fg(Color::Black).bg(Color::DarkGray),
            ),
            Span::styled(" clear   ", Style::default().fg(Color::DarkGray)),
            Span::styled(
                " Ctrl+C ",
                Style::default().fg(Color::Black).bg(Color::DarkGray),
            ),
            Span::styled(" quit", Style::default().fg(Color::DarkGray)),
        ]);
        frame.render_widget(Paragraph::new(footer), area);
    }

    fn render_context_panel(&self, frame: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan))
            .title(Span::styled(
                " Context ",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        if inner.width < 10 || inner.height < 5 {
            return;
        }

        let mut lines: Vec<Line> = Vec::new();

        // Title
        if let Some(title) = self
            .chat_session
            .as_ref()
            .map(|session| session.title.clone())
            .or_else(|| self.pending_title.clone())
        {
            lines.push(Line::from(vec![
                Span::styled("Title: ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(title),
            ]));
            lines.push(Line::default());
        } else if let Some(sess) = &self.session {
            lines.push(Line::from(vec![
                Span::styled("Session: ", Style::default().add_modifier(Modifier::BOLD)),
                Span::raw(sess),
            ]));
            lines.push(Line::default());
        }

        // Model chains
        lines.push(Line::from(Span::styled(
            "Models:",
            Style::default().add_modifier(Modifier::BOLD),
        )));
        for role in [ModelRole::Conductor, ModelRole::Manager, ModelRole::Worker] {
            let chain = self.config.models(role);
            if !chain.is_empty() {
                let labels: Vec<String> = chain.iter().map(|m| m.label()).collect();
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  {}: ", role.label()),
                        Style::default().fg(Color::Gray),
                    ),
                    Span::raw(labels.join(" → ")),
                ]));
            }
        }
        lines.push(Line::default());

        // Token usage by role
        lines.push(Line::from(Span::styled(
            "Token Usage:",
            Style::default().add_modifier(Modifier::BOLD),
        )));
        let mut total_input = 0u64;
        let mut total_output = 0u64;
        let mut total_cost = 0.0f64;

        for role in [ModelRole::Conductor, ModelRole::Manager, ModelRole::Worker] {
            if let Some(usage) = self.token_usage.get(&role) {
                if usage.call_count > 0 || usage.input_tokens > 0 || usage.output_tokens > 0 {
                    let cost = usage.cost_usd;
                    total_input += usage.input_tokens;
                    total_output += usage.output_tokens;
                    total_cost += cost;
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("  {}: ", role.label()),
                            Style::default().fg(Color::Gray),
                        ),
                        Span::raw(format!(
                            "{} in / {} out ({} calls)  ${:.6}",
                            usage.input_tokens, usage.output_tokens, usage.call_count, cost
                        )),
                    ]));
                }
            }
        }

        lines.push(Line::default());
        lines.push(Line::from(vec![
            Span::styled("  Total: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(format!(
                "{} in / {} out  ${:.6}",
                total_input, total_output, total_cost
            )),
        ]));
        lines.push(Line::default());

        if self.context_stats.packages > 0 {
            lines.push(Line::from(Span::styled(
                "Context packaging:",
                Style::default().add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(Span::styled(
                format!(
                    "  {} curated / {} baseline tokens · saved {:.1}%",
                    self.context_stats.estimated_tokens,
                    self.context_stats.baseline_tokens,
                    self.context_stats.savings_percent
                ),
                Style::default().fg(Color::Cyan),
            )));
            lines.push(Line::default());
        }

        // Context window usage
        let used = total_input + total_output;
        if self.context_window > 0 {
            let pct = (used as f32 / self.context_window as f32 * 100.0).min(100.0);
            let color = if pct > 90.0 {
                Color::Red
            } else if pct > 70.0 {
                Color::Yellow
            } else {
                Color::Green
            };
            lines.push(Line::from(vec![
                Span::styled("Context: ", Style::default().add_modifier(Modifier::BOLD)),
                Span::styled(
                    format!("{} / {} tokens ({:.1}%)", used, self.context_window, pct),
                    Style::default().fg(color),
                ),
            ]));
            // Simple bar
            let bar_width = inner.width.saturating_sub(2) as usize;
            let filled = ((pct / 100.0) * bar_width as f32) as usize;
            let bar = "█".repeat(filled) + &"░".repeat(bar_width.saturating_sub(filled));
            lines.push(Line::from(Span::styled(
                bar,
                Style::default().fg(Color::Cyan),
            )));
        }

        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }
}

enum Overlay {
    Models(ModelsOverlay),
    Connect(ConnectOverlay),
    Caps(CapsOverlay),
}

enum OverlayAction {
    None,
    Close,
    Send(ChatCommand),
    SendClose(ChatCommand),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConnectStep {
    Template,
    Id,
    BaseUrl,
    ApiKey,
}

struct ModelsOverlay {
    config: ProjectConfig,
    role: ModelRole,
    selected: usize,
    mode: ModelsMode,
    status: Option<(String, bool)>,
}

enum ModelsMode {
    Chain,
    Providers {
        selected: usize,
    },
    ProviderModels {
        provider: String,
        models: Vec<String>,
        selected: usize,
        loading: bool,
        error: Option<String>,
    },
}

impl ModelsOverlay {
    fn new(config: ProjectConfig) -> Self {
        Self {
            config,
            role: ModelRole::Manager,
            selected: 0,
            mode: ModelsMode::Chain,
            status: None,
        }
    }

    fn chain(&self) -> &[ModelRef] {
        self.config.models(self.role)
    }

    fn row_count(&self) -> usize {
        self.chain().len() + 1
    }

    fn on_config(&mut self, config: ProjectConfig) {
        if let Some((message, false)) = &self.status {
            if message.starts_with("Saving") {
                self.status = Some((format!("Saved {} models.", self.role.label()), false));
            }
        }
        self.config = config;
        if matches!(self.mode, ModelsMode::Chain) {
            self.selected = self.selected.min(self.row_count().saturating_sub(1));
        }
    }

    fn on_models(&mut self, provider: &str, models: Vec<String>) {
        if let ModelsMode::ProviderModels {
            provider: current,
            models: list,
            selected,
            loading,
            error,
        } = &mut self.mode
        {
            if current == provider {
                *list = models;
                *selected = 0;
                *loading = false;
                *error = None;
            }
        }
    }

    fn on_models_failed(&mut self, provider: &str, message: &str) {
        if let ModelsMode::ProviderModels {
            provider: current,
            loading,
            error,
            ..
        } = &mut self.mode
        {
            if current == provider {
                *loading = false;
                *error = Some(message.to_owned());
            }
        } else {
            self.status = Some((message.to_owned(), true));
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> OverlayAction {
        if matches!(self.mode, ModelsMode::Chain) {
            return self.chain_key(key);
        }

        match &mut self.mode {
            ModelsMode::Providers { selected } => match key.code {
                KeyCode::Esc => OverlayAction::Close,
                KeyCode::Up => {
                    *selected = selected.saturating_sub(1);
                    OverlayAction::None
                }
                KeyCode::Down => {
                    *selected = (*selected + 1).min(self.config.providers.len().saturating_sub(1));
                    OverlayAction::None
                }
                KeyCode::Enter => {
                    let Some(provider) = self.config.providers.get(*selected) else {
                        return OverlayAction::None;
                    };
                    let id = provider.id.clone();
                    self.mode = ModelsMode::ProviderModels {
                        provider: id.clone(),
                        models: Vec::new(),
                        selected: 0,
                        loading: true,
                        error: None,
                    };
                    OverlayAction::Send(ChatCommand::ListModels { provider: id })
                }
                _ => OverlayAction::None,
            },
            ModelsMode::ProviderModels {
                provider,
                models,
                selected,
                loading,
                ..
            } => match key.code {
                KeyCode::Esc => {
                    self.mode = ModelsMode::Chain;
                    OverlayAction::None
                }
                KeyCode::Up => {
                    *selected = selected.saturating_sub(1);
                    OverlayAction::None
                }
                KeyCode::Down => {
                    if !*loading && !models.is_empty() {
                        *selected = (*selected + 1).min(models.len() - 1);
                    }
                    OverlayAction::None
                }
                KeyCode::Char('r') => {
                    *loading = true;
                    OverlayAction::Send(ChatCommand::ListModels {
                        provider: provider.clone(),
                    })
                }
                KeyCode::Enter => {
                    if *loading {
                        return OverlayAction::None;
                    }
                    let Some(model) = models.get(*selected).cloned() else {
                        return OverlayAction::None;
                    };
                    let provider = provider.clone();
                    self.add_model(&provider, &model)
                }
                _ => OverlayAction::None,
            },
            ModelsMode::Chain => OverlayAction::None,
        }
    }

    fn chain_key(&mut self, key: KeyEvent) -> OverlayAction {
        match key.code {
            KeyCode::Esc => OverlayAction::Close,
            KeyCode::Tab => {
                self.role = match self.role {
                    ModelRole::Conductor => ModelRole::Manager,
                    ModelRole::Manager => ModelRole::Worker,
                    ModelRole::Worker => ModelRole::Conductor,
                };
                self.selected = 0;
                self.status = None;
                OverlayAction::None
            }
            KeyCode::Up => {
                self.selected = self.selected.saturating_sub(1);
                OverlayAction::None
            }
            KeyCode::Down => {
                self.selected = (self.selected + 1).min(self.row_count().saturating_sub(1));
                OverlayAction::None
            }
            KeyCode::Enter if self.selected >= self.chain().len() => {
                self.mode = ModelsMode::Providers { selected: 0 };
                OverlayAction::None
            }
            KeyCode::Enter => self.promote_selected(),
            KeyCode::Char('p') => self.promote_selected(),
            KeyCode::Delete | KeyCode::Char('d') => self.remove_selected(),
            _ => OverlayAction::None,
        }
    }

    fn promote_selected(&mut self) -> OverlayAction {
        if self.selected == 0 || self.selected >= self.chain().len() {
            return OverlayAction::None;
        }

        let mut chain = self.chain().to_vec();
        chain.swap(0, self.selected);
        self.selected = 0;
        self.commit(chain)
    }

    fn remove_selected(&mut self) -> OverlayAction {
        if self.selected >= self.chain().len() {
            return OverlayAction::None;
        }
        if self.role == ModelRole::Manager && self.chain().len() == 1 {
            self.status = Some((
                "The Manager needs at least one model. Add another before removing this one."
                    .to_owned(),
                true,
            ));
            return OverlayAction::None;
        }

        let mut chain = self.chain().to_vec();
        chain.remove(self.selected);
        self.selected = self.selected.min(chain.len());
        self.commit(chain)
    }

    fn add_model(&mut self, provider: &str, model: &str) -> OverlayAction {
        let mut chain = self.chain().to_vec();
        let reference = ModelRef::new(provider, model);
        if !chain.contains(&reference) {
            chain.push(reference);
        }
        self.mode = ModelsMode::Chain;
        self.selected = chain.len().saturating_sub(1);
        self.commit(chain)
    }

    fn commit(&mut self, chain: Vec<ModelRef>) -> OverlayAction {
        self.config.set_models(self.role, chain.clone());
        self.status = Some((format!("Saving {} models…", self.role.label()), false));
        OverlayAction::Send(ChatCommand::SetRoleModels {
            role: self.role,
            models: chain,
        })
    }

    fn render(&self, frame: &mut Frame, area: Rect) {
        let block = modal_block("Models by role");
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let mut lines: Vec<Line<'static>> = Vec::new();
        lines.push(role_tabs(self.role));
        lines.push(Line::default());

        match &self.mode {
            ModelsMode::Chain => {
                for (index, model) in self.chain().iter().enumerate() {
                    let marker = if index == self.selected { "› " } else { "  " };
                    let position = if index == 0 {
                        "primary".to_owned()
                    } else {
                        format!("fallback {index}")
                    };
                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("{marker}{}. ", index + 1),
                            Style::default().fg(Color::DarkGray),
                        ),
                        Span::styled(
                            model.label(),
                            if index == self.selected {
                                Style::default()
                                    .fg(Color::Cyan)
                                    .add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(
                            format!("   {position}"),
                            Style::default().fg(Color::DarkGray),
                        ),
                    ]));
                }

                let marker = if self.selected >= self.chain().len() {
                    "› "
                } else {
                    "  "
                };
                lines.push(Line::from(Span::styled(
                    format!("{marker}+ Add a model"),
                    if self.selected >= self.chain().len() {
                        Style::default()
                            .fg(Color::Green)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(Color::Green)
                    },
                )));
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    format!(
                        "{} · {}. Fallbacks are tried in order when a model fails.",
                        self.role.label(),
                        self.role.description()
                    ),
                    Style::default().fg(Color::DarkGray),
                )));
            }
            ModelsMode::Providers { selected } => {
                lines.push(Line::from(Span::styled(
                    "Choose a provider:",
                    Style::default().fg(Color::Gray),
                )));
                if self.config.providers.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "No providers configured. Use /connect to add one.",
                        Style::default().fg(Color::Yellow),
                    )));
                }
                for (index, provider) in self.config.providers.iter().enumerate() {
                    let selected = index == *selected;
                    lines.push(Line::from(vec![
                        Span::styled(
                            if selected { "› " } else { "  " },
                            Style::default().fg(Color::DarkGray),
                        ),
                        Span::styled(
                            provider.display_name(),
                            if selected {
                                Style::default()
                                    .fg(Color::Cyan)
                                    .add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(
                            format!("   {}", provider.base_url),
                            Style::default().fg(Color::DarkGray),
                        ),
                    ]));
                }
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "Esc back to the chain",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            ModelsMode::ProviderModels {
                provider,
                models,
                selected,
                loading,
                error,
            } => {
                lines.push(Line::from(vec![
                    Span::styled("Models from ", Style::default().fg(Color::Gray)),
                    Span::styled(
                        provider.clone(),
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
                lines.push(Line::default());

                let available = inner.height.saturating_sub(7) as usize;
                if *loading {
                    lines.push(Line::from(Span::styled(
                        "Loading models…",
                        Style::default().fg(Color::Yellow),
                    )));
                } else if let Some(error) = error {
                    lines.push(Line::from(Span::styled(
                        clip(error, inner.width as usize),
                        Style::default().fg(Color::Red),
                    )));
                    lines.push(Line::from(Span::styled(
                        "Press r to retry, Esc to go back.",
                        Style::default().fg(Color::DarkGray),
                    )));
                } else if models.is_empty() {
                    lines.push(Line::from(Span::styled(
                        "This provider reported no models.",
                        Style::default().fg(Color::Yellow),
                    )));
                } else {
                    let start = window_start(*selected, models.len(), available.max(1));
                    for (offset, model) in
                        models.iter().skip(start).take(available.max(1)).enumerate()
                    {
                        let index = start + offset;
                        let highlighted = index == *selected;
                        lines.push(Line::from(vec![
                            Span::styled(
                                if highlighted { "› " } else { "  " },
                                Style::default().fg(Color::DarkGray),
                            ),
                            Span::styled(
                                model.clone(),
                                if highlighted {
                                    Style::default()
                                        .fg(Color::Cyan)
                                        .add_modifier(Modifier::BOLD)
                                } else {
                                    Style::default()
                                },
                            ),
                        ]));
                    }
                    lines.push(Line::default());
                    lines.push(Line::from(Span::styled(
                        "Enter add to the chain · r refresh · Esc back",
                        Style::default().fg(Color::DarkGray),
                    )));
                }
            }
        }

        if let Some((message, error)) = &self.status {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                message.clone(),
                Style::default().fg(if *error { Color::Red } else { Color::Green }),
            )));
        }

        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }
}

struct ConnectOverlay {
    template: usize,
    step: ConnectStep,
    id: Input,
    label: String,
    kind: ProviderKind,
    base_url: Input,
    api_key: Input,
    api_key_env: Option<String>,
    error: Option<String>,
}

impl ConnectOverlay {
    fn new() -> Self {
        Self {
            template: 0,
            step: ConnectStep::Template,
            id: Input::default(),
            label: String::new(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: Input::default(),
            api_key: Input::default(),
            api_key_env: None,
            error: None,
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> OverlayAction {
        match self.step {
            ConnectStep::Template => match key.code {
                KeyCode::Esc => OverlayAction::Close,
                KeyCode::Up => {
                    self.template = self.template.saturating_sub(1);
                    OverlayAction::None
                }
                KeyCode::Down => {
                    self.template = (self.template + 1).min(PROVIDER_TEMPLATES.len() - 1);
                    OverlayAction::None
                }
                KeyCode::Enter => {
                    self.choose_template(self.template);
                    OverlayAction::None
                }
                _ => OverlayAction::None,
            },
            ConnectStep::Id => {
                if key.code == KeyCode::Esc {
                    self.step = ConnectStep::Template;
                    return OverlayAction::None;
                }
                if key.code == KeyCode::Enter {
                    if valid_id(self.id.text().trim()) {
                        self.error = None;
                        self.step = ConnectStep::BaseUrl;
                    } else {
                        self.error = Some(
                            "Use letters, digits, `-`, `_`, or `.` for the provider id.".to_owned(),
                        );
                    }
                    return OverlayAction::None;
                }
                edit_input(&mut self.id, key);
                OverlayAction::None
            }
            ConnectStep::BaseUrl => {
                if key.code == KeyCode::Esc {
                    self.step = if self.id.text().trim().is_empty() {
                        ConnectStep::Template
                    } else {
                        ConnectStep::Id
                    };
                    return OverlayAction::None;
                }
                if key.code == KeyCode::Enter {
                    let url = self.base_url.text();
                    let url = url.trim();
                    if !url.starts_with("http://") && !url.starts_with("https://") {
                        self.error =
                            Some("The base URL must start with http:// or https://".to_owned());
                        return OverlayAction::None;
                    }
                    self.error = None;
                    if self.kind.requires_key() {
                        self.step = ConnectStep::ApiKey;
                    } else {
                        return self.submit();
                    }
                    return OverlayAction::None;
                }
                edit_input(&mut self.base_url, key);
                OverlayAction::None
            }
            ConnectStep::ApiKey => {
                if key.code == KeyCode::Esc {
                    self.step = ConnectStep::BaseUrl;
                    return OverlayAction::None;
                }
                if key.code == KeyCode::Enter {
                    return self.submit();
                }
                edit_input(&mut self.api_key, key);
                OverlayAction::None
            }
        }
    }

    fn choose_template(&mut self, index: usize) {
        let template = &PROVIDER_TEMPLATES[index];
        self.label = template.label.to_owned();
        self.kind = template.kind;
        self.api_key_env = template.api_key_env.map(ToOwned::to_owned);
        self.api_key = Input::default();
        self.error = None;

        if template.id == "custom-openai" {
            self.id = Input::default();
            self.base_url = Input::default();
            self.step = ConnectStep::Id;
        } else {
            self.id = Input::default();
            for character in template.id.chars() {
                self.id.insert_char(character);
            }
            self.base_url = Input::default();
            for character in template.base_url.chars() {
                self.base_url.insert_char(character);
            }
            self.step = ConnectStep::BaseUrl;
        }
    }

    fn submit(&mut self) -> OverlayAction {
        let id = self.id.text().trim().to_owned();
        if !valid_id(&id) {
            self.error = Some("Choose a valid provider id first.".to_owned());
            self.step = ConnectStep::Id;
            return OverlayAction::None;
        }

        let provider = ProviderConfig::new(
            id,
            self.label.clone(),
            self.kind,
            self.base_url.text(),
            self.api_key_env.clone(),
        );

        let key = self.api_key.text().trim().to_owned();
        OverlayAction::SendClose(ChatCommand::SaveProvider {
            provider,
            api_key: if key.is_empty() { None } else { Some(key) },
        })
    }

    fn render(&self, frame: &mut Frame, area: Rect) {
        let block = modal_block("Connect a model provider");
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let mut lines: Vec<Line<'static>> = Vec::new();

        match self.step {
            ConnectStep::Template => {
                lines.push(Line::from(Span::styled(
                    "Choose a provider to connect:",
                    Style::default().fg(Color::Gray),
                )));
                lines.push(Line::default());
                for (index, template) in PROVIDER_TEMPLATES.iter().enumerate() {
                    let selected = index == self.template;
                    lines.push(Line::from(vec![
                        Span::styled(
                            if selected { "› " } else { "  " },
                            Style::default().fg(Color::DarkGray),
                        ),
                        Span::styled(
                            template.label,
                            if selected {
                                Style::default()
                                    .fg(Color::Cyan)
                                    .add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                    ]));
                    if selected {
                        let detail = if template.base_url.is_empty() {
                            "enter a base URL and API key".to_owned()
                        } else if let Some(env) = template.api_key_env {
                            format!("{} · key from ${env} or entered here", template.base_url)
                        } else {
                            template.base_url.to_owned()
                        };
                        lines.push(Line::from(Span::styled(
                            format!("    {detail}"),
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                }
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "Enter choose · Esc cancel",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            ConnectStep::Id => {
                lines.push(Line::from(Span::styled(
                    format!("{} · provider id", self.label),
                    Style::default().fg(Color::Gray),
                )));
                lines.push(Line::default());
                lines.push(field_line("Id", &self.id, false, true));
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "Used in `.yvibe/config.json`. Enter continue · Esc back",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            ConnectStep::BaseUrl => {
                lines.push(Line::from(Span::styled(
                    format!("{} · {} endpoint", self.label, self.kind.label()),
                    Style::default().fg(Color::Gray),
                )));
                lines.push(Line::default());
                lines.push(field_line("Base URL", &self.base_url, false, true));
                lines.push(Line::default());
                lines.push(Line::from(Span::styled(
                    "The root URL without `/chat/completions`. Enter continue · Esc back",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            ConnectStep::ApiKey => {
                lines.push(Line::from(Span::styled(
                    format!("{} · API key", self.label),
                    Style::default().fg(Color::Gray),
                )));
                lines.push(Line::default());
                lines.push(field_line("Key", &self.api_key, true, true));
                lines.push(Line::default());
                let hint = match &self.api_key_env {
                    Some(env) => format!(
                        "Stored in the user config, never in the repo. Leave blank to use ${env}."
                    ),
                    None => "Stored in the user config, never in the repo.".to_owned(),
                };
                lines.push(Line::from(Span::styled(
                    hint,
                    Style::default().fg(Color::DarkGray),
                )));
                lines.push(Line::from(Span::styled(
                    "Enter save · Esc back",
                    Style::default().fg(Color::DarkGray),
                )));
            }
        }

        if let Some(error) = &self.error {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                error.clone(),
                Style::default().fg(Color::Red),
            )));
        }

        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapsField {
    Output,
    Context,
}

struct CapsOverlay {
    output: Input,
    context: Input,
    focus: CapsField,
    error: Option<String>,
}

impl CapsOverlay {
    fn new(caps: ModelCaps) -> Self {
        let mut output = Input::default();
        output.insert_str(&caps.max_output_tokens.to_string());
        let mut context = Input::default();
        context.insert_str(&caps.context_window.to_string());
        Self {
            output,
            context,
            focus: CapsField::Output,
            error: None,
        }
    }

    fn on_key(&mut self, key: KeyEvent) -> OverlayAction {
        match key.code {
            KeyCode::Esc => return OverlayAction::Close,
            KeyCode::Tab | KeyCode::Up | KeyCode::Down => {
                self.focus = match self.focus {
                    CapsField::Output => CapsField::Context,
                    CapsField::Context => CapsField::Output,
                };
                self.error = None;
                return OverlayAction::None;
            }
            KeyCode::Enter => return self.submit(),
            _ => {}
        }

        let input = match self.focus {
            CapsField::Output => &mut self.output,
            CapsField::Context => &mut self.context,
        };
        if edit_input(input, key) {
            self.error = None;
        }
        OverlayAction::None
    }

    fn submit(&mut self) -> OverlayAction {
        let max_output_tokens = match self.output.text().trim().parse::<u32>() {
            Ok(value) if value > 0 => value,
            _ => {
                self.error = Some("Output cap must be a positive integer.".to_owned());
                self.focus = CapsField::Output;
                return OverlayAction::None;
            }
        };
        let context_window = match self.context.text().trim().parse::<u32>() {
            Ok(value) if value > 0 => value,
            _ => {
                self.error = Some("Context cap must be a positive integer.".to_owned());
                self.focus = CapsField::Context;
                return OverlayAction::None;
            }
        };
        if max_output_tokens > context_window {
            self.error = Some(format!(
                "Output cap ({max_output_tokens}) cannot exceed the context cap ({context_window})."
            ));
            self.focus = CapsField::Output;
            return OverlayAction::None;
        }

        OverlayAction::SendClose(ChatCommand::SetCaps {
            max_output_tokens,
            context_window,
        })
    }

    fn render(&self, frame: &mut Frame, area: Rect) {
        let block = modal_block("Token caps");
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let mut lines: Vec<Line<'static>> = vec![
            Line::from(Span::styled(
                "Maximum tokens the model may generate per attempt (includes reasoning tokens), \
                 and the model context window.",
                Style::default().fg(Color::Gray),
            )),
            Line::default(),
            field_line(
                "Output cap",
                &self.output,
                false,
                self.focus == CapsField::Output,
            ),
            Line::default(),
            field_line(
                "Context cap",
                &self.context,
                false,
                self.focus == CapsField::Context,
            ),
            Line::default(),
            Line::from(Span::styled(
                "Tab switch · Enter save · Esc cancel · saved to .yvibe/config.json",
                Style::default().fg(Color::DarkGray),
            )),
        ];

        if let Some(error) = &self.error {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                error.clone(),
                Style::default().fg(Color::Red),
            )));
        }

        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
    }
}

fn edit_input(input: &mut Input, key: KeyEvent) -> bool {
    match key.code {
        KeyCode::Backspace => {
            input.backspace();
            true
        }
        KeyCode::Delete => {
            input.delete();
            true
        }
        KeyCode::Left => {
            input.left();
            true
        }
        KeyCode::Right => {
            input.right();
            true
        }
        KeyCode::Home => {
            input.home();
            true
        }
        KeyCode::End => {
            input.end();
            true
        }
        KeyCode::Char(character)
            if !key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            input.insert_char(character);
            true
        }
        _ => false,
    }
}

fn modal_block(title: &str) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::Cyan))
        .title(Span::styled(
            format!(" {title} "),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ))
}

fn role_tabs(active: ModelRole) -> Line<'static> {
    let mut spans = vec![Span::styled(
        "Role:  ",
        Style::default().fg(Color::DarkGray),
    )];
    for (index, role) in [ModelRole::Conductor, ModelRole::Manager, ModelRole::Worker]
        .iter()
        .enumerate()
    {
        if index > 0 {
            spans.push(Span::styled("   ", Style::default()));
        }
        let style = if *role == active {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        };
        spans.push(Span::styled(format!(" {} ", role.label()), style));
    }
    spans.push(Span::styled(
        "   Tab switches role",
        Style::default().fg(Color::DarkGray),
    ));
    Line::from(spans)
}

fn field_line(label: &str, input: &Input, masked: bool, focused: bool) -> Line<'static> {
    let mut text = String::new();
    for (index, character) in input.chars.iter().enumerate() {
        if index == input.cursor {
            text.push('▏');
        }
        text.push(if masked { '•' } else { *character });
    }
    if input.cursor >= input.chars.len() {
        text.push('▏');
    }

    Line::from(vec![
        Span::styled(
            format!("{label}: "),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            text,
            if focused {
                Style::default().fg(Color::Yellow)
            } else {
                Style::default()
            },
        ),
    ])
}

fn window_start(selected: usize, len: usize, height: usize) -> usize {
    if len <= height || selected < height {
        0
    } else {
        (selected + 1).saturating_sub(height).min(len - height)
    }
}

fn clip(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    let mut clipped: String = text.chars().take(width.saturating_sub(1)).collect();
    clipped.push('…');
    clipped
}

fn centered_rect(area: Rect, percent_x: u16, height: u16) -> Rect {
    let width = (area.width.saturating_mul(percent_x) / 100)
        .max(40)
        .min(area.width);
    let height = height.min(area.height);
    Rect {
        x: area.x + (area.width.saturating_sub(width)) / 2,
        y: area.y + (area.height.saturating_sub(height)) / 2,
        width,
        height,
    }
}

fn state_style(state: &str) -> Style {
    let colour = match state {
        "AWAITING_PLAN_APPROVAL" => Color::Yellow,
        "AWAITING_HUMAN" => Color::LightYellow,
        "REJECTED" => Color::Red,
        "PAUSED" | "COMPLETED" => Color::Green,
        "PLANNING" | "GATHERING_CONTEXT" => Color::Cyan,
        _ => Color::Gray,
    };
    Style::default().fg(colour).add_modifier(Modifier::BOLD)
}

fn short_session(session: &str) -> String {
    if session.chars().count() <= 20 {
        session.to_owned()
    } else {
        let mut short: String = session.chars().take(19).collect();
        short.push('…');
        short
    }
}

fn display_width(chars: &[char]) -> usize {
    chars
        .iter()
        .map(|character| character.width().unwrap_or(0))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_inserts_and_deletes_at_the_cursor() {
        let mut input = Input::default();
        input.insert_str("abc");
        input.left();
        input.insert_char('X');
        assert_eq!(input.take(), "abXc");
    }

    #[test]
    fn input_ignores_newlines_from_paste() {
        let mut input = Input::default();
        input.insert_str("one\ntwo");
        assert_eq!(input.take(), "one two");
    }

    #[test]
    fn session_ids_are_shortened_for_the_header() {
        assert_eq!(short_session("sess-short"), "sess-short");
        assert!(short_session("sess-0123456789abcdef").ends_with('…'));
    }

    fn default_config() -> ProjectConfig {
        ProjectConfig::default_for("flint-1.1:latest", "127.0.0.1:11434")
    }

    #[test]
    fn model_picker_appends_a_fallback_to_the_chain() {
        let mut overlay = ModelsOverlay::new(default_config());
        let action = overlay.add_model("openrouter", "vendor/model");
        assert!(matches!(
            action,
            OverlayAction::Send(ChatCommand::SetRoleModels { .. })
        ));
        assert_eq!(overlay.chain().len(), 2);
        assert_eq!(
            overlay.chain()[1],
            ModelRef::new("openrouter", "vendor/model")
        );
    }

    #[test]
    fn adding_the_same_model_twice_does_not_duplicate_it() {
        let mut overlay = ModelsOverlay::new(default_config());
        overlay.add_model("ollama-local", "flint-1.1:latest");
        assert_eq!(overlay.chain().len(), 1);
    }

    #[test]
    fn the_manager_chain_keeps_at_least_one_model() {
        let mut overlay = ModelsOverlay::new(default_config());
        overlay.selected = 0;
        let action = overlay.remove_selected();
        assert!(matches!(action, OverlayAction::None));
        assert_eq!(overlay.chain().len(), 1);
        assert!(overlay.status.as_ref().is_some_and(|(_, error)| *error));
    }

    #[test]
    fn promoting_a_fallback_moves_it_to_the_front() {
        let mut overlay = ModelsOverlay::new(default_config());
        overlay.add_model("ollama-local", "backup");
        overlay.selected = 1;
        let action = overlay.promote_selected();
        assert!(matches!(
            action,
            OverlayAction::Send(ChatCommand::SetRoleModels { .. })
        ));
        assert_eq!(overlay.chain()[0].model, "backup");
    }

    #[test]
    fn tab_switches_between_all_three_roles() {
        let mut overlay = ModelsOverlay::new(default_config());
        assert_eq!(overlay.role, ModelRole::Manager);
        overlay.on_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(overlay.role, ModelRole::Worker);
        overlay.on_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(overlay.role, ModelRole::Conductor);
        overlay.on_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(overlay.role, ModelRole::Manager);
    }

    #[test]
    fn connect_prefills_a_template_then_asks_for_a_key() {
        let mut overlay = ConnectOverlay::new();
        let index = PROVIDER_TEMPLATES
            .iter()
            .position(|template| template.id == "openrouter")
            .expect("openrouter template");
        overlay.choose_template(index);

        assert_eq!(overlay.id.text(), "openrouter");
        assert_eq!(overlay.base_url.text(), "https://openrouter.ai/api/v1");
        assert_eq!(overlay.step, ConnectStep::BaseUrl);

        overlay.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(overlay.step, ConnectStep::ApiKey);
    }

    #[test]
    fn slash_commands_filter_as_you_type() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = ChatApp::new(tx, default_config(), None);
        app.set_input("/c");
        let names: Vec<&str> = app
            .matching_commands()
            .iter()
            .map(|command| command.name)
            .collect();
        assert_eq!(names, vec!["/cap", "/connect", "/changes", "/compaction"]);

        app.set_input("/cap 8192");
        assert!(app.matching_commands().is_empty());
        app.set_input("hello");
        assert!(app.matching_commands().is_empty());
    }

    #[test]
    fn caps_overlay_validates_and_sends_caps() {
        let mut overlay = CapsOverlay::new(ModelCaps::default());
        overlay.output = Input::default();
        overlay.output.insert_str("16384");
        overlay.context = Input::default();
        overlay.context.insert_str("4096");
        assert!(matches!(overlay.submit(), OverlayAction::None));
        assert!(overlay.error.is_some());

        overlay.context = Input::default();
        overlay.context.insert_str("65536");
        assert!(matches!(
            overlay.submit(),
            OverlayAction::SendClose(ChatCommand::SetCaps {
                max_output_tokens: 16384,
                context_window: 65536,
            })
        ));
    }

    #[test]
    fn connect_rejects_a_url_without_a_scheme() {
        let mut overlay = ConnectOverlay::new();
        let index = PROVIDER_TEMPLATES
            .iter()
            .position(|template| template.id == "custom-openai")
            .expect("custom template");
        overlay.choose_template(index);
        for character in "my-provider".chars() {
            overlay.id.insert_char(character);
        }
        overlay.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        overlay.base_url = Input::default();
        for character in "example.com/v1".chars() {
            overlay.base_url.insert_char(character);
        }
        overlay.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        assert_eq!(overlay.step, ConnectStep::BaseUrl);
        assert!(overlay.error.is_some());
    }
}
