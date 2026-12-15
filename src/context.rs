//! Chat session storage and management.
//!
//! Each chat session is stored as a separate file in `.yvibe/chats/`.
//! Sessions can be deleted individually without affecting others.
//! Compaction rewrites sessions to reduce token usage.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Error, Result};
use crate::ids::SessionId;
use crate::model::{ChatMessage, Role, TokenCount};
use serde::{Deserialize, Serialize};

const CHATS_DIR: &str = "chats";
const CHAT_SCHEMA_VERSION: u32 = 1;

/// A stored chat session.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatSession {
    pub schema_version: u32,
    pub id: SessionId,
    pub created_at: u64,
    pub updated_at: u64,
    pub title: String,
    pub project_root: String,
    pub messages: Vec<StoredMessage>,
    pub token_usage: TokenUsage,
    pub compacted_at: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredMessage {
    pub role: Role,
    pub content: String,
    pub timestamp: u64,
    pub tokens: Option<TokenCount>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenUsage {
    pub by_role: BTreeMap<Role, RoleTokenUsage>,
    pub total_input: u64,
    pub total_output: u64,
    pub total_cost_usd: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleTokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub call_count: u32,
}

impl ChatSession {
    /// Create a new chat session.
    pub fn new(id: SessionId, project_root: PathBuf, title: String) -> Self {
        let now = current_timestamp();
        Self {
            schema_version: CHAT_SCHEMA_VERSION,
            id,
            created_at: now,
            updated_at: now,
            title,
            project_root: project_root.display().to_string(),
            messages: Vec::new(),
            token_usage: TokenUsage::default(),
            compacted_at: None,
        }
    }

    /// Path to the chat file.
    pub fn path(project_root: &Path, id: &SessionId) -> PathBuf {
        project_root
            .join(".yvibe")
            .join(CHATS_DIR)
            .join(format!("{}.json", id.as_str()))
    }

    /// Load a chat session.
    pub fn load(project_root: &Path, id: &SessionId) -> Result<Option<Self>> {
        let path = Self::path(project_root, id);
        if !path.exists() {
            return Ok(None);
        }
        let data = fs::read(&path)?;
        let session: Self = serde_json::from_slice(&data).map_err(|e| Error::CorruptState {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        Ok(Some(session))
    }

    /// Save the chat session atomically.
    pub fn save(&self, project_root: &Path) -> Result<()> {
        let path = Self::path(project_root, &self.id);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let temp = path.with_extension("json.tmp");
        let data = serde_json::to_vec_pretty(self)?;
        fs::write(&temp, data)?;
        fs::rename(&temp, path)?;
        Ok(())
    }

    /// Delete a chat session.
    pub fn delete(project_root: &Path, id: &SessionId) -> Result<()> {
        let path = Self::path(project_root, id);
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    /// List all chat sessions in a project.
    pub fn list(project_root: &Path) -> Result<Vec<ChatSummary>> {
        let chats_dir = project_root.join(".yvibe").join(CHATS_DIR);
        if !chats_dir.exists() {
            return Ok(Vec::new());
        }
        let mut sessions = Vec::new();
        for entry in fs::read_dir(chats_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("json") {
                if let Ok(data) = fs::read(&path) {
                    if let Ok(session) = serde_json::from_slice::<ChatSession>(&data) {
                        sessions.push(ChatSummary::from(&session));
                    }
                }
            }
        }
        sessions.sort_by_key(|a| std::cmp::Reverse(a.updated_at));
        Ok(sessions)
    }

    /// Add a message and update token usage.
    pub fn add_message(&mut self, message: ChatMessage, tokens: Option<TokenCount>) {
        let tokens_clone = tokens.clone();
        self.messages.push(StoredMessage {
            role: message.role,
            content: message.content,
            timestamp: current_timestamp(),
            tokens,
        });
        self.updated_at = current_timestamp();
        if let Some(t) = tokens_clone {
            self.token_usage.add(t);
        }
    }

    /// Get the context window usage as a percentage.
    pub fn context_usage_percent(&self, window: u32) -> f32 {
        let total = self.token_usage.total_tokens();
        if window == 0 {
            0.0
        } else {
            (total as f32 / window as f32 * 100.0).min(100.0)
        }
    }

    /// Compact the session by summarizing older messages.
    ///
    /// Keeps the first N messages (system prompt, initial task) and the last M messages,
    /// replacing the middle with a summary.
    pub fn compact(&mut self, keep_first: usize, keep_last: usize, summary: String) {
        if self.messages.len() <= keep_first + keep_last {
            return;
        }
        let first: Vec<_> = self.messages.drain(..keep_first).collect();
        let last: Vec<_> = self
            .messages
            .drain(self.messages.len().saturating_sub(keep_last)..)
            .collect();

        let mut new_messages = first;
        new_messages.push(StoredMessage {
            role: Role::System,
            content: format!("[Compacted] {}", summary),
            timestamp: current_timestamp(),
            tokens: None,
        });
        new_messages.extend(last);
        self.messages = new_messages;
        self.compacted_at = Some(current_timestamp());
        self.updated_at = current_timestamp();
    }

    /// Total tokens in this session.
    pub fn total_tokens(&self) -> u64 {
        self.token_usage.total_tokens()
    }
}

impl TokenUsage {
    fn add(&mut self, count: TokenCount) {
        let entry = self.by_role.entry(count.role).or_default();
        entry.input_tokens += count.input as u64;
        entry.output_tokens += count.output as u64;
        entry.call_count += 1;
        self.total_input += count.input as u64;
        self.total_output += count.output as u64;
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_input + self.total_output
    }

    pub fn role_usage(&self, role: Role) -> Option<&RoleTokenUsage> {
        self.by_role.get(&role)
    }
}

impl RoleTokenUsage {
    pub fn add(&mut self, other: RoleTokenUsage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.call_count += other.call_count;
        self.cost_usd += other.cost_usd;
    }
}

/// Summary for listing chats.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatSummary {
    pub id: SessionId,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub message_count: usize,
    pub total_tokens: u64,
    pub compacted: bool,
}

impl From<&ChatSession> for ChatSummary {
    fn from(s: &ChatSession) -> Self {
        Self {
            id: s.id.clone(),
            title: s.title.clone(),
            created_at: s.created_at,
            updated_at: s.updated_at,
            message_count: s.messages.len(),
            total_tokens: s.total_tokens(),
            compacted: s.compacted_at.is_some(),
        }
    }
}

fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn chat_session_round_trip() {
        let dir = TempDir::new().unwrap();
        let id = SessionId::new();
        let mut session =
            ChatSession::new(id.clone(), dir.path().to_path_buf(), "Test Chat".to_owned());

        session.add_message(
            ChatMessage {
                role: Role::User,
                content: "Hello".to_owned(),
                tokens: None,
            },
            Some(TokenCount {
                input: 10,
                output: 0,
                role: Role::User,
            }),
        );
        session.add_message(
            ChatMessage {
                role: Role::Assistant,
                content: "Hi there!".to_owned(),
                tokens: None,
            },
            Some(TokenCount {
                input: 0,
                output: 5,
                role: Role::Assistant,
            }),
        );

        session.save(dir.path()).unwrap();

        let loaded = ChatSession::load(dir.path(), &id).unwrap().unwrap();
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.token_usage.total_input, 10);
        assert_eq!(loaded.token_usage.total_output, 5);
    }

    #[test]
    fn chat_session_compaction() {
        let dir = TempDir::new().unwrap();
        let id = SessionId::new();
        let mut session = ChatSession::new(id.clone(), dir.path().to_path_buf(), "Test".to_owned());

        for i in 0..20 {
            session.add_message(
                ChatMessage {
                    role: Role::User,
                    content: format!("Message {}", i),
                    tokens: None,
                },
                None,
            );
        }

        assert_eq!(session.messages.len(), 20);
        session.compact(2, 3, "Summary of middle messages".to_owned());
        assert_eq!(session.messages.len(), 6); // 2 + 1 summary + 3
        assert!(session.compacted_at.is_some());
    }

    #[test]
    fn delete_chat_session() {
        let dir = TempDir::new().unwrap();
        let id = SessionId::new();
        let session = ChatSession::new(id.clone(), dir.path().to_path_buf(), "Test".to_owned());
        session.save(dir.path()).unwrap();

        ChatSession::delete(dir.path(), &id).unwrap();
        assert!(ChatSession::load(dir.path(), &id).unwrap().is_none());
    }

    #[test]
    fn list_chat_sessions() {
        let dir = TempDir::new().unwrap();
        for i in 0..3 {
            let id = SessionId::new();
            let mut session =
                ChatSession::new(id.clone(), dir.path().to_path_buf(), format!("Chat {}", i));
            session.add_message(
                ChatMessage {
                    role: Role::User,
                    content: "x".to_owned(),
                    tokens: None,
                },
                None,
            );
            session.save(dir.path()).unwrap();
        }

        let list = ChatSession::list(dir.path()).unwrap();
        assert_eq!(list.len(), 3);
        assert!(list[0].updated_at >= list[1].updated_at);
    }
}
