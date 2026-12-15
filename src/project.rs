//! Project-local `.yvibe/` layout.
//!
//! Per `docs/DECISIONS.md`, sessions and cache are local and ignored by git,
//! while config and skills are shareable. Phase 1 only needs the session layout.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::ids::SessionId;

const GITIGNORE: &str = "\
# YoshVibe local state
sessions/
cache/
";

/// Paths inside one project root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectPaths {
    root: PathBuf,
}

impl ProjectPaths {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn yvibe_dir(&self) -> PathBuf {
        self.root.join(".yvibe")
    }

    pub fn config_path(&self) -> PathBuf {
        self.yvibe_dir().join("config.json")
    }

    pub fn sessions_dir(&self) -> PathBuf {
        self.yvibe_dir().join("sessions")
    }

    pub fn session_dir(&self, session_id: &SessionId) -> PathBuf {
        self.sessions_dir().join(session_id.as_str())
    }

    pub fn state_path(&self, session_id: &SessionId) -> PathBuf {
        self.session_dir(session_id).join("state.json")
    }

    pub fn log_path(&self, session_id: &SessionId) -> PathBuf {
        self.session_dir(session_id).join("log.jsonl")
    }

    pub fn summary_path(&self, session_id: &SessionId) -> PathBuf {
        self.session_dir(session_id).join("summary.md")
    }

    /// Create `.yvibe/sessions/` and the local `.gitignore` if absent.
    ///
    /// An existing `.gitignore` is never overwritten; merging user edits is left
    /// to a later phase.
    pub fn ensure_layout(&self) -> Result<()> {
        fs::create_dir_all(self.sessions_dir())?;

        let gitignore = self.yvibe_dir().join(".gitignore");
        if !gitignore.exists() {
            fs::write(gitignore, GITIGNORE)?;
        }

        Ok(())
    }
}
