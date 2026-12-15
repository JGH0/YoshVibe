//! Append-only JSONL session event log.
//!
//! The log is the authoritative history. There is deliberately no update or
//! delete API: derived state may be rewritten, history may not.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::contract::Contract;
use crate::error::{Error, Result};
use crate::model::SessionEvent;

#[derive(Clone, Debug)]
pub struct EventLog {
    path: PathBuf,
}

impl EventLog {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Create the log file (and parent directory) if it does not exist.
    pub fn ensure_exists(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        Ok(())
    }

    /// Validate and append one event as a single line.
    ///
    /// The file is opened with `O_APPEND`, so concurrent writers cannot
    /// overwrite earlier entries.
    pub fn append(&self, event: &SessionEvent) -> Result<()> {
        event.validate()?;

        let mut line = serde_json::to_vec(event)?;
        line.push(b'\n');

        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        file.write_all(&line)?;
        file.flush()?;
        Ok(())
    }

    /// Read and validate every event. A missing log is an empty log.
    pub fn read_all(&self) -> Result<Vec<SessionEvent>> {
        let contents = match fs::read_to_string(&self.path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };

        let mut events = Vec::new();
        for (index, line) in contents.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let line_number = index + 1;
            let event: SessionEvent =
                serde_json::from_str(line).map_err(|error| Error::CorruptLog {
                    path: self.path.display().to_string(),
                    line: line_number,
                    message: error.to_string(),
                })?;
            event.validate().map_err(|error| Error::CorruptLog {
                path: self.path.display().to_string(),
                line: line_number,
                message: error.to_string(),
            })?;
            events.push(event);
        }
        Ok(events)
    }

    pub fn len(&self) -> Result<usize> {
        Ok(self.read_all()?.len())
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.read_all()?.is_empty())
    }
}
