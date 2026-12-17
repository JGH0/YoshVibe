//! Deterministic verification command execution.
//!
//! The Conductor runs exactly one shell command for a step in the repository
//! root after applying the Worker's scoped changes. A step is never marked
//! complete unless that command exits with status 0.

use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct VerificationOptions {
    /// Maximum time the command may run before it is terminated.
    pub timeout: Duration,
    /// Number of trailing output bytes retained as evidence.
    pub max_output_bytes: usize,
}

impl Default for VerificationOptions {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(300),
            max_output_bytes: 4000,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VerificationOutcome {
    pub command: String,
    pub exit_code: i64,
    pub passed: bool,
    pub timed_out: bool,
    pub output_tail: String,
}

/// Run one deterministic verification command in `repo_root`.
pub fn run_verification(
    repo_root: &Path,
    command: &str,
    options: &VerificationOptions,
) -> Result<VerificationOutcome> {
    let command = command.trim();
    if command.is_empty() {
        return Err(Error::Verification(
            "verification command must not be empty".to_owned(),
        ));
    }
    if !repo_root.is_dir() {
        return Err(Error::Verification(format!(
            "repository root `{}` is not a directory",
            repo_root.display()
        )));
    }

    let mut process = shell_command(command, repo_root);
    process
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = process
        .spawn()
        .map_err(|error| Error::Verification(format!("could not start `{command}`: {error}")))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| Error::Verification("could not capture stdout".to_owned()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| Error::Verification("could not capture stderr".to_owned()))?;

    let stdout_reader = thread::spawn(move || read_all(stdout));
    let stderr_reader = thread::spawn(move || read_all(stderr));

    let started = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if started.elapsed() >= options.timeout {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().map_err(|error| {
                        Error::Verification(format!(
                            "could not wait for `{command}` after timeout: {error}"
                        ))
                    })?;
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(error) => {
                let _ = child.kill();
                return Err(Error::Verification(format!(
                    "could not wait for `{command}`: {error}"
                )));
            }
        }
    };

    let stdout = stdout_reader.join().unwrap_or_default();
    let stderr = stderr_reader.join().unwrap_or_default();

    let mut combined = String::new();
    if !stdout.is_empty() {
        combined.push_str(&String::from_utf8_lossy(&stdout));
    }
    if !stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&String::from_utf8_lossy(&stderr));
    }

    let exit_code = if timed_out {
        124
    } else {
        status.code().map(i64::from).unwrap_or(-1)
    };
    let passed = !timed_out && status.success();

    Ok(VerificationOutcome {
        command: command.to_owned(),
        exit_code,
        passed,
        timed_out,
        output_tail: tail(&combined, options.max_output_bytes),
    })
}

fn shell_command(command: &str, repo_root: &Path) -> Command {
    #[cfg(windows)]
    {
        let mut process = Command::new("cmd");
        process.arg("/C").arg(command).current_dir(repo_root);
        process
    }
    #[cfg(not(windows))]
    {
        let mut process = Command::new("sh");
        process.arg("-c").arg(command).current_dir(repo_root);
        process
    }
}

fn read_all(mut reader: impl std::io::Read) -> Vec<u8> {
    let mut bytes = Vec::new();
    let _ = reader.read_to_end(&mut bytes);
    bytes
}

fn tail(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    format!("…{}", &text[start..])
}
