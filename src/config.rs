//! Conductor-side context package generation.
//!
//! The Conductor is the sole context owner. For Phase 2 it builds a bounded,
//! deterministic package for the Manager:
//!
//! - a filtered repository file tree,
//! - explicitly requested files,
//! - files named in the task text,
//! - common project manifests,
//! - a small set of standing constraints.
//!
//! Symlinks are never followed and every selected path must resolve inside the
//! repository root.

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::model::{ContextItem, ContextItemKind};

const SKIP_DIRS: &[&str] = &[
    ".git",
    ".yvibe",
    "target",
    "node_modules",
    "vendor",
    "dist",
    "build",
    ".venv",
    "venv",
    "__pycache__",
    ".idea",
    ".vscode",
    ".next",
    ".cache",
];

const MANIFESTS: &[&str] = &[
    "Cargo.toml",
    "README.md",
    "README",
    "pyproject.toml",
    "package.json",
    "go.mod",
    "Makefile",
    "justfile",
    "build.rs",
    "rust-toolchain.toml",
];

const MAX_TREE_DEPTH: usize = 12;

#[derive(Clone, Debug)]
pub struct ContextOptions {
    /// Maximum entries listed in the repository tree.
    pub max_tree_entries: usize,
    /// Maximum number of file contents included.
    pub max_files: usize,
    /// Maximum bytes read from one file (longer files are truncated).
    pub max_file_bytes: usize,
    /// Maximum total bytes of file content included.
    pub max_total_bytes: usize,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            max_tree_entries: 200,
            max_files: 12,
            max_file_bytes: 16 * 1024,
            max_total_bytes: 64 * 1024,
        }
    }
}

/// The bounded package sent to the Manager as part of a `PlanRequest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextPackage {
    pub items: Vec<ContextItem>,
    pub constraints: Vec<String>,
}

/// Size summary for one context package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextPackageSize {
    pub item_count: usize,
    pub bytes: usize,
    pub estimated_tokens: u64,
}

impl ContextPackage {
    /// Measure the package content plus constraints in bytes and estimated tokens.
    pub fn size(&self) -> ContextPackageSize {
        let bytes = self
            .items
            .iter()
            .map(|item| item.content.len())
            .sum::<usize>()
            + self
                .constraints
                .iter()
                .map(|constraint| constraint.len())
                .sum::<usize>();
        ContextPackageSize {
            item_count: self.items.len(),
            bytes,
            estimated_tokens: crate::usage::estimate_tokens(bytes),
        }
    }
}

/// Estimate the token size of a naive full-repository text dump.
///
/// The measurement skips the same ignored directories as context packaging,
/// never follows symlinks, and ignores binary files. It exists so sessions can
/// compare curated context packages against an uncurated baseline.
pub fn estimate_repository_tokens(repo_root: &Path) -> Result<u64> {
    let bytes = repository_baseline_bytes(repo_root)?;
    Ok(crate::usage::estimate_tokens(
        usize::try_from(bytes).unwrap_or(usize::MAX),
    ))
}

fn repository_baseline_bytes(repo_root: &Path) -> Result<u64> {
    let root = fs::canonicalize(repo_root).map_err(|error| {
        Error::Invalid(format!(
            "cannot read repository root `{}` for baseline measurement: {error}",
            repo_root.display()
        ))
    })?;
    if !root.is_dir() {
        return Err(Error::Invalid(format!(
            "repository root `{}` is not a directory",
            root.display()
        )));
    }
    walk_baseline_bytes(&root, 0)
}

fn walk_baseline_bytes(directory: &Path, depth: usize) -> Result<u64> {
    if depth > MAX_TREE_DEPTH {
        return Ok(0);
    }
    let mut total = 0u64;
    let mut children = Vec::new();
    for child in fs::read_dir(directory)? {
        children.push(child?);
    }
    children.sort_by_key(|entry| entry.file_name());
    for entry in children {
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            let name = entry.file_name();
            if SKIP_DIRS.contains(&name.to_string_lossy().as_ref()) {
                continue;
            }
            total = total.saturating_add(walk_baseline_bytes(&path, depth + 1)?);
        } else if file_type.is_file() {
            let file = fs::File::open(&path)?;
            let mut probe = Vec::new();
            file.take(8192).read_to_end(&mut probe)?;
            if probe.contains(&0) {
                continue;
            }
            let length = entry.metadata()?.len();
            total = total.saturating_add(length);
        }
    }
    Ok(total)
}

/// Build a context package for `goal` from `repo_root`.
///
/// Relative `explicit` paths are resolved against `repo_root`. A path that
/// escapes the repository (including through a symlink) is rejected.
pub fn build_context(
    repo_root: &Path,
    goal: &str,
    explicit: &[PathBuf],
    options: &ContextOptions,
) -> Result<ContextPackage> {
    let root = fs::canonicalize(repo_root).map_err(|error| {
        Error::Invalid(format!(
            "cannot read repository root `{}`: {error}",
            repo_root.display()
        ))
    })?;
    if !root.is_dir() {
        return Err(Error::Invalid(format!(
            "repository root `{}` is not a directory",
            root.display()
        )));
    }

    let tree = collect_tree(&root, options.max_tree_entries)?;
    let mut items = vec![ContextItem {
        kind: ContextItemKind::Text,
        reference: None,
        label: "Repository file tree".to_owned(),
        content: tree.content.clone(),
    }];
    let mut budget = tree.content.len();

    let mut selected: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for path in explicit {
        let canonical = resolve_within(&root, path)?;
        if seen.insert(canonical.clone()) {
            selected.push(canonical);
        }
    }

    for token in path_like_tokens(goal) {
        let candidate = root.join(&token);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(canonical) = fs::canonicalize(&candidate) {
            if canonical.starts_with(&root) && seen.insert(canonical.clone()) {
                selected.push(canonical);
            }
        }
    }

    for manifest in MANIFESTS {
        let candidate = root.join(manifest);
        if candidate.is_file() {
            if let Ok(canonical) = fs::canonicalize(&candidate) {
                if canonical.starts_with(&root) && seen.insert(canonical.clone()) {
                    selected.push(canonical);
                }
            }
        }
    }

    let mut notes: Vec<String> = Vec::new();
    let mut included_files = 0usize;

    for path in selected {
        let relative = path
            .strip_prefix(&root)
            .map(|rel| rel.display().to_string())
            .unwrap_or_else(|_| path.display().to_string());

        if included_files >= options.max_files {
            notes.push(format!(
                "Skipped `{relative}`: max_files ({}) reached.",
                options.max_files
            ));
            continue;
        }

        let Some((mut content, truncated)) = read_text_file(&path, options.max_file_bytes)? else {
            notes.push(format!("Skipped `{relative}`: not a text file."));
            continue;
        };

        if budget + content.len() > options.max_total_bytes {
            notes.push(format!(
                "Skipped `{relative}`: max_total_bytes ({}) reached.",
                options.max_total_bytes
            ));
            continue;
        }

        if truncated {
            notes.push(format!(
                "`{relative}` was truncated to {} bytes.",
                options.max_file_bytes
            ));
        }

        budget += content.len();
        included_files += 1;
        // Keep the exact file content plus truncation marker (if any).
        items.push(ContextItem {
            kind: ContextItemKind::File,
            reference: Some(relative.clone()),
            label: relative,
            content: std::mem::take(&mut content),
        });
    }

    if !notes.is_empty() {
        items.push(ContextItem {
            kind: ContextItemKind::Text,
            reference: None,
            label: "Context notes".to_owned(),
            content: notes.join("\n"),
        });
    }

    let constraints = vec![
        format!("Repository root: {}", root.display()),
        "The Manager has no tools or repository access; use only the supplied context.".to_owned(),
        "Keep Worker steps narrow and sequential; do not plan parallel Workers.".to_owned(),
    ];

    Ok(ContextPackage { items, constraints })
}

fn resolve_within(root: &Path, path: &Path) -> Result<PathBuf> {
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };

    let canonical = fs::canonicalize(&candidate).map_err(|error| {
        Error::Invalid(format!(
            "context path `{}` cannot be read: {error}",
            path.display()
        ))
    })?;

    if !canonical.starts_with(root) {
        return Err(Error::Invalid(format!(
            "context path `{}` escapes the repository root",
            path.display()
        )));
    }
    if !canonical.is_file() {
        return Err(Error::Invalid(format!(
            "context path `{}` is not a file",
            path.display()
        )));
    }

    Ok(canonical)
}

/// Extract whitespace-separated tokens that look like paths and resolve them
/// against the repository root later. Used for phrases such as
/// "update `src/model.rs`".
fn path_like_tokens(goal: &str) -> Vec<String> {
    goal.split_whitespace()
        .filter_map(|token| {
            let token = token.trim_matches(|c: char| {
                matches!(
                    c,
                    '`' | '\'' | '"' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}'
                )
            });
            if token.is_empty() || token.len() > 200 {
                return None;
            }
            if !token.contains('/') && !token.contains('.') {
                return None;
            }
            Some(token.to_owned())
        })
        .collect()
}

struct Tree {
    content: String,
}

fn collect_tree(root: &Path, max_entries: usize) -> Result<Tree> {
    let mut entries = Vec::new();
    let mut truncated = false;
    walk_tree(root, root, &mut entries, max_entries, 0, &mut truncated)?;
    let mut content = entries.join("\n");
    if truncated {
        if !content.is_empty() {
            content.push('\n');
        }
        content.push_str("... [tree truncated]");
    }
    Ok(Tree { content })
}

fn walk_tree(
    directory: &Path,
    root: &Path,
    entries: &mut Vec<String>,
    max_entries: usize,
    depth: usize,
    truncated: &mut bool,
) -> Result<()> {
    if depth > MAX_TREE_DEPTH {
        return Ok(());
    }

    let mut children = Vec::new();
    for child in fs::read_dir(directory)? {
        children.push(child?);
    }
    children.sort_by_key(|entry| entry.file_name());

    for entry in children {
        if entries.len() >= max_entries {
            *truncated = true;
            return Ok(());
        }

        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }

        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();

        if file_type.is_dir() {
            if SKIP_DIRS.contains(&name.as_ref()) {
                continue;
            }
            let relative = relative_display(&path, root);
            entries.push(format!("{relative}/"));
            walk_tree(&path, root, entries, max_entries, depth + 1, truncated)?;
        } else if file_type.is_file() {
            entries.push(relative_display(&path, root));
        }
    }

    Ok(())
}

fn relative_display(path: &Path, root: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn read_text_file(path: &Path, max_bytes: usize) -> Result<Option<(String, bool)>> {
    let file = fs::File::open(path)?;
    let probe_len = max_bytes.saturating_add(1);
    let mut buffer = Vec::new();
    file.take(probe_len as u64).read_to_end(&mut buffer)?;

    let truncated = buffer.len() > max_bytes;
    if truncated {
        buffer.truncate(max_bytes);
    }

    // A NUL byte in the prefix is a reliable binary signal.
    if buffer.iter().take(8192).any(|byte| *byte == 0) {
        return Ok(None);
    }

    let text = match String::from_utf8(buffer) {
        Ok(text) => text,
        Err(error) if truncated => String::from_utf8_lossy(error.as_bytes()).into_owned(),
        Err(_) => return Ok(None),
    };

    let mut content = text;
    if truncated {
        content.push_str("\n... [truncated]");
    }

    Ok(Some((content, truncated)))
}
