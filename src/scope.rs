//! Edit-scope enforcement and safe application of Worker file changes.
//!
//! Scope patterns are repository-relative globs. `*` matches within one path
//! segment, `**` matches across segments, and a trailing `/` is treated as
//! `<dir>/**`. A deny pattern always overrides an allow pattern. All changes
//! are validated before any file is touched, and symlink escapes are rejected.

use std::collections::HashSet;
use std::fs;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};

use serde::Serialize;

use crate::error::{Error, Result};
use crate::model::{EditScope, FileChange};

const MAX_CHANGE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeAction {
    Created,
    Updated,
    Deleted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AppliedChange {
    pub path: String,
    pub action: ChangeAction,
    pub bytes_written: usize,
}

/// Normalise a repository-relative path to `/` separators, rejecting escapes.
pub fn normalize_relative_path(path: &str) -> Result<String> {
    let path = path.trim();
    if path.is_empty() {
        return Err(Error::Invalid("change path must not be blank".to_owned()));
    }
    let candidate = Path::new(path);
    if candidate.is_absolute()
        || candidate
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(Error::Invalid(format!(
            "change path `{path}` escapes the repository root"
        )));
    }
    let normalised = path.replace('\\', "/");
    let mut parts = Vec::new();
    for part in normalised.split('/') {
        match part {
            "" | "." => continue,
            ".." => {
                return Err(Error::Invalid(format!(
                    "change path `{path}` escapes the repository root"
                )));
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        return Err(Error::Invalid(format!(
            "change path `{path}` does not name a file"
        )));
    }
    Ok(parts.join("/"))
}

/// Whether `path` matches one repository-relative glob pattern.
pub fn glob_matches(path: &str, pattern: &str) -> bool {
    let pattern = pattern.trim();
    if pattern.is_empty() {
        return false;
    }
    let mut normalised_pattern = pattern.replace('\\', "/");
    if normalised_pattern.ends_with('/') {
        normalised_pattern.push_str("**");
    }
    let path_chars: Vec<char> = path.chars().collect();
    let pattern_chars: Vec<char> = normalised_pattern.chars().collect();
    let mut failed = HashSet::new();
    glob_impl(&pattern_chars, 0, &path_chars, 0, &mut failed)
}

fn glob_impl(
    pattern: &[char],
    pi: usize,
    path: &[char],
    si: usize,
    failed: &mut HashSet<(usize, usize)>,
) -> bool {
    let key = (pi, si);
    if failed.contains(&key) {
        return false;
    }
    if pi == pattern.len() {
        return si == path.len();
    }
    let result = match pattern[pi] {
        '*' => {
            if pi + 1 < pattern.len() && pattern[pi + 1] == '*' {
                let mut next = pi + 2;
                while next < pattern.len() && pattern[next] == '*' {
                    next += 1;
                }
                // `**/` may match zero path segments.
                if next < pattern.len()
                    && pattern[next] == '/'
                    && glob_impl(pattern, next + 1, path, si, failed)
                {
                    true
                } else {
                    let mut matched = false;
                    for end in si..=path.len() {
                        if glob_impl(pattern, next, path, end, failed) {
                            matched = true;
                            break;
                        }
                    }
                    matched
                }
            } else {
                let mut matched = false;
                // `*` matches zero or more characters other than `/`.
                let mut end = si;
                loop {
                    if glob_impl(pattern, pi + 1, path, end, failed) {
                        matched = true;
                        break;
                    }
                    if end == path.len() || path[end] == '/' {
                        break;
                    }
                    end += 1;
                }
                matched
            }
        }
        '?' => {
            si < path.len() && path[si] != '/' && glob_impl(pattern, pi + 1, path, si + 1, failed)
        }
        character => {
            si < path.len()
                && path[si] == character
                && glob_impl(pattern, pi + 1, path, si + 1, failed)
        }
    };
    if !result {
        failed.insert(key);
    }
    result
}

fn pattern_matches_path(path: &str, pattern: &str) -> bool {
    if glob_matches(path, pattern) {
        return true;
    }
    let trimmed = pattern.trim().replace('\\', "/");
    let trimmed = trimmed.trim_end_matches('/');
    // A plain directory entry (for example `src`) also covers its descendants.
    if !trimmed.is_empty()
        && !trimmed.contains(['*', '?'])
        && path.starts_with(trimmed)
        && path.as_bytes().get(trimmed.len()) == Some(&b'/')
    {
        return true;
    }
    false
}

/// Whether one normalised repository-relative path is inside the edit scope.
pub fn is_path_allowed(scope: &EditScope, path: &str) -> bool {
    let allowed = scope
        .allow_edit
        .iter()
        .any(|pattern| pattern_matches_path(path, pattern));
    if !allowed {
        return false;
    }
    !scope
        .deny_edit
        .iter()
        .any(|pattern| pattern_matches_path(path, pattern))
}

/// One per-change scope enforcement decision for audit output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ScopeCheck {
    pub path: String,
    pub allowed: bool,
    pub reason: String,
}

/// Evaluate every requested change against the approved edit scope without
/// touching the filesystem. Used to emit complete scope-enforcement audit data
/// even when a later change is rejected.
pub fn audit_scope(scope: &EditScope, changes: &[FileChange]) -> Vec<ScopeCheck> {
    changes
        .iter()
        .map(|change| match normalize_relative_path(&change.path) {
            Err(error) => ScopeCheck {
                path: change.path.clone(),
                allowed: false,
                reason: error.to_string(),
            },
            Ok(path) => {
                let allowed_match = scope
                    .allow_edit
                    .iter()
                    .any(|pattern| pattern_matches_path(&path, pattern));
                let denied_match = scope
                    .deny_edit
                    .iter()
                    .any(|pattern| pattern_matches_path(&path, pattern));
                if !allowed_match {
                    ScopeCheck {
                        path,
                        allowed: false,
                        reason: "outside allow_edit scope".to_owned(),
                    }
                } else if denied_match {
                    ScopeCheck {
                        path,
                        allowed: false,
                        reason: "matches deny_edit scope".to_owned(),
                    }
                } else {
                    ScopeCheck {
                        path,
                        allowed: true,
                        reason: "within approved edit scope".to_owned(),
                    }
                }
            }
        })
        .collect()
}

/// Validate that every change is inside scope. Does not touch the filesystem.
pub fn validate_changes(scope: &EditScope, changes: &[FileChange]) -> Result<()> {
    for change in changes {
        let path = normalize_relative_path(&change.path)?;
        if !is_path_allowed(scope, &path) {
            return Err(Error::Invalid(format!(
                "edit to `{path}` is outside the approved edit scope"
            )));
        }
        if let Some(content) = &change.content {
            if content.len() > MAX_CHANGE_BYTES {
                return Err(Error::Invalid(format!(
                    "change to `{path}` is {} bytes, exceeding the {}-byte limit",
                    content.len(),
                    MAX_CHANGE_BYTES
                )));
            }
        }
    }
    Ok(())
}

/// Validate all changes against scope, then apply them safely under `repo_root`.
///
/// If validation fails, no file is modified.
pub fn apply_changes(
    repo_root: &Path,
    scope: &EditScope,
    changes: &[FileChange],
) -> Result<Vec<AppliedChange>> {
    validate_changes(scope, changes)?;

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

    // Pre-compute safe relative paths and validate every target before writing.
    let mut targets = Vec::new();
    let mut seen = HashSet::new();
    for change in changes {
        let relative = normalize_relative_path(&change.path)?;
        if !seen.insert(relative.clone()) {
            return Err(Error::Invalid(format!(
                "duplicate change path `{relative}`"
            )));
        }
        let target = prepare_target(&root, &relative, change.content.is_some())?;
        targets.push((relative, target, change.content.clone()));
    }

    let mut applied = Vec::new();
    for (index, (relative, target, content)) in targets.into_iter().enumerate() {
        match content {
            Some(content) => {
                let existed = target.exists();
                let parent = target
                    .parent()
                    .ok_or_else(|| Error::Invalid(format!("`{relative}` has no parent")))?;
                let temporary = parent.join(format!(".yvibe-tmp-{}-{index}", std::process::id()));
                {
                    let mut file = fs::File::create(&temporary)?;
                    file.write_all(content.as_bytes())?;
                    file.sync_all()?;
                }
                fs::rename(&temporary, &target)?;
                applied.push(AppliedChange {
                    path: relative,
                    action: if existed {
                        ChangeAction::Updated
                    } else {
                        ChangeAction::Created
                    },
                    bytes_written: content.len(),
                });
            }
            None => {
                match fs::symlink_metadata(&target) {
                    Ok(metadata) => {
                        if metadata.file_type().is_symlink() || metadata.is_dir() {
                            return Err(Error::Invalid(format!(
                                "refusing to delete non-regular file `{relative}`"
                            )));
                        }
                        fs::remove_file(&target)?;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
                applied.push(AppliedChange {
                    path: relative,
                    action: ChangeAction::Deleted,
                    bytes_written: 0,
                });
            }
        }
    }

    Ok(applied)
}

fn prepare_target(root: &Path, relative: &str, for_write: bool) -> Result<PathBuf> {
    let components: Vec<&str> = relative.split('/').collect();
    let (file_name, parents) = components
        .split_last()
        .ok_or_else(|| Error::Invalid(format!("invalid change path `{relative}`")))?;

    let mut directory = root.to_path_buf();
    for parent in parents {
        directory.push(parent);
        match fs::symlink_metadata(&directory) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(Error::Invalid(format!(
                        "change path `{relative}` traverses a symlink"
                    )));
                }
                if !metadata.is_dir() {
                    return Err(Error::Invalid(format!(
                        "change path `{relative}` has a non-directory parent `{parent}`"
                    )));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if !for_write {
                    return Ok(root.join(relative));
                }
                fs::create_dir(&directory)?;
            }
            Err(error) => return Err(error.into()),
        }
    }

    let canonical_parent = fs::canonicalize(&directory).map_err(|error| {
        Error::Invalid(format!("cannot resolve parent of `{relative}`: {error}"))
    })?;
    if !canonical_parent.starts_with(root) {
        return Err(Error::Invalid(format!(
            "change path `{relative}` escapes the repository root"
        )));
    }

    let target = directory.join(file_name);
    match fs::symlink_metadata(&target) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(Error::Invalid(format!(
                    "change path `{relative}` is a symlink"
                )));
            }
            if metadata.is_dir() {
                return Err(Error::Invalid(format!(
                    "change path `{relative}` is a directory"
                )));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(target)
}
