//! Literal context materialisation for Worker dispatches.
//!
//! The Conductor resolves a plan step's `ContextRef` values against the
//! repository and session history and hands the Worker only the resulting
//! literal contents. Workers have no repository browsing tools. Every path is
//! resolved inside the repository root; symlinks and traversal escapes are
//! rejected before dispatch.

use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::model::{ContextRef, DispatchContext, DispatchContextKind, SessionEvent};

const MAX_CONTEXT_BYTES_PER_ITEM: usize = 256 * 1024;

/// Resolve and materialise every reference into literal dispatch context.
pub fn materialize_context(
    repo_root: &Path,
    refs: &[ContextRef],
    events: &[SessionEvent],
) -> Result<Vec<DispatchContext>> {
    let root = canonical_root(repo_root)?;
    let mut items = Vec::with_capacity(refs.len());
    for reference in refs {
        items.push(materialize_one(&root, reference, events)?);
    }
    Ok(items)
}

/// Stable hash identifying the exact resolved context sent to a Worker.
pub fn context_hash(items: &[DispatchContext]) -> Result<String> {
    #[derive(Serialize)]
    struct Content<'a> {
        kind: DispatchContextKind,
        #[serde(rename = "ref")]
        reference: &'a Option<String>,
        path: &'a Option<String>,
        name: &'a Option<String>,
        lines: &'a Option<Vec<u32>>,
        content: &'a str,
    }

    let content: Vec<Content<'_>> = items
        .iter()
        .map(|item| Content {
            kind: item.kind,
            reference: &item.reference,
            path: &item.path,
            name: &item.name,
            lines: &item.lines,
            content: &item.content,
        })
        .collect();
    let bytes = serde_json::to_vec(&content)?;
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(format!("sha256:{hex}"))
}

fn materialize_one(
    root: &Path,
    reference: &ContextRef,
    events: &[SessionEvent],
) -> Result<DispatchContext> {
    match reference {
        ContextRef::File { path, lines } => {
            let resolved = resolve_file(root, path)?;
            let source = read_text(&resolved)?;
            let all_lines: Vec<&str> = source.lines().collect();
            let (content, line_range) = match lines {
                Some([start, end]) => {
                    let start = *start as usize;
                    let end = *end as usize;
                    if start == 0 || end == 0 || start > end {
                        return Err(Error::Invalid(format!(
                            "invalid line range {start}-{end} for `{path}`"
                        )));
                    }
                    if end > all_lines.len() {
                        return Err(Error::Invalid(format!(
                            "line range {start}-{end} exceeds `{path}` ({} line(s))",
                            all_lines.len()
                        )));
                    }
                    let slice = &all_lines[start - 1..end];
                    (join_lines(slice), Some(vec![start as u32, end as u32]))
                }
                None => (join_lines(&all_lines), None),
            };
            ensure_budget(path, &content)?;
            Ok(DispatchContext {
                kind: DispatchContextKind::File,
                reference: None,
                path: Some(path.clone()),
                name: None,
                lines: line_range,
                content,
            })
        }
        ContextRef::Symbol { path, name } => {
            let resolved = resolve_file(root, path)?;
            let source = read_text(&resolved)?;
            let (content, start, end) = extract_symbol(&source, name).ok_or_else(|| {
                Error::Invalid(format!("symbol `{name}` was not found in `{path}`"))
            })?;
            ensure_budget(path, &content)?;
            Ok(DispatchContext {
                kind: DispatchContextKind::Symbol,
                reference: Some(format!("{path}#{name}")),
                path: Some(path.clone()),
                name: Some(name.clone()),
                lines: Some(vec![start, end]),
                content,
            })
        }
        ContextRef::Note { text } => Ok(DispatchContext {
            kind: DispatchContextKind::Note,
            reference: None,
            path: None,
            name: None,
            lines: None,
            content: text.clone(),
        }),
        ContextRef::Artifact { reference } => {
            let event = events
                .iter()
                .find(|event| event.event_id.as_str() == reference.as_str())
                .ok_or_else(|| {
                    Error::Invalid(format!(
                        "artifact reference `{reference}` was not found in the session history"
                    ))
                })?;
            let content = serde_json::to_string_pretty(&event)?;
            ensure_budget(reference, &content)?;
            Ok(DispatchContext {
                kind: DispatchContextKind::Artifact,
                reference: Some(reference.clone()),
                path: None,
                name: None,
                lines: None,
                content,
            })
        }
    }
}

fn canonical_root(repo_root: &Path) -> Result<PathBuf> {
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
    Ok(root)
}

fn resolve_file(root: &Path, path: &str) -> Result<PathBuf> {
    let candidate = Path::new(path);
    if candidate.is_absolute()
        || candidate
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(Error::Invalid(format!(
            "context path `{path}` escapes the repository root"
        )));
    }
    let joined = root.join(candidate);
    let canonical = fs::canonicalize(&joined).map_err(|error| {
        Error::Invalid(format!("context path `{path}` cannot be read: {error}"))
    })?;
    if !canonical.starts_with(root) {
        return Err(Error::Invalid(format!(
            "context path `{path}` escapes the repository root"
        )));
    }
    if !canonical.is_file() {
        return Err(Error::Invalid(format!(
            "context path `{path}` is not a file"
        )));
    }
    Ok(canonical)
}

fn read_text(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    if bytes.iter().take(8192).any(|byte| *byte == 0) {
        return Err(Error::Invalid(format!(
            "context file `{}` is not a text file",
            path.display()
        )));
    }
    String::from_utf8(bytes).map_err(|_| {
        Error::Invalid(format!(
            "context file `{}` is not valid UTF-8",
            path.display()
        ))
    })
}

fn join_lines(lines: &[&str]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut content = lines.join("\n");
    content.push('\n');
    content
}

fn ensure_budget(label: &str, content: &str) -> Result<()> {
    if content.len() > MAX_CONTEXT_BYTES_PER_ITEM {
        return Err(Error::Invalid(format!(
            "materialised context `{label}` is {} bytes, exceeding the {}-byte item limit",
            content.len(),
            MAX_CONTEXT_BYTES_PER_ITEM
        )));
    }
    Ok(())
}

/// Extract a simple symbol block from common source languages.
///
/// Returns `(content, start_line, end_line)` with 1-based inclusive lines.
/// The extractor is intentionally conservative: it finds a declaration-like
/// line mentioning `name`, then captures a brace-balanced block or (for
/// Python-style definitions) an indented block.
fn extract_symbol(source: &str, name: &str) -> Option<(String, u32, u32)> {
    let lines: Vec<&str> = source.lines().collect();
    let declaration_keywords = [
        "fn",
        "def",
        "class",
        "struct",
        "enum",
        "trait",
        "interface",
        "type",
        "const",
        "static",
        "function",
        "let",
        "mod",
        "impl",
        "pub",
        "export",
        "async",
        "void",
    ];

    let start = lines.iter().position(|line| {
        contains_identifier(line, name)
            && declaration_keywords.iter().any(|keyword| {
                line.split_whitespace()
                    .any(|token| token.trim_start_matches("pub(") == *keyword)
                    || line.contains(&format!("{keyword} "))
            })
    })?;

    let declaration = lines[start];
    let is_python_style = (declaration.contains("def ") || declaration.contains("class "))
        && !declaration.contains('{');

    let end = if is_python_style {
        let base_indent = indentation(declaration);
        let mut end = start;
        for (offset, line) in lines.iter().enumerate().skip(start + 1) {
            if line.trim().is_empty() {
                end = offset;
                continue;
            }
            if indentation(line) <= base_indent {
                break;
            }
            end = offset;
        }
        end
    } else if let Some(open_rel) = find_open_brace(&lines, start) {
        let mut depth = 0i32;
        let mut end = start;
        let mut seen_open = false;
        'outer: for (index, line) in lines.iter().enumerate().skip(open_rel) {
            for character in line.chars() {
                match character {
                    '{' => {
                        depth += 1;
                        seen_open = true;
                    }
                    '}' => {
                        depth -= 1;
                        if seen_open && depth == 0 {
                            end = index;
                            break 'outer;
                        }
                    }
                    _ => {}
                }
            }
            end = index;
        }
        end
    } else {
        // Single-line declaration or macro; include the declaration line and
        // any immediately following indented/continuation lines.
        let base_indent = indentation(declaration);
        let mut end = start;
        for (offset, line) in lines.iter().enumerate().skip(start + 1) {
            if line.trim().is_empty() || indentation(line) <= base_indent {
                break;
            }
            end = offset;
        }
        end
    };

    let slice = &lines[start..=end.min(lines.len().saturating_sub(1))];
    Some((
        join_lines(slice),
        (start + 1) as u32,
        (end.min(lines.len().saturating_sub(1)) + 1) as u32,
    ))
}

fn find_open_brace(lines: &[&str], start: usize) -> Option<usize> {
    for (offset, line) in lines.iter().enumerate().skip(start).take(4) {
        if line.contains('{') {
            return Some(offset);
        }
        if line.trim_end().ends_with(';') {
            return None;
        }
    }
    None
}

fn contains_identifier(line: &str, name: &str) -> bool {
    let mut rest = line;
    while let Some(position) = rest.find(name) {
        let before = rest[..position].chars().next_back();
        let after = rest[position + name.len()..].chars().next();
        let boundary = |character: Option<char>| {
            character
                .is_none_or(|character| !(character.is_ascii_alphanumeric() || character == '_'))
        };
        if boundary(before) && boundary(after) {
            return true;
        }
        rest = &rest[position + name.len()..];
    }
    false
}

fn indentation(line: &str) -> usize {
    line.chars()
        .take_while(|character| *character == ' ' || *character == '\t')
        .map(|character| if character == '\t' { 4 } else { 1 })
        .sum()
}
