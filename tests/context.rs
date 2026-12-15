//! Conductor context-package tests.

use std::fs;
use std::path::PathBuf;

use tempfile::TempDir;
use yvibe::ContextItemKind;
use yvibe::config::{ContextOptions, build_context};

fn repo() -> TempDir {
    let directory = tempfile::tempdir().expect("temp dir");
    let root = directory.path();
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join(".git")).unwrap();
    fs::write(root.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    fs::write(root.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
    fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
    fs::write(root.join("src/other.rs"), "pub fn other() {}\n").unwrap();
    fs::write(root.join("binary.bin"), [0u8, 1, 2, 3]).unwrap();
    directory
}

#[test]
fn tree_excludes_ignored_directories_and_includes_manifests() {
    let directory = repo();
    let package = build_context(
        directory.path(),
        "Review the project",
        &[],
        &ContextOptions::default(),
    )
    .expect("context");

    let tree = &package.items[0];
    assert_eq!(tree.kind, ContextItemKind::Text);
    assert!(tree.content.contains("src/main.rs"));
    assert!(tree.content.contains("src/other.rs"));
    assert!(tree.content.contains("Cargo.toml"));
    assert!(!tree.content.contains(".git"));
    assert!(!tree.content.contains(".yvibe"));

    let files: Vec<&str> = package
        .items
        .iter()
        .filter(|item| item.kind == ContextItemKind::File)
        .filter_map(|item| item.reference.as_deref())
        .collect();
    assert!(files.contains(&"Cargo.toml"));
    assert!(!files.contains(&"src/other.rs"), "unrequested file leaked");
    assert!(!package.constraints.is_empty());
}

#[test]
fn goal_paths_and_explicit_paths_are_included() {
    let directory = repo();
    let package = build_context(
        directory.path(),
        "Update `src/main.rs` and keep src/other.rs intact",
        &[PathBuf::from("Cargo.toml")],
        &ContextOptions::default(),
    )
    .expect("context");

    let files: Vec<&str> = package
        .items
        .iter()
        .filter(|item| item.kind == ContextItemKind::File)
        .filter_map(|item| item.reference.as_deref())
        .collect();
    assert!(files.contains(&"src/main.rs"));
    assert!(files.contains(&"src/other.rs"));
    assert!(files.contains(&"Cargo.toml"));
}

#[test]
fn escaping_path_is_rejected() {
    let directory = repo();
    let error = build_context(
        directory.path(),
        "Task",
        &[PathBuf::from("../outside.txt")],
        &ContextOptions::default(),
    )
    .expect_err("path escapes root");
    assert!(matches!(error, yvibe::Error::Invalid(_)));
}

#[cfg(unix)]
#[test]
fn symlink_escape_is_rejected() {
    use std::os::unix::fs::symlink;

    let directory = repo();
    let outside = tempfile::tempdir().unwrap();
    let secret = outside.path().join("secret.txt");
    fs::write(&secret, "secret").unwrap();
    symlink(&secret, directory.path().join("link.txt")).unwrap();

    let error = build_context(
        directory.path(),
        "Task",
        &[PathBuf::from("link.txt")],
        &ContextOptions::default(),
    )
    .expect_err("symlink escapes root");
    assert!(matches!(error, yvibe::Error::Invalid(_)));

    // The tree walker must not list or follow the symlink either.
    let package = build_context(directory.path(), "Task", &[], &ContextOptions::default()).unwrap();
    assert!(!package.items[0].content.contains("link.txt"));
}

#[test]
fn binary_files_are_skipped_with_a_note() {
    let directory = repo();
    let package = build_context(
        directory.path(),
        "Task",
        &[PathBuf::from("binary.bin")],
        &ContextOptions::default(),
    )
    .expect("context");

    assert!(
        !package
            .items
            .iter()
            .any(|item| item.kind == ContextItemKind::File
                && item.reference.as_deref() == Some("binary.bin"))
    );
    assert!(
        package
            .items
            .iter()
            .any(|item| item.content.contains("not a text file"))
    );
}

#[test]
fn context_budget_is_bounded() {
    let directory = repo();
    let options = ContextOptions {
        max_tree_entries: 200,
        max_files: 1,
        max_file_bytes: 4,
        max_total_bytes: 1024,
    };
    let package = build_context(
        directory.path(),
        "Task",
        &[PathBuf::from("src/main.rs"), PathBuf::from("src/other.rs")],
        &options,
    )
    .expect("context");

    assert!(
        package
            .items
            .iter()
            .any(|item| item.content.contains("max_files"))
    );
    let file_bytes: usize = package
        .items
        .iter()
        .filter(|item| item.kind == ContextItemKind::File)
        .map(|item| item.content.len())
        .sum();
    assert!(file_bytes <= options.max_total_bytes);

    // A tight total budget must also be honoured.
    let tight = ContextOptions {
        max_tree_entries: 200,
        max_files: 12,
        max_file_bytes: 1024,
        max_total_bytes: 32,
    };
    let package = build_context(
        directory.path(),
        "Task",
        &[PathBuf::from("src/main.rs")],
        &tight,
    )
    .expect("context");
    let file_bytes: usize = package
        .items
        .iter()
        .filter(|item| item.kind == ContextItemKind::File)
        .map(|item| item.content.len())
        .sum();
    assert!(file_bytes <= tight.max_total_bytes);
}
