//! Interactive chat mode.
//!
//! `yvibe` with no subcommand starts this interface. Planning runs on a
//! background thread so a slow local model never freezes the terminal UI.

mod engine;
mod ui;

pub use engine::{ChatCommand, ChatEvent, EngineConfig, spawn_engine};
pub use ui::{ChatOptions, run_chat};
