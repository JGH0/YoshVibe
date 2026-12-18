//! Terminal entry point for Phase 2 dry-run planning.

use std::env;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use yvibe::chat::{ChatOptions, run_chat};
use yvibe::conductor::{Conductor, ExecutionMode};
use yvibe::config::{ContextOptions, build_context};
use yvibe::manager::{ModelRouter, OllamaConfig};
use yvibe::model::PlanningResult;
use yvibe::project::ProjectPaths;
use yvibe::provider::{Credentials, ModelRole, ProjectConfig};
use yvibe::render::{format_planning_result, format_step_execution};
use yvibe::worker::WorkerRouter;
use yvibe::{Error, PlanId, Session, SessionId, format_audit_entries, format_audit_report};

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}

fn run() -> yvibe::Result<ExitCode> {
    let args: Vec<String> = env::args().skip(1).collect();

    match args.first().map(String::as_str) {
        Some("chat") => cmd_chat(&args[1..]),
        Some("plan") => cmd_plan(&args[1..]),
        Some("show") => cmd_show(&args[1..]),
        Some("audit") => cmd_audit(&args[1..]),
        Some("-h" | "--help" | "help") => {
            print_help();
            Ok(ExitCode::SUCCESS)
        }
        None => {
            if io::stdin().is_terminal() && io::stdout().is_terminal() {
                cmd_chat(&[])
            } else {
                print_help();
                Ok(ExitCode::SUCCESS)
            }
        }
        Some(other) if other.starts_with('-') => {
            if io::stdin().is_terminal() && io::stdout().is_terminal() {
                cmd_chat(&args)
            } else {
                print_help();
                Ok(ExitCode::SUCCESS)
            }
        }
        Some(other) => {
            eprintln!("unknown command `{other}`\n");
            print_help();
            Ok(ExitCode::from(2))
        }
    }
}

fn cmd_chat(rest: &[String]) -> yvibe::Result<ExitCode> {
    let mut project = env::current_dir()?;
    let mut session = None;
    let mut context = Vec::new();
    let mut constraints = Vec::new();
    let mut config = OllamaConfig::from_env();
    let mut model_override = None;
    let mut host_override = None;

    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--project" => project = PathBuf::from(next_value(&mut iter, "--project")?),
            "--session" => {
                session = Some(SessionId::from_string(next_value(&mut iter, "--session")?));
            }
            "--context" => context.push(PathBuf::from(next_value(&mut iter, "--context")?)),
            "--constraint" => constraints.push(next_value(&mut iter, "--constraint")?),
            "--model" => {
                let value = next_value(&mut iter, "--model")?;
                config.model = value.clone();
                model_override = Some(value);
            }
            "--host" => {
                let value = next_value(&mut iter, "--host")?;
                config.host = value.clone();
                host_override = Some(value);
            }
            "--timeout" => {
                let value = next_value(&mut iter, "--timeout")?;
                config.timeout = Duration::from_secs(parse_number(&value, "--timeout")?);
            }
            "--num-ctx" => {
                let value = next_value(&mut iter, "--num-ctx")?;
                config.num_ctx = parse_number(&value, "--num-ctx")?;
                config.num_ctx_explicit = true;
            }
            "--num-predict" => {
                let value = next_value(&mut iter, "--num-predict")?;
                config.num_predict = parse_number(&value, "--num-predict")?;
                config.num_predict_explicit = true;
            }
            "--think" => config.think = true,
            "--no-think" => config.think = false,
            "-h" | "--help" => {
                print_chat_help();
                return Ok(ExitCode::SUCCESS);
            }
            other => {
                return Err(Error::Invalid(format!("unknown option `{other}`")));
            }
        }
    }

    let project = std::fs::canonicalize(&project).map_err(|error| {
        Error::Invalid(format!(
            "project directory `{}` is not accessible: {error}",
            project.display()
        ))
    })?;

    run_chat(ChatOptions {
        project,
        session,
        context_paths: context,
        constraints,
        manager: config,
        model_override,
        host_override,
    })?;

    Ok(ExitCode::SUCCESS)
}

#[derive(Debug)]
struct PlanArgs {
    project: PathBuf,
    task: Option<String>,
    context: Vec<PathBuf>,
    constraints: Vec<String>,
    model: Option<String>,
    host: Option<String>,
    think: Option<bool>,
    timeout: Option<u64>,
    num_ctx: Option<u32>,
    num_predict: Option<u32>,
    dry_run: bool,
}

fn cmd_plan(rest: &[String]) -> yvibe::Result<ExitCode> {
    let mut args = PlanArgs {
        project: env::current_dir()?,
        task: None,
        context: Vec::new(),
        constraints: Vec::new(),
        model: None,
        host: None,
        think: None,
        timeout: None,
        num_ctx: None,
        num_predict: None,
        dry_run: false,
    };

    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--project" => args.project = PathBuf::from(next_value(&mut iter, "--project")?),
            "--task" => args.task = Some(next_value(&mut iter, "--task")?),
            "--context" => args
                .context
                .push(PathBuf::from(next_value(&mut iter, "--context")?)),
            "--constraint" => args
                .constraints
                .push(next_value(&mut iter, "--constraint")?),
            "--model" => args.model = Some(next_value(&mut iter, "--model")?),
            "--host" => args.host = Some(next_value(&mut iter, "--host")?),
            "--timeout" => {
                let value = next_value(&mut iter, "--timeout")?;
                args.timeout = Some(parse_number(&value, "--timeout")?);
            }
            "--num-ctx" => {
                let value = next_value(&mut iter, "--num-ctx")?;
                args.num_ctx = Some(parse_number(&value, "--num-ctx")?);
            }
            "--num-predict" => {
                let value = next_value(&mut iter, "--num-predict")?;
                args.num_predict = Some(parse_number(&value, "--num-predict")?);
            }
            "--think" => args.think = Some(true),
            "--no-think" => args.think = Some(false),
            "--dry-run" => args.dry_run = true,
            "--execute" => args.dry_run = false,
            "-h" | "--help" => {
                print_help();
                return Ok(ExitCode::SUCCESS);
            }
            other => {
                return Err(Error::Invalid(format!("unknown option `{other}`")));
            }
        }
    }

    let project = std::fs::canonicalize(&args.project).map_err(|error| {
        Error::Invalid(format!(
            "project directory `{}` is not accessible: {error}",
            args.project.display()
        ))
    })?;

    let task_text = match args.task {
        Some(task) if !task.trim().is_empty() => task,
        _ => {
            let Some(line) = read_line("Task: ")? else {
                return Ok(ExitCode::from(2));
            };
            if line.trim().is_empty() {
                eprintln!("a task is required");
                return Ok(ExitCode::from(2));
            }
            line
        }
    };

    let mut config = OllamaConfig::from_env();
    if let Some(model) = &args.model {
        config.model = model.clone();
    }
    if let Some(host) = &args.host {
        config.host = host.clone();
    }
    if let Some(think) = args.think {
        config.think = think;
    }
    if let Some(timeout) = args.timeout {
        config.timeout = Duration::from_secs(timeout);
    }
    if let Some(num_ctx) = args.num_ctx {
        config.num_ctx = num_ctx;
        config.num_ctx_explicit = true;
    }
    if let Some(num_predict) = args.num_predict {
        config.num_predict = num_predict;
        config.num_predict_explicit = true;
    }

    let paths = ProjectPaths::new(&project);
    let (mut model_config, _) =
        ProjectConfig::load_or_default(&paths, &config.model, &config.host)?;
    model_config.apply_ollama_overrides(args.model.as_deref(), args.host.as_deref());
    config.apply_caps(model_config.caps);
    let credentials = Credentials::load().unwrap_or_default();
    let manager =
        ModelRouter::from_config(&model_config, ModelRole::Manager, &config, &credentials)?;
    eprintln!(
        "Manager models: {} (thinking: {})",
        manager.labels().collect::<Vec<_>>().join(" → "),
        if config.think { "on" } else { "off" }
    );

    let mode = if args.dry_run {
        ExecutionMode::DryRun
    } else {
        ExecutionMode::Execute
    };
    let worker = if mode == ExecutionMode::Execute {
        let worker = WorkerRouter::from_config(&model_config, &config, &credentials)?;
        eprintln!(
            "Worker models: {}",
            worker.labels().collect::<Vec<_>>().join(" → ")
        );
        Some(worker)
    } else {
        None
    };

    let (conductor, _task) = Conductor::start(paths, manager, &task_text, &project, mode)?;
    let mut conductor = match worker {
        Some(worker) => conductor.with_worker(worker),
        None => conductor,
    };

    println!("Session: {}", conductor.session().id());
    println!(
        "Session dir: {}",
        conductor.session().session_dir().display()
    );

    let mut context = build_context(
        &project,
        &task_text,
        &args.context,
        &ContextOptions::default(),
    )?;
    context.constraints.extend(args.constraints);
    eprintln!(
        "Context: {} item(s), {} bytes",
        context.items.len(),
        context
            .items
            .iter()
            .map(|item| item.content.len())
            .sum::<usize>()
    );

    let mut result = conductor.plan(&task_text, &context)?;

    loop {
        present(&result);

        if result.plans.is_empty() {
            println!("Session state: {}", conductor.session().state());
            return Ok(ExitCode::SUCCESS);
        }

        let Some(choice) = read_line("\nApprove plan number, [c]hanges, [r]eject, [q]uit: ")?
        else {
            return Ok(ExitCode::SUCCESS);
        };

        match choice.trim() {
            "" | "q" | "quit" => return Ok(ExitCode::SUCCESS),
            "c" | "changes" => {
                let Some((plan_id, version)) = choose_plan(&result, "Plan number to change")?
                else {
                    continue;
                };
                let Some(feedback) = read_line("Feedback: ")? else {
                    return Ok(ExitCode::SUCCESS);
                };
                if feedback.trim().is_empty() {
                    println!("Feedback is required.");
                    continue;
                }
                conductor.request_changes(&plan_id, version, &feedback)?;
                result = conductor.plan(&task_text, &context)?;
            }
            "r" | "reject" => {
                let Some((plan_id, version)) = choose_plan(&result, "Plan number to reject")?
                else {
                    continue;
                };
                let Some(feedback) = read_line("Reason: ")? else {
                    return Ok(ExitCode::SUCCESS);
                };
                if feedback.trim().is_empty() {
                    println!("A reason is required.");
                    continue;
                }
                conductor.reject(&plan_id, version, &feedback)?;
                println!(
                    "Plan `{plan_id}` v{version} rejected. Session state: {}.",
                    conductor.session().state()
                );
                return Ok(ExitCode::SUCCESS);
            }
            other => match other.parse::<usize>() {
                Ok(index) if (1..=result.plans.len()).contains(&index) => {
                    let plan = &result.plans[index - 1];
                    conductor.approve(&plan.plan_id, plan.version)?;
                    println!("\nApproved plan `{}` v{}.", plan.plan_id, plan.version);
                    if mode == ExecutionMode::DryRun {
                        println!("Dry-run mode: approval is recorded; no Workers were dispatched.");
                        println!("Session state: {}.", conductor.session().state());
                        return Ok(ExitCode::SUCCESS);
                    }
                    println!("Executing ready steps in dependency order…");
                    let executions = conductor.execute_ready_steps()?;
                    for execution in &executions {
                        print!("{}", format_step_execution(execution));
                    }
                    let state = conductor.session().state();
                    println!("Session state: {state}.");
                    let passed = !executions.is_empty()
                        && executions.iter().all(|execution| execution.passed)
                        && state == yvibe::SessionState::Completed;
                    return Ok(if passed {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(1)
                    });
                }
                _ => println!(
                    "Enter a plan number between 1 and {}, or c/r/q.",
                    result.plans.len()
                ),
            },
        }
    }
}

fn cmd_show(rest: &[String]) -> yvibe::Result<ExitCode> {
    let mut project = env::current_dir()?;
    let mut session_id: Option<String> = None;

    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--project" => project = PathBuf::from(next_value(&mut iter, "--project")?),
            "-h" | "--help" => {
                print_show_help();
                return Ok(ExitCode::SUCCESS);
            }
            other if other.starts_with('-') => {
                return Err(Error::Invalid(format!("unknown option `{other}`")));
            }
            other => {
                if session_id.is_some() {
                    return Err(Error::Invalid(
                        "show accepts exactly one session id".to_owned(),
                    ));
                }
                session_id = Some(other.to_owned());
            }
        }
    }

    let Some(session_id) = session_id else {
        eprintln!("usage: yvibe show [--project DIR] SESSION_ID");
        return Ok(ExitCode::from(2));
    };

    let project = std::fs::canonicalize(&project)?;
    let session = Session::open(
        ProjectPaths::new(&project),
        SessionId::from_string(session_id),
    )?;

    println!("Session: {}", session.id());
    println!("State: {}", session.state());
    println!(
        "Task ID: {}",
        session
            .task_id()
            .map(ToString::to_string)
            .unwrap_or_else(|| "-".to_owned())
    );

    if let Some(task) = session.task()? {
        println!("Goal: {}", task.text);
        println!("Repository: {}", task.repo_root);
    }

    if let Some(plan) = session.active_plan() {
        println!("Active plan: {} v{}", plan.plan_id, plan.version);
    }

    if let Some(result) = session.latest_planning_result()? {
        println!();
        present(&result);
    }

    println!("\nToken usage:");
    print!("{}", session.usage_summary().render());
    println!("\nContext packages:");
    print!(
        "{}",
        session
            .context_stats()
            .render(session.context_measurements())
    );
    println!("\nAudit:");
    print!("{}", format_audit_entries(&session.audit_entries()?));

    let events = session.events()?;
    println!("\nEvents: {}", events.len());
    for event in events {
        println!(
            "  {}  {}  {}",
            event.event_id,
            event.timestamp.to_rfc3339(),
            event.event_type.as_str()
        );
    }

    Ok(ExitCode::SUCCESS)
}

fn cmd_audit(rest: &[String]) -> yvibe::Result<ExitCode> {
    let mut project = env::current_dir()?;
    let mut session_id: Option<String> = None;
    let mut json_output = false;

    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--project" => project = PathBuf::from(next_value(&mut iter, "--project")?),
            "--json" => json_output = true,
            "-h" | "--help" => {
                print_audit_help();
                return Ok(ExitCode::SUCCESS);
            }
            other if other.starts_with('-') => {
                return Err(Error::Invalid(format!("unknown option `{other}`")));
            }
            other => {
                if session_id.is_some() {
                    return Err(Error::Invalid(
                        "audit accepts exactly one session id".to_owned(),
                    ));
                }
                session_id = Some(other.to_owned());
            }
        }
    }

    let Some(session_id) = session_id else {
        eprintln!("usage: yvibe audit [--project DIR] [--json] SESSION_ID");
        return Ok(ExitCode::from(2));
    };

    let project = std::fs::canonicalize(&project)?;
    let session = Session::open(
        ProjectPaths::new(&project),
        SessionId::from_string(session_id),
    )?;
    let entries = session.audit_entries()?;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&entries)?);
    } else {
        print!("{}", format_audit_report(session.id(), &entries));
    }
    Ok(ExitCode::SUCCESS)
}

fn present(result: &PlanningResult) {
    print!("{}", format_planning_result(result));
}

fn choose_plan(result: &PlanningResult, prompt: &str) -> yvibe::Result<Option<(PlanId, u32)>> {
    if result.plans.len() == 1 {
        let plan = &result.plans[0];
        return Ok(Some((plan.plan_id.clone(), plan.version)));
    }

    let Some(input) = read_line(&format!("{prompt} [1-{}]: ", result.plans.len()))? else {
        return Ok(None);
    };
    match input.trim().parse::<usize>() {
        Ok(index) if (1..=result.plans.len()).contains(&index) => {
            let plan = &result.plans[index - 1];
            Ok(Some((plan.plan_id.clone(), plan.version)))
        }
        _ => {
            println!("Invalid plan number.");
            Ok(None)
        }
    }
}

fn read_line(prompt: &str) -> yvibe::Result<Option<String>> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    let read = io::stdin().read_line(&mut line)?;
    if read == 0 {
        Ok(None)
    } else {
        Ok(Some(line.trim().to_owned()))
    }
}

fn next_value<'a>(
    iter: &mut impl Iterator<Item = &'a String>,
    flag: &str,
) -> yvibe::Result<String> {
    iter.next()
        .cloned()
        .ok_or_else(|| Error::Invalid(format!("{flag} requires a value")))
}

fn parse_number<T: std::str::FromStr>(value: &str, flag: &str) -> yvibe::Result<T> {
    value
        .parse()
        .map_err(|_| Error::Invalid(format!("{flag} expects a number, got `{value}`")))
}

fn print_help() {
    println!(
        "\
YoshVibe yvibe — planner and single-step Worker executor

Usage:
  yvibe [options]             start the interactive chat interface
  yvibe chat [options]        start the interactive chat interface
  yvibe plan [options]        one-shot interactive planning
  yvibe show [--project DIR] SESSION_ID
  yvibe audit [--project DIR] [--json] SESSION_ID

chat / plan options:
  --project DIR        repository root (default: current directory)
  --context PATH       include a file (repeatable, relative to the project)
  --constraint TEXT    add a planning constraint (repeatable)
  --model NAME         Ollama model (default: {})
  --host URL           Ollama host (default: {})
  --think / --no-think enable or disable model thinking (default: off)
  --timeout SECS       request timeout (default: 600)
  --num-ctx N          model context window (default: 32768)
  --num-predict N      maximum generated tokens per attempt (default: 8192)

chat-only options:
  --session ID         resume an existing session

plan-only options:
  --task TEXT          task description (otherwise prompted)
  --dry-run            record approval without dispatching a Worker
  --execute            dispatch one Worker and verify it (default)

Environment:
  YVIBE_OLLAMA_HOST or OLLAMA_HOST, YVIBE_MANAGER_MODEL,
  YVIBE_MANAGER_THINK, YVIBE_MANAGER_TIMEOUT_SECS,
  YVIBE_MANAGER_MAX_REPAIRS, YVIBE_MANAGER_TEMPERATURE,
  YVIBE_MANAGER_NUM_PREDICT, YVIBE_MANAGER_NUM_CTX

After approval, the Conductor materialises the step's context, enforces its
edit scope, dispatches the Worker, applies scoped changes, and runs the step's
deterministic verification command before marking it complete.",
        yvibe::manager::DEFAULT_MANAGER_MODEL,
        yvibe::manager::DEFAULT_OLLAMA_HOST
    );
}

fn print_chat_help() {
    println!(
        "\
Usage: yvibe chat [options]

Start the full-screen chat interface. Describe a task, review the Manager's
plans, approve one, request changes, or reject a proposal.

Options:
  --project DIR        repository root (default: current directory)
  --session ID         resume an existing session
  --context PATH       include a file (repeatable, relative to the project)
  --constraint TEXT    add a planning constraint (repeatable)
  --model NAME         Ollama model (default: {})
  --host URL           Ollama host (default: {})
  --think / --no-think enable or disable model thinking (default: off)
  --timeout SECS       request timeout (default: 600)
  --num-ctx N          model context window (default: 32768)
  --num-predict N      maximum generated tokens per attempt (default: 8192)

In the chat:
  Enter send · Ctrl+U clear input · Ctrl+C quit
  Type a plan number to approve it, or type feedback to request changes.
  /models picks models per role (Conductor, Manager, Worker) with fallbacks; /connect adds a provider; /compaction compacts history.
  /help lists all commands.",
        yvibe::manager::DEFAULT_MANAGER_MODEL,
        yvibe::manager::DEFAULT_OLLAMA_HOST
    );
}

fn print_show_help() {
    println!(
        "\
Usage: yvibe show [--project DIR] SESSION_ID

Open a stored session and print its state, latest planning result, token usage,
context-package measurements, audit output, and events."
    );
}

fn print_audit_help() {
    println!(
        "\
Usage: yvibe audit [--project DIR] [--json] SESSION_ID

Print plan approvals/decisions and scope-enforcement records for a stored session.
Use --json for machine-readable audit entries."
    );
}
