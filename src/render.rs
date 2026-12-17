//! Human-readable rendering shared by the CLI and the chat interface.
//!
//! Rendering is deliberately plain text: the chat UI applies its own colours,
//! and the non-interactive CLI prints the same content without terminal styling.

use std::fmt::Write as _;

use crate::conductor::StepExecution;
use crate::model::{ContextRef, PlanningResult, WorkerStatus};

/// Format a Manager planning result for terminal display.
pub fn format_planning_result(result: &PlanningResult) -> String {
    let mut output = String::new();

    if result.plans.is_empty() {
        output.push_str("The Manager could not produce an executable plan.\n");
        if let Some(blocker) = &result.blocker {
            let _ = writeln!(output, "\nBlocker: {blocker}");
        }
        if !result.missing_information.is_empty() {
            output.push_str("\nMissing information:\n");
            for item in &result.missing_information {
                let _ = writeln!(output, "  - {item}");
            }
        }
        return output;
    }

    let _ = writeln!(
        output,
        "The Manager proposed {} plan{}.\n",
        result.plans.len(),
        if result.plans.len() == 1 { "" } else { "s" }
    );

    for (index, plan) in result.plans.iter().enumerate() {
        let _ = writeln!(
            output,
            "[{}] {} — {} v{}",
            index + 1,
            plan.title,
            plan.plan_id,
            plan.version
        );
        let _ = writeln!(output, "    Summary: {}", plan.summary);
        let _ = writeln!(output, "    Goal: {}", plan.goal);
        let _ = writeln!(output, "    Approach: {}", plan.approach);

        output.push_str("\n    Steps:\n");
        for (step_index, step) in plan.steps.iter().enumerate() {
            let _ = writeln!(
                output,
                "      {}. {}  (model: {}, verify: {})",
                step_index + 1,
                step.id,
                step.worker_model_hint.as_str(),
                step.verify.as_str()
            );
            let _ = writeln!(output, "         Task: {}", step.worker_task);
            let _ = writeln!(output, "         Done when: {}", step.done_when);
            let _ = writeln!(
                output,
                "         Verification: {}",
                step.verification_criterion
            );
            if let Some(command) = &step.verification_command {
                let _ = writeln!(output, "         Command: {command}");
            }
            if !step.context_refs.is_empty() {
                let refs: Vec<String> = step.context_refs.iter().map(format_context_ref).collect();
                let _ = writeln!(output, "         Context: {}", refs.join("; "));
            }
            if !step.depends_on.is_empty() {
                let deps: Vec<String> = step.depends_on.iter().map(ToString::to_string).collect();
                let _ = writeln!(output, "         Depends on: {}", deps.join(", "));
            }
            let _ = writeln!(output, "         Retries: {}", step.max_retries);
            let _ = writeln!(
                output,
                "         Scope: allow [{}]; deny [{}]",
                step.scope.allow_edit.join(", "),
                step.scope.deny_edit.join(", ")
            );
        }

        write_list(&mut output, "Assumptions", &plan.assumptions);
        write_list(&mut output, "Risks", &plan.risks);
        write_list(&mut output, "Advantages", &plan.advantages);
        write_list(&mut output, "Disadvantages", &plan.disadvantages);

        if !plan.open_questions.is_empty() {
            output.push_str("\n    Open questions:\n");
            for question in &plan.open_questions {
                let _ = writeln!(
                    output,
                    "      - [{}] {}{}",
                    question.id,
                    question.text,
                    if question.blocking { " (blocking)" } else { "" }
                );
            }
        }
        output.push('\n');
    }

    if let Some(recommendation) = &result.recommendation {
        let _ = writeln!(
            output,
            "Recommendation: {} — {}",
            recommendation.plan_id, recommendation.reasoning
        );
    }

    output
}

/// Format the outcome of executing one approved step for terminal display.
pub fn format_step_execution(execution: &StepExecution) -> String {
    let mut output = String::new();
    let _ = writeln!(
        output,
        "Step `{}` of plan `{}` v{} (attempt {})",
        execution.step_id, execution.plan_id, execution.plan_version, execution.attempt
    );
    if let Some(result) = &execution.worker_result {
        let status = match result.status {
            WorkerStatus::Success => "success",
            WorkerStatus::Failed => "failed",
            WorkerStatus::NeedsContext => "needs_context",
            WorkerStatus::NeedsHuman => "needs_human",
            WorkerStatus::Blocked => "blocked",
        };
        let _ = writeln!(output, "Worker status: {status}");
        let _ = writeln!(output, "Worker summary: {}", result.summary);
        if let Some(error) = &result.error {
            let _ = writeln!(output, "Worker error: {error}");
        }
        if let Some(request) = &result.context_request {
            let _ = writeln!(output, "Context request: {request}");
        }
        if let Some(question) = &result.question {
            let _ = writeln!(output, "Question: {question}");
        }
    }
    if !execution.applied_changes.is_empty() {
        output.push_str("Applied changes:\n");
        for change in &execution.applied_changes {
            let _ = writeln!(
                output,
                "  - {} ({:?}, {} bytes)",
                change.path, change.action, change.bytes_written
            );
        }
    }
    if let Some(verification) = &execution.verification {
        let _ = writeln!(
            output,
            "Verification: {} (exit code {})",
            if verification.passed {
                "PASSED"
            } else {
                "FAILED"
            },
            verification.exit_code
        );
        let _ = writeln!(output, "  Command: {}", verification.command);
        if !verification.output_tail.trim().is_empty() {
            output.push_str("  Output tail:\n");
            for line in verification.output_tail.lines() {
                let _ = writeln!(output, "    {line}");
            }
        }
    }
    if let Some(reason) = &execution.failure_reason {
        let _ = writeln!(output, "Failure: {reason}");
    }
    if execution.passed {
        output.push_str("Result: step completed and verified.\n");
    } else {
        output.push_str("Result: step was NOT marked complete.\n");
    }
    output
}

fn write_list(output: &mut String, label: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    let _ = writeln!(output, "\n    {label}:");
    for item in items {
        let _ = writeln!(output, "      - {item}");
    }
}

fn format_context_ref(reference: &ContextRef) -> String {
    match reference {
        ContextRef::File { path, lines } => match lines {
            Some([start, end]) => format!("file {path}:{start}-{end}"),
            None => format!("file {path}"),
        },
        ContextRef::Symbol { path, name } => format!("symbol {path}#{name}"),
        ContextRef::Note { text } => format!("note: {text}"),
        ContextRef::Artifact { reference } => format!("artifact {reference}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Contract;
    use serde_json::json;

    fn result(status: &str, plans: Vec<serde_json::Value>) -> PlanningResult {
        PlanningResult::from_json_value(&json!({
            "task_id": "task-1",
            "status": status,
            "plans": plans,
            "recommendation": null,
            "blocker": if plans.is_empty() { Some("Need a file") } else { None },
            "missing_information": if plans.is_empty() { json!(["src/lib.rs"]) } else { json!([]) }
        }))
        .unwrap()
    }

    #[test]
    fn zero_plans_render_the_blocker() {
        let text = format_planning_result(&result("insufficient_information", vec![]));
        assert!(text.contains("could not produce"));
        assert!(text.contains("Blocker: Need a file"));
        assert!(text.contains("src/lib.rs"));
    }

    #[test]
    fn plans_render_steps_and_recommendation() {
        let text = format_planning_result(&result(
            "plans_proposed",
            vec![json!({
                "plan_id": "plan-1",
                "version": 1,
                "title": "Do it",
                "summary": "Small change",
                "goal": "Change it",
                "approach": "Edit directly",
                "steps": [{
                    "id": "step-1",
                    "worker_task": "Edit src/lib.rs",
                    "worker_model_hint": "default",
                    "context_refs": [{"kind": "file", "path": "src/lib.rs"}],
                    "done_when": "It compiles",
                    "verify": "mechanical",
                    "verification_criterion": "cargo test",
                    "depends_on": [],
                    "max_retries": 1,
                    "scope": {"allow_edit": ["src/"], "deny_edit": []}
                }],
                "assumptions": ["It is Rust"],
                "risks": [],
                "advantages": ["Small"],
                "disadvantages": [],
                "open_questions": []
            })],
        ));
        assert!(text.contains("[1] Do it — plan-1 v1"));
        assert!(text.contains("Edit src/lib.rs"));
        assert!(text.contains("file src/lib.rs"));
        assert!(text.contains("cargo test"));
    }
}
