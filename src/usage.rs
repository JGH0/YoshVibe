//! Token, cost, and context-size tracking.
//!
//! Phase 6 keeps telemetry deterministic and local:
//!
//! - model adapters report token usage (actual counts when the provider
//!   returns them, otherwise a conservative byte-based estimate);
//! - the Conductor aggregates usage/cost by role inside the session record and
//!   persists it with the rest of the structured session state;
//! - context packages are measured in bytes, estimated tokens, and against a
//!   naive full-repository baseline so curation savings can be observed.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::ids::{PlanId, StepId};
use crate::provider::ModelRole;

/// Approximation used only when a provider does not report exact token counts.
pub const APPROX_BYTES_PER_TOKEN: usize = 4;

/// Estimate tokens from a byte length.
pub fn estimate_tokens(bytes: usize) -> u64 {
    (bytes as u64).div_ceil(APPROX_BYTES_PER_TOKEN as u64)
}

/// Token, cost, and call metadata returned alongside one adapter result.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CallUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub calls: u32,
    /// True when any token count in this call was estimated rather than
    /// reported by the provider.
    pub estimated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl CallUsage {
    pub fn estimated(input_tokens: u64, output_tokens: u64, model: Option<String>) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cost_usd: 0.0,
            calls: 1,
            estimated: true,
            model,
        }
    }

    pub fn actual(input_tokens: u64, output_tokens: u64, model: Option<String>) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cost_usd: 0.0,
            calls: 1,
            estimated: false,
            model,
        }
    }

    /// Add usage from one provider call or repair attempt.
    pub fn add(&mut self, other: &Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cost_usd += other.cost_usd;
        self.calls = self.calls.saturating_add(other.calls.max(1));
        self.estimated |= other.estimated;
        if self.model.is_none() {
            self.model = other.model.clone();
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn validate(&self) -> Result<()> {
        if !self.cost_usd.is_finite() || self.cost_usd < 0.0 {
            return Err(Error::Invalid(
                "usage cost_usd must be a finite, non-negative number".to_owned(),
            ));
        }
        Ok(())
    }
}

/// A model output paired with the usage that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tracked<T> {
    pub output: T,
    pub usage: CallUsage,
}

impl<T> Tracked<T> {
    pub fn map_output<U>(self, f: impl FnOnce(T) -> U) -> Tracked<U> {
        Tracked {
            output: f(self.output),
            usage: self.usage,
        }
    }
}

/// Aggregated token and cost usage for one role in one session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoleUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub calls: u32,
}

impl RoleUsage {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

/// Token and cost usage aggregated by role for a session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageSummary {
    pub by_role: BTreeMap<ModelRole, RoleUsage>,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_cost_usd: f64,
    pub total_calls: u32,
}

impl UsageSummary {
    pub fn record(&mut self, role: ModelRole, usage: &CallUsage) {
        let calls = usage.calls.max(1);
        let entry = self.by_role.entry(role).or_default();
        entry.input_tokens = entry.input_tokens.saturating_add(usage.input_tokens);
        entry.output_tokens = entry.output_tokens.saturating_add(usage.output_tokens);
        entry.cost_usd += usage.cost_usd;
        entry.calls = entry.calls.saturating_add(calls);
        self.total_input_tokens = self.total_input_tokens.saturating_add(usage.input_tokens);
        self.total_output_tokens = self.total_output_tokens.saturating_add(usage.output_tokens);
        self.total_cost_usd += usage.cost_usd;
        self.total_calls = self.total_calls.saturating_add(calls);
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_input_tokens
            .saturating_add(self.total_output_tokens)
    }

    pub fn role_usage(&self, role: ModelRole) -> Option<&RoleUsage> {
        self.by_role.get(&role)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.total_cost_usd.is_finite() || self.total_cost_usd < 0.0 {
            return Err(Error::Invalid(
                "usage total_cost_usd must be a finite, non-negative number".to_owned(),
            ));
        }
        Ok(())
    }

    /// Plain-text breakdown by role and total, suitable for terminal output
    /// and `summary.md`.
    pub fn render(&self) -> String {
        let mut output = String::new();
        if self.total_calls == 0 {
            output.push_str("- (no model calls recorded)\n");
            return output;
        }
        for role in [ModelRole::Conductor, ModelRole::Manager, ModelRole::Worker] {
            if let Some(usage) = self.by_role.get(&role) {
                let _ = writeln!(
                    output,
                    "- {}: {} input / {} output tokens ({} tokens total), {} call(s), ${:.6}",
                    role.label(),
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.total_tokens(),
                    usage.calls,
                    usage.cost_usd
                );
            }
        }
        let _ = writeln!(
            output,
            "- Total: {} input / {} output tokens ({} tokens total), {} call(s), ${:.6}",
            self.total_input_tokens,
            self.total_output_tokens,
            self.total_tokens(),
            self.total_calls,
            self.total_cost_usd
        );
        output
    }
}

/// Which kind of context package was measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextTarget {
    Manager,
    Worker,
}

impl ContextTarget {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Manager => "manager package",
            Self::Worker => "worker dispatch",
        }
    }
}

/// Size of one context package and its naive full-repository baseline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextMeasurement {
    pub target: ContextTarget,
    pub item_count: u64,
    pub bytes: u64,
    pub estimated_tokens: u64,
    /// Tokens a naive full-repository context dump would have included.
    pub baseline_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_id: Option<PlanId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<StepId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
}

impl ContextMeasurement {
    pub fn new(
        target: ContextTarget,
        item_count: usize,
        bytes: usize,
        baseline_tokens: u64,
    ) -> Self {
        Self {
            target,
            item_count: item_count as u64,
            bytes: bytes as u64,
            estimated_tokens: estimate_tokens(bytes),
            baseline_tokens,
            plan_id: None,
            plan_version: None,
            step_id: None,
            attempt: None,
        }
    }

    pub fn with_plan(mut self, plan_id: PlanId, plan_version: u32) -> Self {
        self.plan_id = Some(plan_id);
        self.plan_version = Some(plan_version);
        self
    }

    pub fn with_step(mut self, step_id: StepId, attempt: u32) -> Self {
        self.step_id = Some(step_id);
        self.attempt = Some(attempt);
        self
    }

    /// Positive when curation used fewer tokens than the full-repo baseline.
    pub fn saved_tokens(&self) -> i64 {
        self.baseline_tokens as i64 - self.estimated_tokens as i64
    }

    pub fn savings_percent(&self) -> f64 {
        if self.baseline_tokens == 0 {
            0.0
        } else {
            self.saved_tokens() as f64 / self.baseline_tokens as f64 * 100.0
        }
    }

    pub fn validate(&self) -> Result<()> {
        Ok(())
    }

    pub fn render_line(&self) -> String {
        let scope = match (
            &self.plan_id,
            &self.plan_version,
            &self.step_id,
            self.attempt,
        ) {
            (Some(plan), Some(version), Some(step), Some(attempt)) => {
                format!(" plan `{plan}` v{version} step `{step}` attempt {attempt}")
            }
            (Some(plan), Some(version), None, _) => format!(" plan `{plan}` v{version}"),
            _ => String::new(),
        };
        format!(
            "- {}{}: {} item(s), {} bytes, {} estimated tokens vs {} baseline; saved {} tokens ({:.1}%)",
            self.target.label(),
            scope,
            self.item_count,
            self.bytes,
            self.estimated_tokens,
            self.baseline_tokens,
            self.saved_tokens(),
            self.savings_percent()
        )
    }
}

/// Aggregate context measurements for one session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextStats {
    pub packages: u32,
    pub manager_packages: u32,
    pub worker_dispatches: u32,
    pub items: u64,
    pub bytes: u64,
    pub estimated_tokens: u64,
    pub baseline_tokens: u64,
    pub saved_tokens: i64,
    pub savings_percent: f64,
}

impl ContextStats {
    pub fn from_measurements(measurements: &[ContextMeasurement]) -> Self {
        let mut stats = Self::default();
        for measurement in measurements {
            stats.packages = stats.packages.saturating_add(1);
            match measurement.target {
                ContextTarget::Manager => {
                    stats.manager_packages = stats.manager_packages.saturating_add(1);
                }
                ContextTarget::Worker => {
                    stats.worker_dispatches = stats.worker_dispatches.saturating_add(1);
                }
            }
            stats.items = stats.items.saturating_add(measurement.item_count);
            stats.bytes = stats.bytes.saturating_add(measurement.bytes);
            stats.estimated_tokens = stats
                .estimated_tokens
                .saturating_add(measurement.estimated_tokens);
            stats.baseline_tokens = stats
                .baseline_tokens
                .saturating_add(measurement.baseline_tokens);
        }
        stats.saved_tokens = stats.baseline_tokens as i64 - stats.estimated_tokens as i64;
        stats.savings_percent = if stats.baseline_tokens == 0 {
            0.0
        } else {
            stats.saved_tokens as f64 / stats.baseline_tokens as f64 * 100.0
        };
        stats
    }

    pub fn render(&self, measurements: &[ContextMeasurement]) -> String {
        let mut output = String::new();
        if self.packages == 0 {
            output.push_str("- (no context packages measured)\n");
            return output;
        }
        output.push_str(&format!(
            "- Totals: {} package(s) ({} manager, {} worker), {} item(s), {} bytes, {} estimated tokens vs {} baseline tokens; saved {} tokens ({:.1}%)\n",
            self.packages,
            self.manager_packages,
            self.worker_dispatches,
            self.items,
            self.bytes,
            self.estimated_tokens,
            self.baseline_tokens,
            self.saved_tokens,
            self.savings_percent
        ));
        for measurement in measurements {
            output.push_str(&measurement.render_line());
            output.push('\n');
        }
        output
    }
}
