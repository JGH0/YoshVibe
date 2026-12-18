//! Audit output derived from the append-only session event log.
//!
//! Plan decisions (`plan_approved`, `plan_changes_requested`, `plan_rejected`)
//! are already authoritative events. Scope enforcement details are attached to
//! verification results by the Conductor. This module turns both into stable,
//! human-readable and JSON-serialisable audit entries without introducing a
//! second mutable source of truth.

use std::fmt::Write as _;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::contract::Contract;
use crate::error::Result;
use crate::ids::{EventId, PlanId, SessionId};
use crate::model::{ApprovalDecision, EventType, PlanApproval, SessionEvent};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditKind {
    PlanApproved,
    PlanChangesRequested,
    PlanRejected,
    ScopeEnforced,
}

impl AuditKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PlanApproved => "plan_approved",
            Self::PlanChangesRequested => "plan_changes_requested",
            Self::PlanRejected => "plan_rejected",
            Self::ScopeEnforced => "scope_enforced",
        }
    }
}

/// One audit record derived from a session event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub event_id: EventId,
    pub timestamp: DateTime<Utc>,
    pub kind: AuditKind,
    pub summary: String,
    pub details: Value,
}

impl AuditEntry {
    pub fn render_line(&self) -> String {
        format!(
            "- [{}] {} {}: {}",
            self.event_id,
            self.timestamp.to_rfc3339(),
            self.kind.as_str(),
            self.summary
        )
    }
}

/// Derive audit entries for plan approvals/decisions and scope enforcement.
pub fn audit_entries(events: &[SessionEvent]) -> Result<Vec<AuditEntry>> {
    let mut entries = Vec::new();
    for event in events {
        match event.event_type {
            EventType::PlanApproved | EventType::PlanChangesRequested | EventType::PlanRejected => {
                let approval = PlanApproval::from_json_value(&event.payload)?;
                let kind = match approval.decision {
                    ApprovalDecision::Approved => AuditKind::PlanApproved,
                    ApprovalDecision::ChangesRequested => AuditKind::PlanChangesRequested,
                    ApprovalDecision::Rejected => AuditKind::PlanRejected,
                };
                let decision = match approval.decision {
                    ApprovalDecision::Approved => "approved",
                    ApprovalDecision::ChangesRequested => "changes_requested",
                    ApprovalDecision::Rejected => "rejected",
                };
                let mut summary = format!(
                    "plan `{}` v{} decision={}",
                    approval.plan_id, approval.plan_version, decision
                );
                if let Some(feedback) = &approval.feedback {
                    let _ = write!(summary, " feedback={feedback:?}");
                }
                if let Some(approved_at) = approval.approved_at {
                    let _ = write!(summary, " approved_at={}", approved_at.to_rfc3339());
                }
                entries.push(AuditEntry {
                    event_id: event.event_id.clone(),
                    timestamp: event.timestamp,
                    kind,
                    summary,
                    details: json!({
                        "decision": decision,
                        "plan_id": approval.plan_id,
                        "plan_version": approval.plan_version,
                        "feedback": approval.feedback,
                        "approved_at": approval.approved_at.map(|time| time.to_rfc3339()),
                    }),
                });
            }
            EventType::VerificationResult => {
                if let Some(scope) = event.payload.get("scope") {
                    entries.push(scope_audit_entry(event, scope));
                }
            }
            _ => {}
        }
    }
    Ok(entries)
}

fn scope_audit_entry(event: &SessionEvent, scope: &Value) -> AuditEntry {
    let allowed = scope
        .get("allowed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let step = event
        .payload
        .get("step_id")
        .and_then(Value::as_str)
        .unwrap_or("?");
    let attempt = event
        .payload
        .get("attempt")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let checks = scope
        .get("checks")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let summary = if allowed {
        let paths: Vec<String> = checks
            .iter()
            .filter(|check| check.get("allowed").and_then(Value::as_bool) == Some(true))
            .filter_map(|check| check.get("path").and_then(Value::as_str))
            .map(ToOwned::to_owned)
            .collect();
        if paths.is_empty() {
            format!("step `{step}` attempt {attempt}: no file changes requested (allowed)")
        } else {
            format!(
                "step `{step}` attempt {attempt}: allowed {} change(s): {}",
                paths.len(),
                paths.join(", ")
            )
        }
    } else {
        let violations: Vec<String> = checks
            .iter()
            .filter(|check| check.get("allowed").and_then(Value::as_bool) == Some(false))
            .map(|check| {
                let path = check.get("path").and_then(Value::as_str).unwrap_or("?");
                let reason = check
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("outside approved edit scope");
                format!("{path} ({reason})")
            })
            .collect();
        if violations.is_empty() {
            format!("step `{step}` attempt {attempt}: DENIED; no files written")
        } else {
            format!(
                "step `{step}` attempt {attempt}: DENIED {} change(s): {}; no files written",
                violations.len(),
                violations.join(", ")
            )
        }
    };

    AuditEntry {
        event_id: event.event_id.clone(),
        timestamp: event.timestamp,
        kind: AuditKind::ScopeEnforced,
        summary,
        details: json!({
            "allowed": allowed,
            "step_id": event.payload.get("step_id"),
            "plan_id": event.payload.get("plan_id"),
            "plan_version": event.payload.get("plan_version"),
            "attempt": event.payload.get("attempt"),
            "scope": scope,
            "verification_passed": event.payload.get("passed"),
        }),
    }
}

/// Plain-text audit report lines without a session header.
pub fn format_audit_entries(entries: &[AuditEntry]) -> String {
    let mut output = String::new();
    if entries.is_empty() {
        output.push_str("- (no plan decisions or scope enforcement recorded)\n");
        return output;
    }
    for entry in entries {
        output.push_str(&entry.render_line());
        output.push('\n');
    }
    output
}

/// Plain-text audit report for one session.
pub fn format_audit_report(session_id: &SessionId, entries: &[AuditEntry]) -> String {
    let mut output = format!("Audit report for session {session_id}\n");
    output.push_str(&format_audit_entries(entries));
    output
}

/// Lookup helper for callers that only need a plan reference from details.
pub fn entry_plan_ref(entry: &AuditEntry) -> Option<(PlanId, u32)> {
    let plan_id = entry
        .details
        .get("plan_id")
        .and_then(Value::as_str)
        .map(PlanId::from)?;
    let version = entry.details.get("plan_version").and_then(Value::as_u64)? as u32;
    Some((plan_id, version))
}
