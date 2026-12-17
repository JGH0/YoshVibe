//! Message contracts mirroring `spec/schemas/`.
//!
//! The structs are deliberately faithful to the schemas: field names, required
//! nullable fields, and closed objects all match. Schema validation remains the
//! authority; [`Contract::validate_semantics`] adds rules that JSON Schema cannot
//! express.

use std::collections::{HashSet, VecDeque};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contract::Contract;
use crate::error::{Error, Result};
use crate::ids::{EventId, PlanId, PlanRef, QuestionId, SessionId, StepId, TaskId};

// ---------------------------------------------------------------------------
// Shared enums
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextItemKind {
    Text,
    File,
    Symbol,
    Artifact,
    Constraint,
}

impl ContextItemKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::File => "file",
            Self::Symbol => "symbol",
            Self::Artifact => "artifact",
            Self::Constraint => "constraint",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttemptOutcome {
    Success,
    Failed,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanningStatus {
    PlansProposed,
    InsufficientInformation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelHint {
    Default,
    Low,
    Intermediate,
    Strong,
}

impl ModelHint {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Low => "low",
            Self::Intermediate => "intermediate",
            Self::Strong => "strong",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerifyMode {
    Mechanical,
    Manager,
    Both,
}

impl VerifyMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mechanical => "mechanical",
            Self::Manager => "manager",
            Self::Both => "both",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    Approved,
    ChangesRequested,
    Rejected,
}

// ---------------------------------------------------------------------------
// Chat types
// ---------------------------------------------------------------------------

/// The role of a message in a chat conversation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    #[default]
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub const fn label(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// A message in a chat conversation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenCount>,
}

/// Token count for a single message.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenCount {
    pub input: u32,
    pub output: u32,
    pub role: Role,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchContextKind {
    File,
    Symbol,
    Note,
    Artifact,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerStatus {
    Success,
    Failed,
    NeedsContext,
    NeedsHuman,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscalationKind {
    Replan,
    ExtendContext,
    VerifyJudgment,
    AssumptionInvalidated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventType {
    TaskReceived,
    ContextAdded,
    PlanningRequested,
    PlanningResult,
    PlanApproved,
    PlanChangesRequested,
    PlanRejected,
    WorkerDispatched,
    WorkerResult,
    VerificationResult,
    Escalation,
    HumanQuestion,
    HumanAnswer,
    StepStateChanged,
    SessionPaused,
    SessionResumed,
    SessionCompleted,
}

impl EventType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TaskReceived => "task_received",
            Self::ContextAdded => "context_added",
            Self::PlanningRequested => "planning_requested",
            Self::PlanningResult => "planning_result",
            Self::PlanApproved => "plan_approved",
            Self::PlanChangesRequested => "plan_changes_requested",
            Self::PlanRejected => "plan_rejected",
            Self::WorkerDispatched => "worker_dispatched",
            Self::WorkerResult => "worker_result",
            Self::VerificationResult => "verification_result",
            Self::Escalation => "escalation",
            Self::HumanQuestion => "human_question",
            Self::HumanAnswer => "human_answer",
            Self::StepStateChanged => "step_state_changed",
            Self::SessionPaused => "session_paused",
            Self::SessionResumed => "session_resumed",
            Self::SessionCompleted => "session_completed",
        }
    }
}

// ---------------------------------------------------------------------------
// Task
// ---------------------------------------------------------------------------

/// Raw user request plus task/session/repository metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub task_id: TaskId,
    pub text: String,
    pub repo_root: String,
    pub session_id: SessionId,
    pub attachments: Vec<String>,
}

// ---------------------------------------------------------------------------
// PlanRequest
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextItem {
    pub kind: ContextItemKind,
    #[serde(rename = "ref", default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    pub label: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorAttempt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<StepId>,
    pub summary: String,
    pub outcome: AttemptOutcome,
}

/// Conductor-to-Manager planning request with curated context.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    pub task_id: TaskId,
    pub session_id: SessionId,
    pub goal: String,
    pub context_package: Vec<ContextItem>,
    pub constraints: Vec<String>,
    pub prior_attempts: Vec<PriorAttempt>,
}

// ---------------------------------------------------------------------------
// PlanningResult
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditScope {
    pub allow_edit: Vec<String>,
    pub deny_edit: Vec<String>,
}

/// One resolvable reference the Conductor materialises for a Worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContextRef {
    File {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lines: Option<[u32; 2]>,
    },
    Symbol {
        path: String,
        name: String,
    },
    Note {
        text: String,
    },
    Artifact {
        #[serde(rename = "ref")]
        reference: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanStep {
    pub id: StepId,
    pub worker_task: String,
    pub worker_model_hint: ModelHint,
    pub context_refs: Vec<ContextRef>,
    pub done_when: String,
    pub verify: VerifyMode,
    pub verification_criterion: String,
    /// Optional structured shell command the Conductor runs deterministically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_command: Option<String>,
    pub depends_on: Vec<StepId>,
    pub max_retries: u8,
    pub scope: EditScope,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenQuestion {
    pub id: String,
    pub text: String,
    pub blocking: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub plan_id: PlanId,
    pub version: u32,
    pub title: String,
    pub summary: String,
    pub goal: String,
    pub approach: String,
    pub steps: Vec<PlanStep>,
    pub assumptions: Vec<String>,
    pub risks: Vec<String>,
    pub advantages: Vec<String>,
    pub disadvantages: Vec<String>,
    pub open_questions: Vec<OpenQuestion>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recommendation {
    pub plan_id: PlanId,
    pub reasoning: String,
}

/// Manager-to-Conductor planning result: zero, one, or multiple plans.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanningResult {
    pub task_id: TaskId,
    pub status: PlanningStatus,
    pub plans: Vec<Plan>,
    pub recommendation: Option<Recommendation>,
    pub blocker: Option<String>,
    pub missing_information: Vec<String>,
}

// ---------------------------------------------------------------------------
// PlanApproval
// ---------------------------------------------------------------------------

/// Human decision recorded against one exact plan ID and version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanApproval {
    pub task_id: TaskId,
    pub plan_id: PlanId,
    pub plan_version: u32,
    pub decision: ApprovalDecision,
    pub feedback: Option<String>,
    pub approved_at: Option<DateTime<Utc>>,
}

impl PlanApproval {
    pub fn plan_ref(&self) -> PlanRef {
        PlanRef {
            plan_id: self.plan_id.clone(),
            version: self.plan_version,
        }
    }
}

// ---------------------------------------------------------------------------
// WorkerDispatch
// ---------------------------------------------------------------------------

/// Materialised context item sent to a Worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispatchContext {
    pub kind: DispatchContextKind,
    #[serde(rename = "ref", default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lines: Option<Vec<u32>>,
    pub content: String,
}

/// Conductor-to-Worker task for one approved step.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerDispatch {
    pub task_id: TaskId,
    pub session_id: SessionId,
    pub plan_id: PlanId,
    pub plan_version: u32,
    pub step_id: StepId,
    pub attempt: u32,
    pub worker_task: String,
    pub context: Vec<DispatchContext>,
    pub done_when: String,
    pub verification_criterion: String,
    pub scope: EditScope,
}

// ---------------------------------------------------------------------------
// WorkerResult
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckRun {
    pub command: String,
    pub exit_code: i64,
    pub output_tail: String,
}

/// One machine-checkable file change returned by a Worker.
///
/// `content: Some(text)` writes the complete new file contents;
/// `content: None` deletes the file. Paths are repository-relative and are
/// validated against the approved edit scope before anything is written.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileChange {
    pub path: String,
    pub content: Option<String>,
}

/// Worker-to-Conductor result. A `success` status is not proof of completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResult {
    pub task_id: TaskId,
    pub plan_id: PlanId,
    pub plan_version: u32,
    pub step_id: StepId,
    /// Correlates the result to the dispatch's session when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
    /// Correlates the result to the dispatch attempt when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    pub status: WorkerStatus,
    pub summary: String,
    pub diff: String,
    /// Structured file changes. Empty when the Worker made no file changes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changes: Vec<FileChange>,
    pub checks_run: Vec<CheckRun>,
    pub context_request: Option<String>,
    pub question: Option<String>,
    pub error: Option<String>,
}

// ---------------------------------------------------------------------------
// Escalation
// ---------------------------------------------------------------------------

/// Conductor-to-Manager escalation for replanning or deeper judgment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Escalation {
    pub task_id: TaskId,
    pub plan_id: PlanId,
    pub plan_version: u32,
    pub kind: EscalationKind,
    pub trigger: String,
    pub step_id: Option<StepId>,
    pub evidence: Vec<Value>,
    pub proposal: Option<String>,
}

// ---------------------------------------------------------------------------
// HumanQuestion
// ---------------------------------------------------------------------------

/// Question routed to the human through the Conductor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumanQuestion {
    pub question_id: QuestionId,
    pub task_id: TaskId,
    pub text: String,
    pub blocking: bool,
    pub context: String,
    pub options: Vec<String>,
}

// ---------------------------------------------------------------------------
// SessionEvent
// ---------------------------------------------------------------------------

/// Append-only session log entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionEvent {
    pub event_id: EventId,
    pub session_id: SessionId,
    pub timestamp: DateTime<Utc>,
    #[serde(rename = "type")]
    pub event_type: EventType,
    pub payload: Value,
}

// ---------------------------------------------------------------------------
// Semantic helpers
// ---------------------------------------------------------------------------

fn fail(contract: &'static str, message: impl Into<String>) -> Error {
    Error::semantic(contract, message)
}

fn is_blank(value: &str) -> bool {
    value.trim().is_empty()
}

fn require_blank_free(contract: &'static str, field: &str, value: &str) -> Result<()> {
    if is_blank(value) {
        Err(fail(contract, format!("{field} must not be blank")))
    } else {
        Ok(())
    }
}

fn require_all_blank_free(contract: &'static str, field: &str, items: &[String]) -> Result<()> {
    for (index, item) in items.iter().enumerate() {
        if is_blank(item) {
            return Err(fail(
                contract,
                format!("{field}[{index}] must not be blank"),
            ));
        }
    }
    Ok(())
}

fn require_optional_blank_free(
    contract: &'static str,
    field: &str,
    value: &Option<String>,
) -> Result<()> {
    if let Some(value) = value {
        require_blank_free(contract, field, value)?;
    }
    Ok(())
}

/// Step IDs must match the schema pattern and be safe in diagnostics.
fn step_id_is_valid(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn validate_scope(contract: &'static str, scope: &EditScope, field: &str) -> Result<()> {
    for (index, path) in scope.allow_edit.iter().enumerate() {
        if is_blank(path) {
            return Err(fail(
                contract,
                format!("{field}.allow_edit[{index}] must not be blank"),
            ));
        }
    }
    for (index, path) in scope.deny_edit.iter().enumerate() {
        if is_blank(path) {
            return Err(fail(
                contract,
                format!("{field}.deny_edit[{index}] must not be blank"),
            ));
        }
    }
    for allowed in &scope.allow_edit {
        if scope.deny_edit.iter().any(|denied| denied == allowed) {
            return Err(fail(
                contract,
                format!("{field}: `{allowed}` is both allowed and denied"),
            ));
        }
    }
    Ok(())
}

fn validate_context_ref(contract: &'static str, field: &str, reference: &ContextRef) -> Result<()> {
    match reference {
        ContextRef::File { path, lines } => {
            require_blank_free(contract, &format!("{field}.path"), path)?;
            if let Some([start, end]) = lines {
                if *start < 1 || *end < 1 {
                    return Err(fail(contract, format!("{field}.lines must be positive")));
                }
                if start > end {
                    return Err(fail(
                        contract,
                        format!("{field}.lines start must not exceed end"),
                    ));
                }
            }
        }
        ContextRef::Symbol { path, name } => {
            require_blank_free(contract, &format!("{field}.path"), path)?;
            require_blank_free(contract, &format!("{field}.name"), name)?;
        }
        ContextRef::Note { text } => {
            require_blank_free(contract, &format!("{field}.text"), text)?;
        }
        ContextRef::Artifact { reference } => {
            require_blank_free(contract, &format!("{field}.ref"), reference)?;
        }
    }
    Ok(())
}

/// Return a plan's steps in deterministic topological order.
///
/// A step appears only after every step it depends on. Ties between independent
/// ready steps preserve the order in which the plan listed them, so ordering is
/// stable across runs.
pub fn ordered_steps(plan: &Plan) -> Result<Vec<&PlanStep>> {
    let known: HashSet<&str> = plan.steps.iter().map(|step| step.id.as_str()).collect();
    for step in &plan.steps {
        for dependency in &step.depends_on {
            if !known.contains(dependency.as_str()) {
                return Err(Error::Invalid(format!(
                    "step `{}` depends on unknown step `{dependency}`",
                    step.id
                )));
            }
        }
    }

    let mut ordered = Vec::with_capacity(plan.steps.len());
    let mut placed: HashSet<&str> = HashSet::with_capacity(plan.steps.len());
    while ordered.len() < plan.steps.len() {
        let mut progressed = false;
        for step in &plan.steps {
            if placed.contains(step.id.as_str()) {
                continue;
            }
            if step
                .depends_on
                .iter()
                .all(|dependency| placed.contains(dependency.as_str()))
            {
                placed.insert(step.id.as_str());
                ordered.push(step);
                progressed = true;
            }
        }
        if !progressed {
            let blocked: Vec<&str> = plan
                .steps
                .iter()
                .filter(|step| !placed.contains(step.id.as_str()))
                .map(|step| step.id.as_str())
                .collect();
            return Err(Error::Invalid(format!(
                "dependency cycle involving steps: {}",
                blocked.join(", ")
            )));
        }
    }
    Ok(ordered)
}

/// Returns a comma-separated list of steps participating in a dependency cycle.
fn find_dependency_cycle(steps: &[PlanStep]) -> Option<String> {
    let index: std::collections::HashMap<&str, usize> = steps
        .iter()
        .enumerate()
        .map(|(index, step)| (step.id.as_str(), index))
        .collect();

    let mut indegree = vec![0usize; steps.len()];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); steps.len()];

    for (step_index, step) in steps.iter().enumerate() {
        for dependency in &step.depends_on {
            if let Some(&dependency_index) = index.get(dependency.as_str()) {
                dependents[dependency_index].push(step_index);
                indegree[step_index] += 1;
            }
        }
    }

    let mut queue: VecDeque<usize> = (0..steps.len()).filter(|&i| indegree[i] == 0).collect();
    let mut resolved = 0usize;
    while let Some(step_index) = queue.pop_front() {
        resolved += 1;
        for &dependent in &dependents[step_index] {
            indegree[dependent] -= 1;
            if indegree[dependent] == 0 {
                queue.push_back(dependent);
            }
        }
    }

    if resolved == steps.len() {
        None
    } else {
        let involved: Vec<&str> = steps
            .iter()
            .enumerate()
            .filter(|(index, _)| indegree[*index] > 0)
            .map(|(_, step)| step.id.as_str())
            .collect();
        Some(involved.join(", "))
    }
}

fn validate_plan(contract: &'static str, plan: &Plan) -> Result<()> {
    require_blank_free(contract, "plan.title", &plan.title)?;
    require_blank_free(contract, "plan.summary", &plan.summary)?;
    require_blank_free(contract, "plan.goal", &plan.goal)?;
    require_blank_free(contract, "plan.approach", &plan.approach)?;
    require_all_blank_free(contract, "plan.assumptions", &plan.assumptions)?;
    require_all_blank_free(contract, "plan.risks", &plan.risks)?;
    require_all_blank_free(contract, "plan.advantages", &plan.advantages)?;
    require_all_blank_free(contract, "plan.disadvantages", &plan.disadvantages)?;

    let mut step_ids: HashSet<&str> = HashSet::new();
    for (index, step) in plan.steps.iter().enumerate() {
        if !step_id_is_valid(step.id.as_str()) {
            return Err(fail(
                contract,
                format!("steps[{index}].id `{}` is not a valid step id", step.id),
            ));
        }
        if !step_ids.insert(step.id.as_str()) {
            return Err(fail(contract, format!("duplicate step id `{}`", step.id)));
        }
        require_blank_free(contract, "step.worker_task", &step.worker_task)?;
        require_blank_free(contract, "step.done_when", &step.done_when)?;
        require_blank_free(
            contract,
            "step.verification_criterion",
            &step.verification_criterion,
        )?;
        if let Some(command) = &step.verification_command {
            require_blank_free(contract, "step.verification_command", command)?;
        }
        if step.max_retries > 5 {
            return Err(fail(
                contract,
                format!("step `{}` max_retries exceeds 5", step.id),
            ));
        }
        for (ref_index, reference) in step.context_refs.iter().enumerate() {
            validate_context_ref(
                contract,
                &format!("steps[{index}].context_refs[{ref_index}]"),
                reference,
            )?;
        }
        validate_scope(contract, &step.scope, &format!("steps[{index}].scope"))?;
        if step
            .depends_on
            .iter()
            .any(|dependency| dependency == &step.id)
        {
            return Err(fail(
                contract,
                format!("step `{}` depends on itself", step.id),
            ));
        }
    }

    for step in &plan.steps {
        for dependency in &step.depends_on {
            if !step_ids.contains(dependency.as_str()) {
                return Err(fail(
                    contract,
                    format!(
                        "step `{}` depends on unknown step `{}`",
                        step.id, dependency
                    ),
                ));
            }
        }
    }

    if let Some(cycle) = find_dependency_cycle(&plan.steps) {
        return Err(fail(
            contract,
            format!("dependency cycle involving steps: {cycle}"),
        ));
    }

    let mut question_ids: HashSet<&str> = HashSet::new();
    for question in &plan.open_questions {
        require_blank_free(contract, "open_questions[].id", &question.id)?;
        require_blank_free(contract, "open_questions[].text", &question.text)?;
        if !question_ids.insert(question.id.as_str()) {
            return Err(fail(
                contract,
                format!("duplicate open question id `{}`", question.id),
            ));
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Contract implementations
// ---------------------------------------------------------------------------

impl Contract for Task {
    const NAME: &'static str = "Task";
    const SCHEMA: &'static str = include_str!("../spec/schemas/task.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        require_blank_free(Self::NAME, "text", &self.text)?;
        require_blank_free(Self::NAME, "repo_root", &self.repo_root)?;
        require_all_blank_free(Self::NAME, "attachments", &self.attachments)
    }
}

impl Contract for PlanRequest {
    const NAME: &'static str = "PlanRequest";
    const SCHEMA: &'static str = include_str!("../spec/schemas/plan-request.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        require_blank_free(Self::NAME, "goal", &self.goal)?;
        require_all_blank_free(Self::NAME, "constraints", &self.constraints)?;

        for (index, item) in self.context_package.iter().enumerate() {
            require_blank_free(
                Self::NAME,
                &format!("context_package[{index}].label"),
                &item.label,
            )?;
            if matches!(item.kind, ContextItemKind::File | ContextItemKind::Symbol) {
                match item.reference.as_deref() {
                    Some(reference) if !is_blank(reference) => {}
                    _ => {
                        return Err(fail(
                            Self::NAME,
                            format!(
                                "context_package[{index}] of kind {:?} requires a ref",
                                item.kind
                            ),
                        ));
                    }
                }
            }
        }

        for (index, attempt) in self.prior_attempts.iter().enumerate() {
            require_blank_free(
                Self::NAME,
                &format!("prior_attempts[{index}].summary"),
                &attempt.summary,
            )?;
            if let Some(step_id) = &attempt.step_id {
                if !step_id_is_valid(step_id.as_str()) {
                    return Err(fail(
                        Self::NAME,
                        format!("prior_attempts[{index}] has invalid step id `{step_id}`"),
                    ));
                }
            }
        }

        Ok(())
    }
}

impl Contract for PlanningResult {
    const NAME: &'static str = "PlanningResult";
    const SCHEMA: &'static str = include_str!("../spec/schemas/planning-result.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        match self.status {
            PlanningStatus::PlansProposed => {
                if self.plans.is_empty() {
                    return Err(fail(
                        Self::NAME,
                        "status `plans_proposed` requires at least one plan",
                    ));
                }
                if self.blocker.is_some() {
                    return Err(fail(
                        Self::NAME,
                        "blocker must be null when plans are proposed",
                    ));
                }
            }
            PlanningStatus::InsufficientInformation => {
                if !self.plans.is_empty() {
                    return Err(fail(
                        Self::NAME,
                        "status `insufficient_information` must not include plans",
                    ));
                }
                match self.blocker.as_deref() {
                    Some(blocker) if !is_blank(blocker) => {}
                    _ => {
                        return Err(fail(
                            Self::NAME,
                            "status `insufficient_information` requires a non-blank blocker",
                        ));
                    }
                }
                if self.recommendation.is_some() {
                    return Err(fail(
                        Self::NAME,
                        "status `insufficient_information` must not include a recommendation",
                    ));
                }
            }
        }

        require_optional_blank_free(Self::NAME, "blocker", &self.blocker)?;
        require_all_blank_free(Self::NAME, "missing_information", &self.missing_information)?;

        let mut plan_ids: HashSet<&str> = HashSet::new();
        for plan in &self.plans {
            if !plan_ids.insert(plan.plan_id.as_str()) {
                return Err(fail(
                    Self::NAME,
                    format!("duplicate plan id `{}`", plan.plan_id),
                ));
            }
            validate_plan(Self::NAME, plan)?;
        }

        if let Some(recommendation) = &self.recommendation {
            require_blank_free(
                Self::NAME,
                "recommendation.reasoning",
                &recommendation.reasoning,
            )?;
            if !self
                .plans
                .iter()
                .any(|plan| plan.plan_id == recommendation.plan_id)
            {
                return Err(fail(
                    Self::NAME,
                    format!(
                        "recommendation refers to unknown plan `{}`",
                        recommendation.plan_id
                    ),
                ));
            }
        }

        Ok(())
    }
}

impl Contract for PlanApproval {
    const NAME: &'static str = "PlanApproval";
    const SCHEMA: &'static str = include_str!("../spec/schemas/plan-approval.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        require_optional_blank_free(Self::NAME, "feedback", &self.feedback)?;

        match self.decision {
            ApprovalDecision::Approved => {
                if self.approved_at.is_none() {
                    return Err(fail(Self::NAME, "decision `approved` requires approved_at"));
                }
            }
            ApprovalDecision::ChangesRequested | ApprovalDecision::Rejected => {
                if self.approved_at.is_some() {
                    return Err(fail(
                        Self::NAME,
                        "only decision `approved` may set approved_at",
                    ));
                }
                match self.feedback.as_deref() {
                    Some(feedback) if !is_blank(feedback) => {}
                    _ => {
                        return Err(fail(
                            Self::NAME,
                            "requesting changes or rejecting requires feedback",
                        ));
                    }
                }
            }
        }

        Ok(())
    }
}

impl Contract for WorkerDispatch {
    const NAME: &'static str = "WorkerDispatch";
    const SCHEMA: &'static str = include_str!("../spec/schemas/worker-dispatch.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        if !step_id_is_valid(self.step_id.as_str()) {
            return Err(fail(
                Self::NAME,
                format!("invalid step id `{}`", self.step_id),
            ));
        }
        require_blank_free(Self::NAME, "worker_task", &self.worker_task)?;
        require_blank_free(Self::NAME, "done_when", &self.done_when)?;
        require_blank_free(
            Self::NAME,
            "verification_criterion",
            &self.verification_criterion,
        )?;
        validate_scope(Self::NAME, &self.scope, "scope")?;

        for (index, item) in self.context.iter().enumerate() {
            let field = format!("context[{index}]");
            match item.kind {
                DispatchContextKind::File | DispatchContextKind::Symbol => {
                    match item.path.as_deref() {
                        Some(path) if !is_blank(path) => {}
                        _ => {
                            return Err(fail(
                                Self::NAME,
                                format!("{field} of kind {:?} requires a path", item.kind),
                            ));
                        }
                    }
                }
                DispatchContextKind::Artifact => match item.reference.as_deref() {
                    Some(reference) if !is_blank(reference) => {}
                    _ => {
                        return Err(fail(
                            Self::NAME,
                            format!("{field} of kind `artifact` requires a ref"),
                        ));
                    }
                },
                DispatchContextKind::Note => {
                    require_blank_free(Self::NAME, &format!("{field}.content"), &item.content)?;
                }
            }

            if let Some(lines) = &item.lines {
                if lines.len() != 2 {
                    return Err(fail(
                        Self::NAME,
                        format!("{field}.lines must contain exactly two line numbers"),
                    ));
                }
                if lines[0] < 1 || lines[1] < 1 {
                    return Err(fail(Self::NAME, format!("{field}.lines must be positive")));
                }
                if lines[0] > lines[1] {
                    return Err(fail(
                        Self::NAME,
                        format!("{field}.lines start must not exceed end"),
                    ));
                }
            }
        }

        Ok(())
    }
}

impl Contract for WorkerResult {
    const NAME: &'static str = "WorkerResult";
    const SCHEMA: &'static str = include_str!("../spec/schemas/worker-result.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        if !step_id_is_valid(self.step_id.as_str()) {
            return Err(fail(
                Self::NAME,
                format!("invalid step id `{}`", self.step_id),
            ));
        }
        require_blank_free(Self::NAME, "summary", &self.summary)?;
        require_optional_blank_free(Self::NAME, "context_request", &self.context_request)?;
        require_optional_blank_free(Self::NAME, "question", &self.question)?;
        require_optional_blank_free(Self::NAME, "error", &self.error)?;

        if let Some(session_id) = &self.session_id {
            if is_blank(session_id.as_str()) {
                return Err(fail(Self::NAME, "session_id must not be blank"));
            }
        }
        if let Some(attempt) = self.attempt {
            if attempt == 0 {
                return Err(fail(Self::NAME, "attempt must be at least 1"));
            }
        }

        let mut changed_paths: HashSet<&str> = HashSet::new();
        for (index, change) in self.changes.iter().enumerate() {
            let path = change.path.as_str();
            if is_blank(path) {
                return Err(fail(
                    Self::NAME,
                    format!("changes[{index}].path must not be blank"),
                ));
            }
            if !is_relative_safe_path(path) {
                return Err(fail(
                    Self::NAME,
                    format!(
                        "changes[{index}].path `{path}` must be a repository-relative path without `..`"
                    ),
                ));
            }
            if !changed_paths.insert(path) {
                return Err(fail(Self::NAME, format!("duplicate change path `{path}`")));
            }
        }

        for (index, check) in self.checks_run.iter().enumerate() {
            require_blank_free(
                Self::NAME,
                &format!("checks_run[{index}].command"),
                &check.command,
            )?;
        }

        match self.status {
            WorkerStatus::Success => {
                if self.error.is_some() {
                    return Err(fail(
                        Self::NAME,
                        "status `success` must not include an error",
                    ));
                }
                if self.context_request.is_some() {
                    return Err(fail(
                        Self::NAME,
                        "status `success` must not include a context_request",
                    ));
                }
                if self.question.is_some() {
                    return Err(fail(
                        Self::NAME,
                        "status `success` must not include a question",
                    ));
                }
            }
            WorkerStatus::Failed | WorkerStatus::Blocked => {
                if self.error.as_deref().is_none_or(is_blank) {
                    return Err(fail(
                        Self::NAME,
                        format!("status `{}` requires a non-blank error", self.status_name()),
                    ));
                }
            }
            WorkerStatus::NeedsContext => {
                if self.context_request.as_deref().is_none_or(is_blank) {
                    return Err(fail(
                        Self::NAME,
                        "status `needs_context` requires a non-blank context_request",
                    ));
                }
            }
            WorkerStatus::NeedsHuman => {
                if self.question.as_deref().is_none_or(is_blank) {
                    return Err(fail(
                        Self::NAME,
                        "status `needs_human` requires a non-blank question",
                    ));
                }
            }
        }

        Ok(())
    }
}

impl WorkerResult {
    fn status_name(&self) -> &'static str {
        match self.status {
            WorkerStatus::Success => "success",
            WorkerStatus::Failed => "failed",
            WorkerStatus::NeedsContext => "needs_context",
            WorkerStatus::NeedsHuman => "needs_human",
            WorkerStatus::Blocked => "blocked",
        }
    }

    /// Validate that this result correlates to the exact dispatch it answers.
    ///
    /// The session/attempt fields are required by newly produced results but
    /// remain optional in the schema so older stored events still validate.
    pub fn validate_for_dispatch(&self, dispatch: &WorkerDispatch) -> Result<()> {
        if self.task_id != dispatch.task_id {
            return Err(fail(
                Self::NAME,
                format!(
                    "result task_id `{}` does not match dispatch task_id `{}`",
                    self.task_id, dispatch.task_id
                ),
            ));
        }
        if self.plan_id != dispatch.plan_id || self.plan_version != dispatch.plan_version {
            return Err(fail(
                Self::NAME,
                format!(
                    "result plan `{}` v{} does not match dispatch plan `{}` v{}",
                    self.plan_id, self.plan_version, dispatch.plan_id, dispatch.plan_version
                ),
            ));
        }
        if self.step_id != dispatch.step_id {
            return Err(fail(
                Self::NAME,
                format!(
                    "result step_id `{}` does not match dispatch step_id `{}`",
                    self.step_id, dispatch.step_id
                ),
            ));
        }
        if let Some(session_id) = &self.session_id {
            if *session_id != dispatch.session_id {
                return Err(fail(
                    Self::NAME,
                    format!(
                        "result session_id `{session_id}` does not match dispatch session_id `{}`",
                        dispatch.session_id
                    ),
                ));
            }
        }
        if let Some(attempt) = self.attempt {
            if attempt != dispatch.attempt {
                return Err(fail(
                    Self::NAME,
                    format!(
                        "result attempt {attempt} does not match dispatch attempt {}",
                        dispatch.attempt
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Whether the result passed protocol correlation and may be logged.
    pub fn validate_result_for_dispatch(&self, dispatch: &WorkerDispatch) -> Result<()> {
        self.validate()?;
        self.validate_for_dispatch(dispatch)
    }
}

/// Whether a path is relative and cannot escape its repository root.
fn is_relative_safe_path(path: &str) -> bool {
    let path = path.trim();
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    // Treat backslashes as separators for traversal checks, even on Unix.
    let normalised = path.replace('\\', "/");
    let mut has_component = false;
    for component in normalised.split('/') {
        match component {
            "" | "." => continue,
            ".." => return false,
            _ => has_component = true,
        }
    }
    has_component
}

impl PlanStep {
    /// The deterministic shell command for this step, preferring the
    /// structured field and falling back to the criterion for older plans.
    pub fn verification_command(&self) -> Option<&str> {
        self.verification_command
            .as_deref()
            .map(str::trim)
            .filter(|command| !command.is_empty())
            .or_else(|| {
                let criterion = self.verification_criterion.trim();
                (!criterion.is_empty()).then_some(criterion)
            })
    }
}

impl Contract for Escalation {
    const NAME: &'static str = "Escalation";
    const SCHEMA: &'static str = include_str!("../spec/schemas/escalation.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        require_blank_free(Self::NAME, "trigger", &self.trigger)?;
        require_optional_blank_free(Self::NAME, "proposal", &self.proposal)?;
        if let Some(step_id) = &self.step_id {
            if !step_id_is_valid(step_id.as_str()) {
                return Err(fail(Self::NAME, format!("invalid step id `{step_id}`")));
            }
        }

        if matches!(
            self.kind,
            EscalationKind::Replan
                | EscalationKind::VerifyJudgment
                | EscalationKind::AssumptionInvalidated
        ) && self.evidence.is_empty()
        {
            return Err(fail(
                Self::NAME,
                format!("escalation kind `{:?}` requires evidence", self.kind),
            ));
        }

        for (index, evidence) in self.evidence.iter().enumerate() {
            match evidence {
                Value::Object(map) if !map.is_empty() => {}
                _ => {
                    return Err(fail(
                        Self::NAME,
                        format!("evidence[{index}] must be a non-empty object"),
                    ));
                }
            }
        }

        Ok(())
    }
}

impl Contract for HumanQuestion {
    const NAME: &'static str = "HumanQuestion";
    const SCHEMA: &'static str = include_str!("../spec/schemas/human-question.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        require_blank_free(Self::NAME, "text", &self.text)?;
        require_blank_free(Self::NAME, "context", &self.context)?;
        let mut options: HashSet<&str> = HashSet::new();
        for (index, option) in self.options.iter().enumerate() {
            if is_blank(option) {
                return Err(fail(
                    Self::NAME,
                    format!("options[{index}] must not be blank"),
                ));
            }
            if !options.insert(option.as_str()) {
                return Err(fail(Self::NAME, format!("duplicate option `{option}`")));
            }
        }
        Ok(())
    }
}

impl Contract for SessionEvent {
    const NAME: &'static str = "SessionEvent";
    const SCHEMA: &'static str = include_str!("../spec/schemas/session-event.schema.json");

    fn validate_semantics(&self) -> Result<()> {
        match self.event_type {
            EventType::TaskReceived => {
                Task::validate_json(&self.payload)?;
            }
            EventType::PlanningRequested => {
                PlanRequest::validate_json(&self.payload)?;
            }
            EventType::PlanningResult => {
                PlanningResult::validate_json(&self.payload)?;
            }
            EventType::PlanApproved => {
                let approval = PlanApproval::from_json_value(&self.payload)?;
                if approval.decision != ApprovalDecision::Approved {
                    return Err(fail(
                        Self::NAME,
                        "event `plan_approved` requires decision `approved`",
                    ));
                }
            }
            EventType::PlanChangesRequested => {
                let approval = PlanApproval::from_json_value(&self.payload)?;
                if approval.decision != ApprovalDecision::ChangesRequested {
                    return Err(fail(
                        Self::NAME,
                        "event `plan_changes_requested` requires decision `changes_requested`",
                    ));
                }
            }
            EventType::PlanRejected => {
                let approval = PlanApproval::from_json_value(&self.payload)?;
                if approval.decision != ApprovalDecision::Rejected {
                    return Err(fail(
                        Self::NAME,
                        "event `plan_rejected` requires decision `rejected`",
                    ));
                }
            }
            EventType::WorkerDispatched => {
                WorkerDispatch::validate_json(&self.payload)?;
            }
            EventType::WorkerResult => {
                WorkerResult::validate_json(&self.payload)?;
            }
            EventType::Escalation => {
                Escalation::validate_json(&self.payload)?;
            }
            EventType::HumanQuestion => {
                HumanQuestion::validate_json(&self.payload)?;
            }
            EventType::ContextAdded
            | EventType::VerificationResult
            | EventType::HumanAnswer
            | EventType::StepStateChanged
            | EventType::SessionPaused
            | EventType::SessionResumed
            | EventType::SessionCompleted => {}
        }

        Ok(())
    }
}
