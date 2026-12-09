//! Human-in-the-loop governance.
//!
//! Every consequential step goes through one gate and leaves a durable `:Approval` record:
//!
//! * **tool calls** are classified [`Risk::Low`..`Critical`]. Low risk runs automatically; Medium runs
//!   automatically only once the (agent, tool) pair has earned trust (N approvals, zero rejections:
//!   *graduated autonomy*); High needs a human; Critical needs two distinct humans.
//! * **fact reviews**: facts quarantined for low confidence or contradiction.
//! * **proposals**: GNN suggestions (new link, predicted entity kind). They never become facts without a human.
//! * **questions**: an agent asking a person for information.
//!
//! A [`Reviewer`] decides synchronously (interactive terminal, scripted policy) or defers; deferred
//! requests stay `pending` in the database, survive restarts, and are decided later with
//! [`Hitl::decide`]. Rejections and edits are written to procedural memory so agents see the feedback.

use crate::env::{i, s, Env};
use crate::error::{invalid, Result};
use crate::memory::{LongTermMemory, MemKind};
use crate::trust::{agent_tool_key, Kind, TrustStore};
use nexgraph::{props, Id, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::sync::{Arc, RwLock};

pub type Args = BTreeMap<String, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Risk {
    Low = 0,
    Medium = 1,
    High = 2,
    Critical = 3,
}

impl Risk {
    pub fn from_i(x: i64) -> Risk {
        match x {
            0 => Risk::Low,
            1 => Risk::Medium,
            2 => Risk::High,
            _ => Risk::Critical,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Risk::Low => "low",
            Risk::Medium => "medium",
            Risk::High => "high",
            Risk::Critical => "critical",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApprovalKind {
    ToolCall,
    FactReview,
    Proposal,
    Question,
}

impl ApprovalKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ApprovalKind::ToolCall => "tool_call",
            ApprovalKind::FactReview => "fact_review",
            ApprovalKind::Proposal => "proposal",
            ApprovalKind::Question => "question",
        }
    }
    fn parse(x: &str) -> ApprovalKind {
        match x {
            "fact_review" => ApprovalKind::FactReview,
            "proposal" => ApprovalKind::Proposal,
            "question" => ApprovalKind::Question,
            _ => ApprovalKind::ToolCall,
        }
    }
}

pub const PENDING: &str = "pending";
pub const APPROVED: &str = "approved";
pub const REJECTED: &str = "rejected";

#[derive(Clone, Debug)]
pub struct ApprovalRequest {
    pub id: Id,
    pub key: String,
    pub kind: ApprovalKind,
    pub agent: String,
    pub pid: u64,
    pub action: String,
    pub args: Args,
    pub risk: Risk,
    pub reason: String,
    pub status: String,
    pub approvers: Vec<String>,
    pub needed: usize,
    pub decided_by: String,
    pub note: String,
    pub answer: String,
    pub edited: bool,
}

#[derive(Clone, Debug)]
pub enum Decision {
    Approve { by: String, note: String },
    Reject { by: String, reason: String },
    Edit { by: String, args: Args },
    Answer { by: String, text: String },
    Defer,
}

pub trait Reviewer: Send + Sync {
    fn review(&self, req: &ApprovalRequest) -> Decision;
}

/// Leaves every request pending for later (`aios approve <id>`).
pub struct QueueReviewer;
impl Reviewer for QueueReviewer {
    fn review(&self, _: &ApprovalRequest) -> Decision {
        Decision::Defer
    }
}

/// Decides with a caller-supplied function (tests, demos, policy engines).
pub struct ScriptedReviewer(pub Box<dyn Fn(&ApprovalRequest) -> Decision + Send + Sync>);
impl Reviewer for ScriptedReviewer {
    fn review(&self, r: &ApprovalRequest) -> Decision {
        (self.0)(r)
    }
}

/// Approves everything once. For tests only: it defeats the purpose of the gate.
pub struct AutoApproveAll;
impl Reviewer for AutoApproveAll {
    fn review(&self, _: &ApprovalRequest) -> Decision {
        Decision::Approve { by: "auto".into(), note: String::new() }
    }
}

/// Asks on the terminal: `y`, `n [reason]`, `e key=value ...` (edit args), or free text for questions.
pub struct StdioReviewer {
    pub user: String,
}
impl Reviewer for StdioReviewer {
    fn review(&self, r: &ApprovalRequest) -> Decision {
        let args: Vec<String> = r.args.iter().map(|(k, v)| format!("{k}={v}")).collect();
        eprintln!("\n--- human review #{} [{} / {} risk] ---\nagent {} wants: {} {}\nwhy: {}", r.id, r.kind.as_str(), r.risk.name(), r.agent, r.action, args.join(" "), r.reason);
        let prompt = if r.kind == ApprovalKind::Question { "answer (empty = decide later)> " } else { "[y]es / [n]o [reason] / [e]dit k=v ... / [enter]=later> " };
        eprint!("{prompt}");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line).is_err() {
            return Decision::Defer;
        }
        let line = line.trim();
        let by = self.user.clone();
        if line.is_empty() {
            return Decision::Defer;
        }
        if r.kind == ApprovalKind::Question {
            return Decision::Answer { by, text: line.to_string() };
        }
        let (cmd, rest) = line.split_once(' ').unwrap_or((line, ""));
        match cmd {
            "y" | "yes" => Decision::Approve { by, note: rest.to_string() },
            "n" | "no" => Decision::Reject { by, reason: rest.to_string() },
            "e" | "edit" => {
                let mut a = r.args.clone();
                for kv in rest.split_whitespace() {
                    if let Some((k, v)) = kv.split_once('=') {
                        a.insert(k.to_string(), v.to_string());
                    }
                }
                Decision::Edit { by, args: a }
            }
            _ => Decision::Defer,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Policy {
    /// Tool calls at or below this risk run without asking.
    pub auto_up_to: Risk,
    /// Let Medium-risk (agent, tool) pairs run unattended after `graduate_after` approvals and no rejection.
    pub graduated_autonomy: bool,
    pub graduate_after: i64,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { auto_up_to: Risk::Low, graduated_autonomy: true, graduate_after: 5 }
    }
}

#[derive(Clone, Debug)]
pub enum Gate {
    Allowed { args: Args, how: String },
    Denied(String),
    Pending(Id),
}

#[derive(Clone)]
pub struct Hitl {
    env: Env,
    mem: LongTermMemory,
    trust: TrustStore,
    reviewer: Arc<RwLock<Arc<dyn Reviewer>>>,
    pub policy: Arc<RwLock<Policy>>,
}

fn enc_args(a: &Args) -> Value {
    Value::List(a.iter().map(|(k, v)| Value::from(format!("{k}={v}"))).collect())
}
fn dec_args(v: Option<&Value>) -> Args {
    match v {
        Some(Value::List(l)) => l.iter().filter_map(|x| x.as_str()).filter_map(|x| x.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        _ => Args::new(),
    }
}

pub fn request_key(kind: ApprovalKind, agent: &str, pid: u64, action: &str, args: &Args) -> String {
    let a: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
    format!("{}|{}|{}|{}|{}", kind.as_str(), agent, pid, action, a.join("&"))
}

impl Hitl {
    pub fn new(env: Env, mem: LongTermMemory, reviewer: Arc<dyn Reviewer>) -> Hitl {
        let trust = TrustStore::new(env.clone());
        Hitl { env, mem, trust, reviewer: Arc::new(RwLock::new(reviewer)), policy: Arc::new(RwLock::new(Policy::default())) }
    }

    /// Share one reputation store (and configuration) with the rest of the system.
    pub fn with_trust(mut self, t: TrustStore) -> Hitl {
        self.trust = t;
        self
    }

    pub fn trust_store(&self) -> &TrustStore {
        &self.trust
    }

    /// Import v0.2 approve/reject counts into the reputation model the first time a pair is seen.
    fn seed_legacy(&self, agent: &str, tool: &str) {
        let key = agent_tool_key(agent, tool);
        if self.trust.exists(Kind::AgentTool, &key) {
            return;
        }
        let (a, r) = self.trust(agent, tool);
        if a + r > 0 {
            let _ = self.trust.seed(Kind::AgentTool, &key, a as f64, r as f64 * self.trust.config().fail_weight);
        }
    }

    pub fn set_reviewer(&self, r: Arc<dyn Reviewer>) {
        *self.reviewer.write().unwrap() = r;
    }

    fn from_body(&self, id: Id, b: &nexgraph::model::Body) -> ApprovalRequest {
        let approvers: Vec<String> = s(b, "approvers").split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect();
        ApprovalRequest {
            id,
            key: s(b, "key"),
            kind: ApprovalKind::parse(&s(b, "kind")),
            agent: s(b, "agent"),
            pid: i(b, "pid") as u64,
            action: s(b, "action"),
            args: dec_args(b.props().get("args")),
            risk: Risk::from_i(i(b, "risk")),
            reason: s(b, "reason"),
            status: s(b, "status"),
            approvers,
            needed: i(b, "needed").max(1) as usize,
            decided_by: s(b, "decided_by"),
            note: s(b, "note"),
            answer: s(b, "answer"),
            edited: matches!(b.props().get("edited"), Some(Value::Bool(true))),
        }
    }

    pub fn get(&self, id: Id) -> Option<ApprovalRequest> {
        self.env.db.read(|v| v.node(id).filter(|b| b.has_label("Approval")).map(|b| self.from_body(id, b)))
    }

    pub fn all(&self) -> Vec<ApprovalRequest> {
        self.env.db.read(|v| {
            let mut ids = v.nodes_with_label("Approval");
            ids.sort_unstable();
            ids.into_iter().filter_map(|id| v.node(id).map(|b| self.from_body(id, b))).collect()
        })
    }

    pub fn pending(&self) -> Vec<ApprovalRequest> {
        self.all().into_iter().filter(|r| r.status == PENDING).collect()
    }

    pub fn find_by_key(&self, key: &str) -> Option<ApprovalRequest> {
        let id = self.env.db.read(|v| v.lookup("Approval", "key", &Value::from(key)).first().copied())?;
        self.get(id)
    }

    /// (approved, rejected) tool-call decisions recorded for `agent` using `tool`.
    pub fn trust(&self, agent: &str, tool: &str) -> (i64, i64) {
        self.env.db.read(|v| {
            v.nodes_with_label("Trust")
                .into_iter()
                .filter_map(|id| v.node(id))
                .find(|b| s(b, "agent") == agent && s(b, "tool") == tool)
                .map(|b| (i(b, "approved"), i(b, "rejected")))
                .unwrap_or((0, 0))
        })
    }

    /// `weight` is the failure mass of a negative outcome (rejection = `fail_weight`, edit = 1).
    fn bump_trust(&self, agent: &str, tool: &str, approved: bool, weight: f64) -> Result<()> {
        self.seed_legacy(agent, tool);
        self.trust.observe(Kind::AgentTool, &agent_tool_key(agent, tool), approved, if approved { 1.0 } else { weight })?;
        let existing = self.env.db.read(|v| v.nodes_with_label("Trust").into_iter().find(|&id| v.node(id).map(|b| s(b, "agent") == agent && s(b, "tool") == tool).unwrap_or(false)));
        let (a, r) = self.trust(agent, tool);
        let (a, r) = if approved { (a + 1, r) } else { (a, r + 1) };
        let mut t = self.env.db.begin();
        match existing {
            Some(id) => t.set_props(id, props([("approved", Value::Int(a)), ("rejected", Value::Int(r))]), &[])?,
            None => {
                t.create_node(&["Trust"], props([("agent", Value::from(agent)), ("tool", Value::from(tool)), ("approved", Value::Int(a)), ("rejected", Value::Int(r))]))?;
            }
        }
        t.commit()?;
        Ok(())
    }

    /// Create (or return the existing) request for this key.
    pub fn file(&self, kind: ApprovalKind, agent: &str, pid: u64, action: &str, args: &Args, risk: Risk, reason: &str) -> Result<ApprovalRequest> {
        self.file_n(kind, agent, pid, action, args, risk, reason, 0)
    }

    /// Like [`file`](Self::file) with a policy-imposed minimum number of distinct approvers.
    #[allow(clippy::too_many_arguments)]
    pub fn file_n(&self, kind: ApprovalKind, agent: &str, pid: u64, action: &str, args: &Args, risk: Risk, reason: &str, min_approvers: usize) -> Result<ApprovalRequest> {
        let key = request_key(kind, agent, pid, action, args);
        if let Some(r) = self.find_by_key(&key) {
            // Non-tool requests are remembered after they are decided, so humans are not asked twice.
            if r.status == PENDING || kind != ApprovalKind::ToolCall {
                return Ok(r);
            }
        }
        let needed = (if risk == Risk::Critical { 2 } else { 1 }).max(min_approvers as i64);
        let mut t = self.env.db.begin();
        // Tool-call keys can repeat (same call, later), so make them unique with the creation time.
        let key = if kind == ApprovalKind::ToolCall && self.find_by_key(&key).is_some() { format!("{key}#{}", self.env.clock.now()) } else { key };
        let id = t.create_node(
            &["Approval"],
            props([
                ("key", Value::from(key.as_str())),
                ("kind", Value::from(kind.as_str())),
                ("agent", Value::from(agent)),
                ("pid", Value::Int(pid as i64)),
                ("action", Value::from(action)),
                ("args", enc_args(args)),
                ("risk", Value::Int(risk as i64)),
                ("reason", Value::from(reason)),
                ("status", Value::from(PENDING)),
                ("needed", Value::Int(needed)),
                ("approvers", Value::from("")),
                ("created", Value::Int(self.env.clock.now() as i64)),
            ]),
        )?;
        t.commit()?;
        Ok(self.get(id).unwrap())
    }

    /// The single choke point for tool calls.
    pub fn gate(&self, agent: &str, pid: u64, tool: &str, args: &Args, risk: Risk, reason: &str) -> Result<Gate> {
        self.gate_with(agent, pid, tool, args, risk, reason, 0)
    }

    /// `min_approvers > 0` (set by an access policy) forces human approval even for low-risk calls and
    /// disables earned autonomy for this call.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_with(&self, agent: &str, pid: u64, tool: &str, args: &Args, risk: Risk, reason: &str, min_approvers: usize) -> Result<Gate> {
        let pol = self.policy.read().unwrap().clone();
        if min_approvers == 0 && risk <= pol.auto_up_to {
            return Ok(Gate::Allowed { args: args.clone(), how: "auto:low-risk".into() });
        }
        if min_approvers == 0 && risk == Risk::Medium && pol.graduated_autonomy {
            self.seed_legacy(agent, tool);
            if self.trust.autonomous(agent, tool, pol.graduate_after) {
                let sc = self.trust.score(Kind::AgentTool, &agent_tool_key(agent, tool));
                return Ok(Gate::Allowed { args: args.clone(), how: format!("auto:earned-trust(score {:.2}, lower bound {:.2})", sc.mean, sc.lower) });
            }
        }
        let req = self.file_n(ApprovalKind::ToolCall, agent, pid, tool, args, risk, reason, min_approvers)?;
        let reviewer = self.reviewer.read().unwrap().clone();
        match reviewer.review(&req) {
            Decision::Defer => Ok(Gate::Pending(req.id)),
            d => {
                let r = self.decide(req.id, d)?;
                Ok(self.gate_from(&r))
            }
        }
    }

    /// Ask the reviewer about an already-filed request; apply its decision if it gives one.
    pub fn consult(&self, req: ApprovalRequest) -> Result<ApprovalRequest> {
        if req.status != PENDING {
            return Ok(req);
        }
        let reviewer = self.reviewer.read().unwrap().clone();
        match reviewer.review(&req) {
            Decision::Defer => Ok(req),
            d => self.decide(req.id, d),
        }
    }

    /// Map a decided request to a gate outcome.
    pub fn gate_from(&self, r: &ApprovalRequest) -> Gate {
        match r.status.as_str() {
            APPROVED => Gate::Allowed { args: r.args.clone(), how: format!("human:{}{}", r.decided_by, if r.edited { " (edited)" } else { "" }) },
            REJECTED => Gate::Denied(if r.note.is_empty() { "rejected by human".into() } else { r.note.clone() }),
            _ => Gate::Pending(r.id),
        }
    }

    pub fn decide(&self, id: Id, d: Decision) -> Result<ApprovalRequest> {
        let Some(mut r) = self.get(id) else { return invalid(format!("no approval request #{id}")) };
        if r.status != PENDING {
            return invalid(format!("request #{id} is already {}", r.status));
        }
        let mut feedback: Option<String> = None;
        match d {
            Decision::Defer => return Ok(r),
            Decision::Approve { by, note } => {
                if r.approvers.contains(&by) {
                    return invalid(format!("'{by}' already approved #{id}; a different person must give the second approval"));
                }
                r.approvers.push(by.clone());
                if !note.is_empty() {
                    r.note = note.clone();
                    feedback = Some(format!("Human {by} approved {} {} with note: {note}", r.agent, r.action));
                }
                if r.approvers.len() >= r.needed {
                    r.status = APPROVED.into();
                    r.decided_by = r.approvers.join("+");
                }
            }
            Decision::Reject { by, reason } => {
                r.status = REJECTED.into();
                r.decided_by = by.clone();
                r.note = reason.clone();
                feedback = Some(format!("Human {by} REJECTED {} {}{}", r.agent, r.action, if reason.is_empty() { String::new() } else { format!(": {reason}") }));
            }
            Decision::Edit { by, args } => {
                feedback = Some(format!("Human {by} edited {} {} before approving: {:?} -> {:?}", r.agent, r.action, r.args, args));
                r.args = args;
                r.edited = true;
                r.approvers.push(by.clone());
                if r.approvers.len() >= r.needed {
                    r.status = APPROVED.into();
                    r.decided_by = r.approvers.join("+");
                }
            }
            Decision::Answer { by, text } => {
                if r.kind != ApprovalKind::Question {
                    return invalid("only question requests take an answer");
                }
                r.answer = text;
                r.status = APPROVED.into();
                r.decided_by = by;
            }
        }
        let mut t = self.env.db.begin();
        t.set_props(
            id,
            props([
                ("status", Value::from(r.status.as_str())),
                ("approvers", Value::from(r.approvers.join(","))),
                ("decided_by", Value::from(r.decided_by.as_str())),
                ("note", Value::from(r.note.as_str())),
                ("answer", Value::from(r.answer.as_str())),
                ("args", enc_args(&r.args)),
                ("edited", Value::Bool(r.edited)),
                ("decided_at", Value::Int(self.env.clock.now() as i64)),
            ]),
            &[],
        )?;
        t.commit()?;
        if r.status != PENDING && r.kind == ApprovalKind::ToolCall {
            let w = if r.status == REJECTED { self.trust.config().fail_weight } else { 1.0 };
            self.bump_trust(&r.agent, &r.action, r.status == APPROVED && !r.edited, w)?;
        }
        if let Some(f) = feedback {
            self.mem.remember(MemKind::Procedural, &f, if r.status == REJECTED { 0.8 } else { 0.6 }, "hitl")?;
        }
        Ok(r)
    }
}
