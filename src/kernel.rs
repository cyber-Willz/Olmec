//! The AI-OS kernel: process table, scheduler, capability checks, the syscall pipeline and the agent
//! reasoning loop, binding together HilbNet GNN, NexGraph knowledge graph, long-term memory, LLM
//! backend and the human-in-the-loop gate.
//!
//! **Syscall pipeline** for every tool call an agent makes:
//! `capability check -> risk classification -> HITL gate -> execute -> audit record`.
//!
//! **Agent loop** (ReAct style): the prompt holds the agent role, its tool catalogue, relevant
//! long-term memories, the goal and the transcript so far; the LLM answers `ACTION: tool | k=v ...` or
//! `FINAL: ...`. Transcripts live in the database, so a process blocked on a human survives restarts
//! and resumes when the request is decided. Finished tasks are written back to episodic memory.

use crate::audit::{Audit, DEFAULT_KEY};
use crate::classify::Level;
use crate::clock::{Clock, SystemClock};
use crate::embed::{Embedder, HashEmbedder};
use crate::env::{i, s, Env};
use crate::error::{invalid, Error, Result};
use crate::gnn::Gnn;
use crate::hitl::*;
use crate::kg::{KnowledgeGraph, ACTIVE};
use crate::llm::LlmBackend;
use crate::memory::{LongTermMemory, MemKind};
use crate::policy::{PolicyCtx, PolicyEngine};
use crate::trust::{agent_tool_key, Kind, TrustStore};
use crate::tools::{builtin, Ctx, Outcome, Tool};
use nexgraph::{props, Database, Id, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cap {
    KgRead,
    KgWrite,
    KgRetract,
    MemRead,
    MemWrite,
    Gnn,
    Export,
    Delegate,
    AskHuman,
    /// Read-only portfolio analytics (risk, optimisation, backtests, ideas).
    Portfolio,
    /// Change the book: execute rebalances, change risk limits.
    Trade,
    /// Read policy rules, trust reports and dry-run policy decisions.
    PolicyRead,
    /// Change policy rules and data classification labels.
    PolicyAdmin,
    /// Submit work to the distributed execution cluster.
    Cluster,
    /// NexCortex evidence triage over the knowledge graph (read-only analytics + history).
    Cortex,
    /// Propose the human decision on a triage brief (always human-approved).
    CortexDecide,
}

#[derive(Clone, Debug)]
pub struct AgentSpec {
    pub name: String,
    pub role: String,
    pub caps: BTreeSet<Cap>,
    pub max_steps: usize,
    /// Highest data classification this agent may read.
    pub clearance: Level,
}

fn spec(name: &str, role: &str, caps: &[Cap], max_steps: usize) -> AgentSpec {
    AgentSpec { name: name.into(), role: role.into(), caps: caps.iter().copied().collect(), max_steps, clearance: Level::Confidential }
}

fn cleared(mut a: AgentSpec, l: Level) -> AgentSpec {
    a.clearance = l;
    a
}

pub fn default_agents() -> Vec<AgentSpec> {
    use Cap::*;
    vec![
        spec("researcher", "Answer questions using the knowledge graph, long-term memory and GNN suggestions. Never invent facts.", &[KgRead, MemRead, MemWrite, Gnn, AskHuman], 8),
        spec("curator", "Add knowledge to the graph carefully. Uncertain or contradictory facts are reviewed by a human.", &[KgRead, KgWrite, MemRead, MemWrite, AskHuman], 8),
        spec("analyst", "Audit graph quality: contradictions, surprising facts, model training.", &[KgRead, KgWrite, MemRead, Gnn, AskHuman], 8),
        cleared(spec("admin", "Privileged operator: may retract facts, export data and change policy (human approval required).", &[KgRead, KgWrite, KgRetract, MemRead, MemWrite, Gnn, Export, PolicyRead, PolicyAdmin, AskHuman], 8), Level::Restricted),
        cleared(spec("orchestrator", "Split goals and delegate them to specialist agents.", &[KgRead, MemRead, Delegate, AskHuman], 6), Level::Internal),
        cleared(spec("pm", "Portfolio manager: optimise, propose and (with human approval) execute rebalances inside the risk limits.", &[KgRead, MemRead, MemWrite, Gnn, Portfolio, Trade, Cluster, AskHuman], 8), Level::Restricted),
        spec("triager", "Evidence triage: rank which entities in the knowledge graph the observed evidence implicates (NexCortex) and propose the decision for a human. Never acts on the result.", &[KgRead, MemRead, MemWrite, Cortex, CortexDecide, AskHuman], 6),
        spec("quant", "Quant researcher: backtests, factor/style analysis, ideas from filings. Cannot trade.", &[KgRead, MemRead, MemWrite, Gnn, Portfolio, Cluster, AskHuman], 8),
        cleared(spec("risk_officer", "Independent risk: reads the book and risk limits, cannot trade.", &[KgRead, MemRead, Portfolio, PolicyRead, AskHuman], 6), Level::Restricted),
    ]
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProcState {
    Ready,
    Blocked,
    Done,
    Failed,
}

impl ProcState {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProcState::Ready => "ready",
            ProcState::Blocked => "blocked",
            ProcState::Done => "done",
            ProcState::Failed => "failed",
        }
    }
    fn parse(x: &str) -> ProcState {
        match x {
            "blocked" => ProcState::Blocked,
            "done" => ProcState::Done,
            "failed" => ProcState::Failed,
            _ => ProcState::Ready,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProcInfo {
    pub node: Id,
    pub pid: u64,
    pub agent: String,
    pub goal: String,
    pub state: ProcState,
    pub transcript: String,
    pub step: usize,
    pub parent: u64,
    pub result: String,
    pub blocked_on: Id,
    pub wait_child: u64,
}

#[derive(Clone, Debug)]
pub enum RunState {
    Done(String),
    Blocked(Id),
    Failed(String),
}

/// Result of one syscall.
#[derive(Clone, Debug)]
pub enum Sys {
    Ok(String),
    Blocked(Id),
    Wait(u64),
    Denied(String),
    Rejected(String),
    Err(String),
}

#[derive(Debug, Clone)]
pub struct ReembedReport {
    pub embedded: usize,
    pub remaining: usize,
    pub space: String,
}

pub struct Kernel {
    pub env: Env,
    pub kg: KnowledgeGraph,
    pub mem: LongTermMemory,
    pub gnn: Gnn,
    pub hitl: Hitl,
    pub audit: Audit,
    pub llm: Arc<dyn LlmBackend>,
    /// Reputation scores (agents, sources, workers).
    pub trust: TrustStore,
    /// Policy-aware access control rules.
    pub policy: PolicyEngine,
    tools: BTreeMap<&'static str, Box<dyn Tool>>,
    agents: RwLock<BTreeMap<String, AgentSpec>>,
    next_pid: Mutex<u64>,
}

impl Kernel {
    pub fn with(env: Env, llm: Arc<dyn LlmBackend>, reviewer: Arc<dyn Reviewer>, audit_key: &[u8]) -> Kernel {
        let trust = TrustStore::new(env.clone());
        let kg = KnowledgeGraph::new(env.clone()).with_trust(trust.clone());
        let mem = LongTermMemory::new(env.clone(), kg.clone());
        let gnn = Gnn::new(env.clone(), kg.clone());
        let hitl = Hitl::new(env.clone(), mem.clone(), reviewer).with_trust(trust.clone());
        let audit = Audit::new(env.clone(), audit_key);
        let policy = PolicyEngine::new(env.clone()).expect("policy store must be writable");
        policy.seed_from_audit(&audit.entries(), env.clock.now() as i64);
        let max_pid = env.db.read(|v| v.nodes_with_label("Process").into_iter().filter_map(|id| v.node(id)).map(|b| i(b, "pid")).max().unwrap_or(0));
        Kernel {
            env,
            kg,
            mem,
            gnn,
            hitl,
            audit,
            llm,
            trust,
            policy,
            tools: builtin().into_iter().map(|t| (t.name(), t)).collect(),
            agents: RwLock::new(default_agents().into_iter().map(|a| (a.name.clone(), a)).collect()),
            next_pid: Mutex::new(max_pid as u64 + 1),
        }
    }

    pub fn in_memory(llm: Arc<dyn LlmBackend>, reviewer: Arc<dyn Reviewer>) -> Result<Kernel> {
        let env = Env::new(Arc::new(Database::in_memory()), Arc::new(HashEmbedder::default()), Arc::new(SystemClock))?;
        Ok(Kernel::with(env, llm, reviewer, &audit_key()))
    }

    /// Open a persistent system in `dir`. Set `AIOS_MASTER_KEY` (>= 32 bytes) to encrypt at rest.
    pub fn open(dir: impl AsRef<Path>, llm: Arc<dyn LlmBackend>, reviewer: Arc<dyn Reviewer>) -> Result<Kernel> {
        Kernel::open_with_embedder(dir, llm, reviewer, Arc::new(HashEmbedder::default()))
    }

    /// Like [`Kernel::open`] with a chosen embedder (e.g. `HttpEmbedder`). A new embedding space gets its own
    /// vectors and index; call [`Kernel::reembed`] to back-fill existing entities and memories.
    pub fn open_with_embedder(dir: impl AsRef<Path>, llm: Arc<dyn LlmBackend>, reviewer: Arc<dyn Reviewer>, emb: Arc<dyn Embedder>) -> Result<Kernel> {
        let dir = dir.as_ref();
        let db = match std::env::var("AIOS_MASTER_KEY") {
            Ok(k) if !k.is_empty() => {
                let ring = nexgraph::crypto::Keyring::from_master(k.as_bytes(), 1, &dir.display().to_string())?;
                Database::open_encrypted(dir, nexgraph::SyncMode::Always, ring)?
            }
            _ => Database::open(dir)?,
        };
        let env = Env::new(Arc::new(db), emb, Arc::new(SystemClock) as Arc<dyn Clock>)?;
        Ok(Kernel::with(env, llm, reviewer, &audit_key()))
    }

    /// Register an extra tool (call during setup, before sharing the kernel).
    pub fn add_tool(&mut self, t: Box<dyn Tool>) {
        self.tools.insert(t.name(), t);
    }

    pub fn register_agent(&self, a: AgentSpec) {
        self.agents.write().unwrap().insert(a.name.clone(), a);
    }
    pub fn agent_names(&self) -> Vec<String> {
        self.agents.read().unwrap().keys().cloned().collect()
    }
    pub fn tool_names(&self) -> Vec<&'static str> {
        self.tools.keys().copied().collect()
    }
    /// Back-fill vectors for every entity and memory missing one in the current embedding space.
    /// Resumable: batches are embedded outside any transaction, so a failure keeps earlier batches.
    pub fn reembed_todo(&self) -> Vec<(Id, String)> {
        use nexgraph::Value;
        let key = self.env.emb_key.clone();
        self.env.db.read(|v| {
            let mut t = Vec::new();
            for (label, f) in [("Entity", 0), ("Memory", 1)] {
                for id in v.nodes_with_label(label) {
                    let Some(b) = v.node(id) else { continue };
                    if matches!(b.props().get(&key), Some(Value::Vector(x)) if !x.is_empty()) {
                        continue;
                    }
                    let text = if f == 0 { format!("{} {}", crate::env::s(b, "name"), crate::env::s(b, "kind")) } else { crate::env::s(b, "text") };
                    t.push((id, text));
                }
            }
            t
        })
    }

    pub fn write_vectors(&self, rows: Vec<(Id, Vec<f32>)>) -> Result<()> {
        let rows = rows.into_iter().map(|(i, v)| self.env.check_vec(v).map(|v| (i, v))).collect::<Result<Vec<_>>>()?;
        let mut t = self.env.db.begin();
        for (id, v) in rows {
            t.set_prop(id, &self.env.emb_key, v)?;
        }
        t.commit()?;
        Ok(())
    }

    pub fn reembed(&self, batch: usize) -> Result<ReembedReport> {
        let todo = self.reembed_todo();
        let mut rep = ReembedReport { embedded: 0, remaining: todo.len(), space: self.env.emb.id() };
        for chunk in todo.chunks(batch.max(1)) {
            let texts: Vec<String> = chunk.iter().map(|(_, t)| t.clone()).collect();
            let vecs = self.env.emb.embed_batch(&texts)?;
            if vecs.len() != chunk.len() {
                return Err(crate::error::Error::Invalid("embedder returned a different number of vectors than texts".into()));
            }
            self.write_vectors(chunk.iter().map(|x| x.0).zip(vecs).collect())?;
            rep.embedded += chunk.len();
            rep.remaining -= chunk.len();
        }
        Ok(rep)
    }

    pub fn embedder(&self) -> &Arc<dyn Embedder> {
        &self.env.emb
    }

    // ---- helpers used by tools -------------------------------------------------------------

    pub fn resolve_entities(&self, query: &str) -> Vec<Id> {
        let mut v = self.kg.find_mentions(query);
        if v.is_empty() {
            if let Some(h) = self.kg.search(query, 1).first() {
                if h.similarity > 0.3 {
                    v.push(h.id);
                }
            }
        }
        v
    }

    pub fn depth(&self, pid: u64) -> usize {
        let (mut d, mut cur) = (0, pid);
        while let Some(p) = self.proc(cur) {
            if p.parent == 0 {
                break;
            }
            d += 1;
            cur = p.parent;
        }
        d
    }

    pub fn review_fact(&self, edge: Id, pid: u64, agent: &str, why: &str) -> Result<ApprovalRequest> {
        let args: Args = [("edge".to_string(), edge.to_string())].into_iter().collect();
        let fact = self.kg.fact(edge).map(|f| f.to_string()).unwrap_or_default();
        let r = self.hitl.file(ApprovalKind::FactReview, "kernel", 0, "review_fact", &args, Risk::Medium, &format!("{fact} - {why} (from {agent}, pid {pid})"))?;
        self.audit.log(pid, agent, "review_requested", &format!("#{} {fact}: {why}", r.id))?;
        self.consult(r)
    }

    pub fn propose_kind(&self, entity: &str, kind: &str, conf: f64, pid: u64, agent: &str) -> Result<ApprovalRequest> {
        let args: Args = [("type", "kind"), ("entity", entity), ("kind", kind)].iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let r = self.hitl.file(ApprovalKind::Proposal, "gnn", 0, "propose", &args, Risk::Medium, &format!("GNN predicts '{entity}' is a {kind} (score {conf:.2}, heuristic)"))?;
        self.audit.log(pid, agent, "proposal", &format!("#{} kind {entity}={kind}", r.id))?;
        self.consult(r)
    }

    pub fn propose_link(&self, a: &str, b: &str, p: f64, pid: u64, agent: &str) -> Result<ApprovalRequest> {
        let args: Args = [("type", "link"), ("a", a), ("b", b), ("predicate", "related to")].iter().map(|(x, y)| (x.to_string(), y.to_string())).collect();
        let r = self.hitl.file(ApprovalKind::Proposal, "gnn", 0, "propose", &args, Risk::Medium, &format!("GNN suggests '{a}' is related to '{b}' (p={p:.2})"))?;
        self.audit.log(pid, agent, "proposal", &format!("#{} link {a}~{b}", r.id))?;
        self.consult(r)
    }

    fn consult(&self, r: ApprovalRequest) -> Result<ApprovalRequest> {
        let r = self.hitl.consult(r)?;
        if r.status != PENDING {
            self.apply_effects(&r)?;
        }
        Ok(r)
    }

    /// Record a human decision and apply its side effects on the knowledge graph.
    pub fn decide(&self, id: Id, d: Decision) -> Result<ApprovalRequest> {
        let r = self.hitl.decide(id, d)?;
        self.audit.log(r.pid, &r.agent, "decision", &format!("#{} {} -> {} by {}", r.id, r.action, r.status, r.decided_by))?;
        if r.status != PENDING {
            self.apply_effects(&r)?;
        }
        Ok(r)
    }

    fn apply_effects(&self, r: &ApprovalRequest) -> Result<()> {
        let approved = r.status == APPROVED;
        match r.kind {
            ApprovalKind::FactReview => {
                let Some(edge) = r.args.get("edge").and_then(|e| e.parse::<Id>().ok()) else { return Ok(()) };
                // the human's verdict is evidence about every source that asserted the fact
                self.kg.record_source_outcome(edge, approved)?;
                if approved {
                    let conf = self.kg.fact(edge).map(|f| f.confidence).unwrap_or(0.5).max(0.8);
                    // A human confirming a fact that contradicted another one chooses the new fact.
                    let other = self.env.db.read(|v| v.edge(edge).map(|b| i(b, "conflicts_with")).unwrap_or(0));
                    if other > 0 {
                        self.kg.retract(other as Id)?;
                    }
                    self.kg.set_status(edge, ACTIVE, Some(conf))?;
                } else {
                    self.kg.retract(edge)?;
                }
                self.audit.log(r.pid, "human", "fact_review", &format!("edge {edge} {}", r.status))?;
            }
            ApprovalKind::Proposal if approved => match r.args.get("type").map(|x| x.as_str()) {
                Some("kind") => {
                    self.kg.upsert_entity(&r.args["entity"], &r.args["kind"])?;
                    self.audit.log(r.pid, "human", "proposal_applied", &format!("{} is a {}", r.args["entity"], r.args["kind"]))?;
                }
                Some("link") => {
                    self.kg.assert_fact(&r.args["a"], r.args.get("predicate").map(|x| x.as_str()).unwrap_or("related to"), &r.args["b"], 0.8, "gnn+human")?;
                    self.audit.log(r.pid, "human", "proposal_applied", &format!("{} ~ {}", r.args["a"], r.args["b"]))?;
                }
                _ => {}
            },
            _ => {}
        }
        Ok(())
    }

    // ---- processes -------------------------------------------------------------------------

    fn load(&self, node: Id, b: &nexgraph::model::Body) -> ProcInfo {
        ProcInfo {
            node,
            pid: i(b, "pid") as u64,
            agent: s(b, "agent"),
            goal: s(b, "goal"),
            state: ProcState::parse(&s(b, "state")),
            transcript: s(b, "transcript"),
            step: i(b, "step") as usize,
            parent: i(b, "parent") as u64,
            result: s(b, "result"),
            blocked_on: i(b, "blocked_on") as Id,
            wait_child: i(b, "wait_child") as u64,
        }
    }

    pub fn proc(&self, pid: u64) -> Option<ProcInfo> {
        self.env.db.read(|v| v.lookup("Process", "pid", &Value::Int(pid as i64)).first().and_then(|&id| v.node(id).map(|b| self.load(id, b))))
    }

    pub fn ps(&self) -> Vec<ProcInfo> {
        let mut p: Vec<ProcInfo> = self.env.db.read(|v| v.nodes_with_label("Process").into_iter().filter_map(|id| v.node(id).map(|b| self.load(id, b))).collect());
        p.sort_by_key(|x| x.pid);
        p
    }

    fn save(&self, p: &ProcInfo) -> Result<()> {
        let mut t = self.env.db.begin();
        t.set_props(
            p.node,
            props([
                ("state", Value::from(p.state.as_str())),
                ("transcript", Value::from(p.transcript.as_str())),
                ("step", Value::Int(p.step as i64)),
                ("result", Value::from(p.result.as_str())),
                ("blocked_on", Value::Int(p.blocked_on as i64)),
                ("wait_child", Value::Int(p.wait_child as i64)),
                ("updated", Value::Int(self.env.clock.now() as i64)),
            ]),
            &[],
        )?;
        t.commit()?;
        Ok(())
    }

    pub fn spawn(&self, agent: &str, goal: &str) -> Result<u64> {
        self.spawn_child(agent, goal, 0)
    }

    pub fn spawn_child(&self, agent: &str, goal: &str, parent: u64) -> Result<u64> {
        if !self.agents.read().unwrap().contains_key(agent) {
            return invalid(format!("unknown agent '{agent}' (have: {})", self.agent_names().join(", ")));
        }
        let pid = {
            let mut n = self.next_pid.lock().unwrap();
            let p = *n;
            *n += 1;
            p
        };
        let mut t = self.env.db.begin();
        t.create_node(
            &["Process"],
            props([
                ("pid", Value::Int(pid as i64)),
                ("agent", Value::from(agent)),
                ("goal", Value::from(goal)),
                ("state", Value::from("ready")),
                ("transcript", Value::from("")),
                ("step", Value::Int(0)),
                ("parent", Value::Int(parent as i64)),
                ("result", Value::from("")),
                ("blocked_on", Value::Int(0)),
                ("wait_child", Value::Int(0)),
                ("created", Value::Int(self.env.clock.now() as i64)),
            ]),
        )?;
        t.commit()?;
        self.audit.log(pid, agent, "spawn", goal)?;
        Ok(pid)
    }

    /// Run a process until it finishes, fails or blocks on a human.
    pub fn run(&self, pid: u64) -> Result<RunState> {
        loop {
            let Some(mut p) = self.proc(pid) else { return invalid(format!("no process {pid}")) };
            match p.state {
                ProcState::Done => return Ok(RunState::Done(p.result)),
                ProcState::Failed => return Ok(RunState::Failed(p.result)),
                ProcState::Blocked => {
                    if !self.try_resume(&mut p)? {
                        return Ok(RunState::Blocked(p.blocked_on));
                    }
                }
                ProcState::Ready => {
                    if let Some(end) = self.step(&mut p)? {
                        return Ok(end);
                    }
                }
            }
        }
    }

    /// Resume every process that can make progress (after humans decided something).
    pub fn run_all(&self) -> Result<Vec<(u64, RunState)>> {
        let mut out = Vec::new();
        for p in self.ps() {
            if p.parent == 0 && matches!(p.state, ProcState::Ready | ProcState::Blocked) {
                out.push((p.pid, self.run(p.pid)?));
            }
        }
        Ok(out)
    }

    fn observation(n: usize, text: &str) -> String {
        let text: String = text.chars().take(1500).collect();
        let mut lines = text.lines();
        let mut o = format!("STEP {n} OBSERVATION: {}\n", lines.next().unwrap_or(""));
        for l in lines {
            o.push_str(&format!("  {l}\n"));
        }
        o
    }

    fn try_resume(&self, p: &mut ProcInfo) -> Result<bool> {
        let n = p.step;
        let obs = if p.wait_child > 0 {
            match self.run(p.wait_child)? {
                RunState::Done(r) => format!("[child pid {}] {r}", p.wait_child),
                RunState::Failed(e) => format!("ERROR: child pid {} failed: {e}", p.wait_child),
                RunState::Blocked(id) => {
                    p.blocked_on = id;
                    self.save(p)?;
                    return Ok(false);
                }
            }
        } else {
            let Some(r) = self.hitl.get(p.blocked_on) else { return invalid("blocked on a missing approval") };
            if r.status == PENDING {
                return Ok(false);
            }
            match (r.kind, r.status.as_str()) {
                (ApprovalKind::Question, _) => format!("HUMAN ANSWER: {}", r.answer),
                (_, APPROVED) => {
                    match self.execute(p, &r.action, &r.args)? {
                        Sys::Ok(o) => o,
                        Sys::Blocked(id) => {
                            p.blocked_on = id;
                            self.save(p)?;
                            return Ok(false);
                        }
                        Sys::Wait(c) => {
                            p.wait_child = c;
                            self.save(p)?;
                            return Ok(false);
                        }
                        other => Self::sys_text(other),
                    }
                }
                _ => format!("REJECTED by human: {}", if r.note.is_empty() { "no reason given" } else { &r.note }),
            }
        };
        p.transcript.push_str(&Self::observation(n, &obs));
        p.state = ProcState::Ready;
        p.blocked_on = 0;
        p.wait_child = 0;
        self.save(p)?;
        Ok(true)
    }

    fn sys_text(s: Sys) -> String {
        match s {
            Sys::Ok(o) => o,
            Sys::Denied(e) => format!("DENIED: {e}"),
            Sys::Rejected(e) => format!("REJECTED by human: {e}"),
            Sys::Err(e) => format!("ERROR: {e}"),
            Sys::Blocked(_) | Sys::Wait(_) => "pending".into(),
        }
    }

    // ---- syscalls --------------------------------------------------------------------------

    /// Run a tool for a process through the full pipeline (capabilities, risk, human gate, audit).
    pub fn syscall(&self, pid: u64, tool: &str, args: &Args) -> Result<Sys> {
        let Some(p) = self.proc(pid) else { return invalid(format!("no process {pid}")) };
        self.call(&p, tool, args)
    }

    fn call(&self, p: &ProcInfo, tool: &str, args: &Args) -> Result<Sys> {
        let Some(t) = self.tools.get(tool) else { return Ok(Sys::Err(format!("unknown tool '{tool}'"))) };
        let spec = self.agents.read().unwrap().get(&p.agent).cloned();
        let Some(spec) = spec else { return Ok(Sys::Err(format!("unknown agent '{}'", p.agent))) };
        if !spec.caps.contains(&t.cap()) {
            let e = Error::Denied { agent: p.agent.clone(), tool: tool.into(), cap: format!("{:?}", t.cap()) };
            self.audit.log(p.pid, &p.agent, "deny", &e.to_string())?;
            return Ok(Sys::Denied(e.to_string()));
        }
        let risk0 = t.risk(args);
        let v = self.policy.evaluate(&self.policy_ctx(p, &spec, t.as_ref(), args, risk0));
        if !v.allow {
            self.audit.log(p.pid, &p.agent, "policy_deny", &format!("{tool}: {}", v.reason))?;
            return Ok(Sys::Denied(v.reason));
        }
        let risk = v.risk_floor.map(|f| f.max(risk0)).unwrap_or(risk0);
        if risk != risk0 || v.min_approvers > 0 {
            self.audit.log(p.pid, &p.agent, "policy_obligation", &format!("{tool}: risk {} -> {}, approvers >= {} (rules: {})", risk0.name(), risk.name(), v.min_approvers, v.matched.join(",")))?;
        }
        let why = format!("agent '{}' (pid {}) requests {tool} {:?}", p.agent, p.pid, args);
        match self.hitl.gate_with(&p.agent, p.pid, tool, args, risk, &why, v.min_approvers)? {
            Gate::Denied(r) => {
                self.audit.log(p.pid, &p.agent, "rejected", &format!("{tool}: {r}"))?;
                Ok(Sys::Rejected(r))
            }
            Gate::Pending(id) => {
                self.audit.log(p.pid, &p.agent, "blocked", &format!("{tool} waits for approval #{id} ({} risk)", risk.name()))?;
                Ok(Sys::Blocked(id))
            }
            Gate::Allowed { args, how } => {
                self.audit.log(p.pid, &p.agent, "allow", &format!("{tool} [{how}]"))?;
                self.execute(p, tool, &args)
            }
        }
    }

    /// Delegation chain, root first: `orchestrator>pm`.
    pub fn chain(&self, pid: u64) -> String {
        let mut names = Vec::new();
        let mut cur = pid;
        while let Some(p) = self.proc(cur) {
            names.push(p.agent.clone());
            if p.parent == 0 || names.len() > 32 {
                break;
            }
            cur = p.parent;
        }
        names.reverse();
        names.join(">")
    }

    fn policy_ctx<'a>(&self, p: &'a ProcInfo, spec: &'a AgentSpec, t: &'a dyn Tool, args: &'a Args, risk: Risk) -> PolicyCtx<'a> {
        PolicyCtx {
            agent: &p.agent,
            tool: t.name(),
            cap: t.cap(),
            args,
            risk,
            chain: self.chain(p.pid),
            depth: self.depth(p.pid),
            trust: self.trust.score(Kind::AgentTool, &agent_tool_key(&p.agent, t.name())).lower,
            clearance: spec.clearance,
            now: self.env.clock.now() as i64,
        }
    }

    /// Dry-run a policy decision for an agent (no side effects).
    pub fn policy_explain(&self, agent: &str, tool: &str, args: &Args, chain: Option<&str>) -> Result<String> {
        let spec = self.agents.read().unwrap().get(agent).cloned().ok_or_else(|| Error::Invalid(format!("unknown agent '{agent}'")))?;
        let t = self.tools.get(tool).ok_or_else(|| Error::Invalid(format!("unknown tool '{tool}'")))?;
        let chain = chain.map(|c| c.to_string()).unwrap_or_else(|| agent.to_string());
        let c = PolicyCtx {
            agent,
            tool: t.name(),
            cap: t.cap(),
            args,
            risk: t.risk(args),
            depth: chain.matches('>').count(),
            chain,
            trust: self.trust.score(Kind::AgentTool, &agent_tool_key(agent, tool)).lower,
            clearance: spec.clearance,
            now: self.env.clock.now() as i64,
        };
        let cap_note = if spec.caps.contains(&t.cap()) { String::new() } else { format!("
   NOTE: agent lacks capability {:?}; the capability check denies this before policy", t.cap()) };
        Ok(format!("{}{cap_note}", self.policy.explain(&c)))
    }

    pub fn agent_clearance(&self, agent: &str) -> Level {
        self.agents.read().unwrap().get(agent).map(|a| a.clearance).unwrap_or(Level::Public)
    }

    /// Run independent processes concurrently (agents spend most of their time waiting on an LLM).
    /// Results come back sorted by pid. Processes blocked on a human stay blocked.
    pub fn run_parallel(&self, pids: &[u64], threads: usize) -> Vec<(u64, Result<RunState>)> {
        let next = AtomicUsize::new(0);
        let results: Mutex<Vec<(u64, Result<RunState>)>> = Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..threads.clamp(1, pids.len().max(1)) {
                sc.spawn(|| loop {
                    let n = next.fetch_add(1, Ordering::SeqCst);
                    let Some(&pid) = pids.get(n) else { break };
                    let r = self.run(pid);
                    results.lock().unwrap().push((pid, r));
                });
            }
        });
        let mut out = results.into_inner().unwrap();
        out.sort_by_key(|(p, _)| *p);
        out
    }

    /// Like [`run_all`](Self::run_all) but concurrent.
    pub fn run_all_parallel(&self, threads: usize) -> Vec<(u64, Result<RunState>)> {
        let pids: Vec<u64> = self.ps().into_iter().filter(|p| p.parent == 0 && matches!(p.state, ProcState::Ready | ProcState::Blocked)).map(|p| p.pid).collect();
        self.run_parallel(&pids, threads)
    }

    fn execute(&self, p: &ProcInfo, tool: &str, args: &Args) -> Result<Sys> {
        let Some(t) = self.tools.get(tool) else { return Ok(Sys::Err(format!("unknown tool '{tool}'"))) };
        let spec = self.agents.read().unwrap().get(&p.agent).cloned();
        let Some(spec) = spec else { return Ok(Sys::Err(format!("unknown agent '{}'", p.agent))) };
        // Re-check on the arguments that will actually run: a human may have edited them, and a rule may
        // have changed while the request waited. Obligations were applied at filing time; only deny applies here.
        let v = self.policy.evaluate(&self.policy_ctx(p, &spec, t.as_ref(), args, t.risk(args)));
        if !v.allow {
            self.audit.log(p.pid, &p.agent, "policy_deny", &format!("{tool} (at execution): {}", v.reason))?;
            return Ok(Sys::Denied(v.reason));
        }
        self.policy.record_exec(&p.agent, tool, self.env.clock.now() as i64);
        let ctx = Ctx { pid: p.pid, agent: p.agent.clone(), clearance: spec.clearance };
        let r = match t.run(self, &ctx, args) {
            Ok(Outcome::Done(o)) => Sys::Ok(o),
            Ok(Outcome::Block(id)) => Sys::Blocked(id),
            Ok(Outcome::Wait(c)) => Sys::Wait(c),
            Err(e) => Sys::Err(e.to_string()),
        };
        let summary = match &r {
            Sys::Ok(o) => format!("ok: {}", o.lines().next().unwrap_or("")),
            other => format!("{other:?}"),
        };
        self.audit.log(p.pid, &p.agent, "exec", &format!("{tool}: {summary}"))?;
        Ok(r)
    }

    // ---- the agent loop --------------------------------------------------------------------

    fn prompt(&self, p: &ProcInfo, spec: &AgentSpec) -> (String, String) {
        let tools: Vec<String> = self.tools.values().filter(|t| spec.caps.contains(&t.cap())).map(|t| format!("- {}: {}", t.usage(), t.describe())).collect();
        let mems = if p.step == 0 { self.mem.recall_for(&p.goal, 3, spec.clearance).unwrap_or_default() } else { self.mem.peek_for(&p.goal, 3, spec.clearance) };
        let mems: Vec<String> = mems.iter().filter(|m| m.similarity > 0.15).map(|m| format!("* ({}) {}", m.kind, m.text.replace('\n', " "))).collect();
        let system = format!(
            "You are the '{}' agent of an AI operating system. {}\nRespond with exactly one line, either\nACTION: tool_name | key=value | key=value\nor\nFINAL: your answer.\nValues must not contain '|'. Risky actions are paused for human approval; if a human rejects something, adapt and do not retry it. Use only facts you observed.",
            spec.name, spec.role
        );
        let prompt = format!(
            "AGENT: {}\nTOOLS:\n{}\nMEMORIES:\n{}\nGOAL: {}\nHISTORY:\n{}NEXT:",
            spec.name,
            tools.join("\n"),
            if mems.is_empty() { "(none)".to_string() } else { mems.join("\n") },
            p.goal.replace('\n', " "),
            p.transcript
        );
        (system, prompt)
    }

    fn finish(&self, p: &mut ProcInfo, state: ProcState, result: String) -> Result<RunState> {
        p.state = state.clone();
        p.result = result.clone();
        self.save(p)?;
        self.audit.log(p.pid, &p.agent, state.as_str(), &result)?;
        if state == ProcState::Done {
            let short: String = result.chars().take(300).collect();
            self.mem.remember(MemKind::Episodic, &format!("Task by {}: {} => {}", p.agent, p.goal, short.replace('\n', " ")), 0.5, &p.agent)?;
            Ok(RunState::Done(result))
        } else {
            Ok(RunState::Failed(result))
        }
    }

    /// One reasoning step. `Some` = the process ended or blocked; `None` = keep going.
    fn step(&self, p: &mut ProcInfo) -> Result<Option<RunState>> {
        let spec = self.agents.read().unwrap().get(&p.agent).cloned();
        let Some(spec) = spec else { return Ok(Some(self.finish(p, ProcState::Failed, format!("unknown agent {}", p.agent))?)) };
        if p.step >= spec.max_steps {
            return Ok(Some(self.finish(p, ProcState::Failed, "step budget exhausted".into())?));
        }
        let (system, prompt) = self.prompt(p, &spec);
        let reply = match self.llm.complete(&system, &prompt) {
            Ok(r) => r,
            Err(e) => return Ok(Some(self.finish(p, ProcState::Failed, e.to_string())?)),
        };
        let line = reply.lines().map(|l| l.trim()).find(|l| l.starts_with("ACTION:") || l.starts_with("FINAL:"));
        match line {
            Some(l) if l.starts_with("ACTION:") => {
                let mut parts = l["ACTION:".len()..].split('|').map(|x| x.trim());
                let tool = parts.next().unwrap_or("").to_string();
                let args: Args = parts.filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).collect();
                let n = p.step + 1;
                let shown: Vec<String> = args.iter().map(|(k, v)| format!("{k}={v}")).collect();
                p.transcript.push_str(&format!("STEP {n} ACTION: {tool}{}{}\n", if shown.is_empty() { "" } else { " | " }, shown.join(" | ")));
                p.step = n;
                match self.call(p, &tool, &args)? {
                    Sys::Blocked(id) => {
                        p.state = ProcState::Blocked;
                        p.blocked_on = id;
                        self.save(p)?;
                        Ok(Some(RunState::Blocked(id)))
                    }
                    Sys::Wait(c) => {
                        p.state = ProcState::Blocked;
                        p.wait_child = c;
                        self.save(p)?;
                        Ok(Some(RunState::Blocked(0)))
                    }
                    other => {
                        p.transcript.push_str(&Self::observation(n, &Self::sys_text(other)));
                        self.save(p)?;
                        Ok(None)
                    }
                }
            }
            Some(_) => {
                // everything from the FINAL: marker to the end of the reply is the answer (it may span lines)
                let at = reply.find("FINAL:").unwrap_or(0);
                Ok(Some(self.finish(p, ProcState::Done, reply[at + "FINAL:".len()..].trim().to_string())?))
            }
            None => {
                let t = reply.trim();
                if t.is_empty() {
                    Ok(Some(self.finish(p, ProcState::Failed, "empty model reply".into())?))
                } else {
                    Ok(Some(self.finish(p, ProcState::Done, t.to_string())?))
                }
            }
        }
    }

    /// Convenience: spawn, run, return.
    pub fn run_goal(&self, agent: &str, goal: &str) -> Result<(u64, RunState)> {
        let pid = self.spawn(agent, goal)?;
        Ok((pid, self.run(pid)?))
    }
}

fn audit_key() -> Vec<u8> {
    std::env::var("AIOS_AUDIT_KEY").map(|k| k.into_bytes()).unwrap_or_else(|_| DEFAULT_KEY.to_vec())
}
