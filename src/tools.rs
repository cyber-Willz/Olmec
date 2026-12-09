//! The tool catalogue agents act through. Each tool declares the capability it needs and a risk level
//! (which may depend on its arguments); the kernel enforces both before `run` is ever called.

use crate::error::{invalid, Result};
use crate::hitl::{Args, Risk};
use crate::kernel::{Cap, Kernel};
use crate::kg::{ACTIVE, QUARANTINED};
use crate::memory::MemKind;
use nexgraph::Id;

pub enum Outcome {
    Done(String),
    /// The tool needs a human; the process blocks on this approval request.
    Block(Id),
    /// A delegated child process is blocked; wait for it.
    Wait(u64),
}

pub struct Ctx {
    pub pid: u64,
    pub agent: String,
    /// The calling agent's clearance: tools must not return data above it.
    pub clearance: crate::classify::Level,
}

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn usage(&self) -> &'static str;
    fn describe(&self) -> &'static str;
    fn cap(&self) -> Cap;
    fn risk(&self, _a: &Args) -> Risk {
        Risk::Low
    }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome>;
}

pub(crate) fn req<'a>(a: &'a Args, key: &str) -> Result<&'a str> {
    match a.get(key) {
        Some(v) if !v.trim().is_empty() => Ok(v.trim()),
        _ => invalid(format!("missing argument '{key}'")),
    }
}

pub(crate) fn done(s: impl Into<String>) -> Result<Outcome> {
    Ok(Outcome::Done(s.into()))
}

pub fn builtin() -> Vec<Box<dyn Tool>> {
    let base: Vec<Box<dyn Tool>> = vec![
        Box::new(KgLookup),
        Box::new(KgSearch),
        Box::new(KgIngest),
        Box::new(KgAssert),
        Box::new(KgRetract),
        Box::new(KgConsistency),
        Box::new(MemoryStore),
        Box::new(MemoryRecall),
        Box::new(GnnTrain),
        Box::new(GnnRelated),
        Box::new(AskHuman),
        Box::new(Delegate),
        Box::new(ExportKg),
    ];
    base.into_iter().chain(crate::ext_tools::ext()).chain(crate::cortex::tools()).collect()
}

struct KgLookup;
impl Tool for KgLookup {
    fn name(&self) -> &'static str { "kg_lookup" }
    fn usage(&self) -> &'static str { "kg_lookup(query)" }
    fn describe(&self) -> &'static str { "facts about the entities named in the query (falls back to nearest entity)" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let q = req(a, "query")?;
        let ents: Vec<_> = k.resolve_entities(q).into_iter().filter(|e| k.kg.entity_level(*e) <= ctx.clearance).collect();
        if ents.is_empty() {
            return done("no matching entities");
        }
        let now = k.env.clock.now() as i64;
        let mut lines = Vec::new();
        for e in ents.iter().take(4) {
            let visible: Vec<_> = k.kg.facts_about(*e, false).into_iter().filter(|f| f.level <= ctx.clearance).collect();
            let (cur, other): (Vec<_>, Vec<_>) = visible.into_iter().partition(|f| f.valid.contains(now));
            lines.push(format!("{} [{}]:", k.kg.entity_name(*e), k.kg.entity_kind(*e)));
            for f in cur.iter().take(8) {
                lines.push(format!("  {f}"));
            }
            if cur.is_empty() {
                lines.push("  (no currently valid facts)".into());
            }
            if !other.is_empty() {
                lines.push(format!("  (+{} past or future facts; use kg_timeline / kg_as_of)", other.len()));
            }
        }
        done(lines.join("\n"))
    }
}

struct KgSearch;
impl Tool for KgSearch {
    fn name(&self) -> &'static str { "kg_search" }
    fn usage(&self) -> &'static str { "kg_search(query)" }
    fn describe(&self) -> &'static str { "nearest entities by embedding similarity" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let hits: Vec<_> = k.kg.search(req(a, "query")?, 8).into_iter().filter(|h| k.kg.entity_level(h.id) <= ctx.clearance).take(5).collect();
        done(hits.iter().map(|h| format!("{} [{}] sim {:.2}", h.name, h.kind, h.similarity)).collect::<Vec<_>>().join("\n"))
    }
}

struct KgIngest;
impl Tool for KgIngest {
    fn name(&self) -> &'static str { "kg_ingest" }
    fn usage(&self) -> &'static str { "kg_ingest(text)" }
    fn describe(&self) -> &'static str { "extract facts from text into the knowledge graph (uncertain or contradicting facts go to human review)" }
    fn cap(&self) -> Cap { Cap::KgWrite }
    fn risk(&self, _: &Args) -> Risk { Risk::Medium }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let text = req(a, "text")?;
        let res = k.kg.ingest(text, &format!("agent:{}", ctx.agent))?;
        let (mut act, mut quar) = (0, Vec::new());
        for (s, p, o, out) in &res {
            if out.status == ACTIVE {
                act += 1;
            } else if out.status == QUARANTINED {
                let why = if out.conflicts.is_empty() { format!("low confidence ({:.2})", out.confidence) } else { "contradicts an active fact".to_string() };
                let r = k.review_fact(out.edge, ctx.pid, &ctx.agent, &why)?;
                quar.push(format!("({s}) -[{p}]-> ({o}): {why}, review #{}", r.id));
            }
        }
        done(format!("extracted {} triples: {act} active, {} quarantined{}{}", res.len(), quar.len(), if quar.is_empty() { "" } else { "\n" }, quar.join("\n")))
    }
}

struct KgAssert;
impl Tool for KgAssert {
    fn name(&self) -> &'static str { "kg_assert" }
    fn usage(&self) -> &'static str { "kg_assert(subject, predicate, object, confidence)" }
    fn describe(&self) -> &'static str { "assert one fact with a confidence in [0,1]" }
    fn cap(&self) -> Cap { Cap::KgWrite }
    fn risk(&self, _: &Args) -> Risk { Risk::Medium }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let conf = a.get("confidence").and_then(|c| c.parse().ok()).unwrap_or(0.8);
        let o = k.kg.assert_fact(req(a, "subject")?, req(a, "predicate")?, req(a, "object")?, conf, &format!("agent:{}", ctx.agent))?;
        if o.status == QUARANTINED {
            let r = k.review_fact(o.edge, ctx.pid, &ctx.agent, if o.conflicts.is_empty() { "low confidence" } else { "contradicts an active fact" })?;
            return done(format!("fact quarantined pending human review #{}", r.id));
        }
        done(format!("fact {} (confidence {:.2})", o.status, o.confidence))
    }
}

struct KgRetract;
impl Tool for KgRetract {
    fn name(&self) -> &'static str { "kg_retract" }
    fn usage(&self) -> &'static str { "kg_retract(subject, predicate, object)" }
    fn describe(&self) -> &'static str { "retract a fact (requires human approval)" }
    fn cap(&self) -> Cap { Cap::KgRetract }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        match k.kg.retract_triple(req(a, "subject")?, req(a, "predicate")?, req(a, "object")?)? {
            Some(e) => done(format!("retracted fact edge #{e}")),
            None => done("no such fact"),
        }
    }
}

struct KgConsistency;
impl Tool for KgConsistency {
    fn name(&self) -> &'static str { "kg_consistency" }
    fn usage(&self) -> &'static str { "kg_consistency()" }
    fn describe(&self) -> &'static str { "find contradictions, quarantine the weaker side, queue unreviewed quarantined facts for humans, report GNN-surprising facts" }
    fn cap(&self) -> Cap { Cap::KgWrite }
    fn run(&self, k: &Kernel, ctx: &Ctx, _: &Args) -> Result<Outcome> {
        let mut out = Vec::new();
        for (x, y) in k.kg.find_contradictions() {
            let (fx, fy) = (k.kg.fact(x).unwrap(), k.kg.fact(y).unwrap());
            let weaker = if fx.confidence <= fy.confidence { &fx } else { &fy };
            k.kg.set_status(weaker.edge, QUARANTINED, None)?;
            out.push(format!("contradiction: {fx} vs {fy}; quarantined the weaker"));
        }
        let mut queued = 0;
        for f in k.kg.facts_by_status(QUARANTINED) {
            let key = crate::hitl::request_key(crate::hitl::ApprovalKind::FactReview, "kernel", 0, "review_fact", &[("edge".to_string(), f.edge.to_string())].into_iter().collect());
            if k.hitl.find_by_key(&key).is_none() {
                k.review_fact(f.edge, ctx.pid, &ctx.agent, "quarantined fact awaiting review")?;
                queued += 1;
            }
        }
        out.push(format!("{queued} quarantined facts queued for human review"));
        if k.gnn.is_trained() {
            for e in k.gnn.edge_scores()?.iter().take(3) {
                out.push(format!("unexpected under link model (informational): {} - {} surprise {:.2}", e.a_name, e.b_name, e.surprise));
            }
        }
        done(out.join("\n"))
    }
}

struct MemoryStore;
impl Tool for MemoryStore {
    fn name(&self) -> &'static str { "memory_store" }
    fn usage(&self) -> &'static str { "memory_store(text, importance)" }
    fn describe(&self) -> &'static str { "save an episodic memory" }
    fn cap(&self) -> Cap { Cap::MemWrite }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let imp = a.get("importance").and_then(|c| c.parse().ok()).unwrap_or(0.5);
        let id = k.mem.remember(MemKind::Episodic, req(a, "text")?, imp, &ctx.agent)?;
        done(format!("stored memory #{id}"))
    }
}

struct MemoryRecall;
impl Tool for MemoryRecall {
    fn name(&self) -> &'static str { "memory_recall" }
    fn usage(&self) -> &'static str { "memory_recall(query)" }
    fn describe(&self) -> &'static str { "retrieve relevant long-term memories" }
    fn cap(&self) -> Cap { Cap::MemRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let r = k.mem.recall_for(req(a, "query")?, 4, ctx.clearance)?;
        done(r.iter().filter(|m| m.similarity > 0.15).map(|m| format!("({}) {}", m.kind, m.text)).collect::<Vec<_>>().join("\n"))
    }
}

struct GnnTrain;
impl Tool for GnnTrain {
    fn name(&self) -> &'static str { "gnn_train" }
    fn usage(&self) -> &'static str { "gnn_train()" }
    fn describe(&self) -> &'static str { "train the HilbNet link and kind models on the knowledge graph; file proposals for humans" }
    fn cap(&self) -> Cap { Cap::Gnn }
    fn run(&self, k: &Kernel, ctx: &Ctx, _: &Args) -> Result<Outcome> {
        let mut out = Vec::new();
        match k.gnn.train_link() {
            Ok(r) => out.push(format!(
                "link model: {} nodes, {} facts, loss {:.3} -> {:.3}, held-out AUC {} vs no-graph baseline {}",
                r.nodes, r.facts, r.first_loss, r.last_loss,
                r.holdout_auc.map(|x| format!("{x:.3}")).unwrap_or("n/a (graph too small)".into()),
                r.baseline_auc.map(|x| format!("{x:.3}")).unwrap_or("n/a".into())
            )),
            Err(e) => out.push(format!("link model skipped: {e}")),
        }
        match k.gnn.train_kind() {
            Ok(r) => {
                out.push(format!(
                    "kind model: {} labelled, classes {:?}, held-out accuracy {} vs majority {}",
                    r.labelled, r.classes,
                    r.holdout_accuracy.map(|x| format!("{x:.2}")).unwrap_or("n/a".into()),
                    r.majority_baseline.map(|x| format!("{x:.2}")).unwrap_or("n/a".into())
                ));
                let preds = k.gnn.predict_kinds()?;
                for p in preds.iter().take(10) {
                    k.propose_kind(&p.name, &p.kind, p.confidence, ctx.pid, &ctx.agent)?;
                }
                out.push(format!("{} kind proposals queued for human review", preds.len().min(10)));
            }
            Err(e) => out.push(format!("kind model skipped: {e}")),
        }
        done(out.join("\n"))
    }
}

struct GnnRelated;
impl Tool for GnnRelated {
    fn name(&self) -> &'static str { "gnn_related" }
    fn usage(&self) -> &'static str { "gnn_related(query, propose)" }
    fn describe(&self) -> &'static str { "entities the GNN thinks are related to the query entity but not yet linked; propose=true files link proposals" }
    fn cap(&self) -> Cap { Cap::Gnn }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        if !k.gnn.is_trained() {
            return done("GNN not trained yet");
        }
        let Some(e) = k.resolve_entities(req(a, "query")?).first().copied() else { return done("no matching entity") };
        let c = k.gnn.related(e, 3)?;
        let name = k.kg.entity_name(e);
        if a.get("propose").map(|v| v == "true").unwrap_or(false) {
            for x in &c {
                k.propose_link(&name, &x.name, x.probability, ctx.pid, &ctx.agent)?;
            }
        }
        done(c.iter().map(|x| format!("{name} ~ {} (p={:.2}, suggestion only)", x.name, x.probability)).collect::<Vec<_>>().join("\n"))
    }
}

struct AskHuman;
impl Tool for AskHuman {
    fn name(&self) -> &'static str { "ask_human" }
    fn usage(&self) -> &'static str { "ask_human(question)" }
    fn describe(&self) -> &'static str { "ask the human operator; the process pauses until answered" }
    fn cap(&self) -> Cap { Cap::AskHuman }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let r = k.hitl.file(crate::hitl::ApprovalKind::Question, &ctx.agent, ctx.pid, "ask_human", a, Risk::Low, req(a, "question")?)?;
        let r = k.hitl.consult(r)?;
        if r.status == crate::hitl::PENDING { Ok(Outcome::Block(r.id)) } else { done(format!("HUMAN ANSWER: {}", r.answer)) }
    }
}

struct Delegate;
impl Tool for Delegate {
    fn name(&self) -> &'static str { "delegate" }
    fn usage(&self) -> &'static str { "delegate(agent, goal)" }
    fn describe(&self) -> &'static str { "hand a sub-goal to another agent and wait for its result" }
    fn cap(&self) -> Cap { Cap::Delegate }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let (agent, goal) = (req(a, "agent")?, req(a, "goal")?);
        if k.depth(ctx.pid) >= 3 {
            return invalid("delegation depth limit (3) reached");
        }
        let child = k.spawn_child(agent, goal, ctx.pid)?;
        match k.run(child)? {
            crate::kernel::RunState::Done(r) => done(format!("[{agent} pid {child}] {r}")),
            crate::kernel::RunState::Blocked(_) => Ok(Outcome::Wait(child)),
            crate::kernel::RunState::Failed(e) => done(format!("ERROR: child {agent} pid {child} failed: {e}")),
        }
    }
}

struct ExportKg;
impl Tool for ExportKg {
    fn name(&self) -> &'static str { "export_kg" }
    fn usage(&self) -> &'static str { "export_kg(path)" }
    fn describe(&self) -> &'static str { "write the active knowledge graph to a Graphviz DOT file" }
    fn cap(&self) -> Cap { Cap::Export }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let path = req(a, "path")?;
        let mut s = String::from("digraph kg {\n");
        let esc = |x: &str| x.replace('"', "'");
        for f in k.kg.facts_by_status(ACTIVE) {
            s.push_str(&format!("  \"{}\" -> \"{}\" [label=\"{} ({:.2})\"];\n", esc(&f.subj_name), esc(&f.obj_name), esc(&f.pred), f.confidence));
        }
        s.push_str("}\n");
        std::fs::write(path, s)?;
        done(format!("wrote {path}"))
    }
}
