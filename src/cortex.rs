//! NexCortex integration: evidence triage over the live knowledge graph, decided by a human.
//!
//! ```text
//! AIOS knowledge graph (active, currently-valid facts the caller is cleared for)
//!   -> connected scope around the evidence            [`build_scope`]
//!   -> nexcortex KnowledgeBase (in memory, rebuilt per call) + replayed human decisions
//!   -> heat diffusion / spectral features -> connectome-RNN working memory -> (learned readout)
//!   -> explanation: kernel LLM with a grounding check, else a deterministic template
//!   -> a stored `:CortexBrief`; a human then approves / overrides / rejects / defers it
//!   -> a stored `:CortexDecision` that feeds later priors, precedent features and readout training
//! ```
//!
//! Design rules kept from the rest of the kernel:
//! * **Clearance.** The scope only contains entities and facts at or below the caller's clearance, so
//!   neither the ranking, the explanation text nor the LLM prompt can mention anything above it.
//! * **Humans decide.** The machine only proposes. Recording a decision is a `High`-risk tool call
//!   (`cortex_decide`): the approver is the operator of record, and an *edit* of the arguments is the
//!   operator naming a different entity. Nothing here acts on the world.
//! * **One store.** Briefs, decisions and trained readouts are nodes in the kernel's NexGraph database
//!   (WAL, optional encryption). The nexcortex knowledge base itself is derived and never persisted.

use crate::classify::Level;
use crate::env::{f as pf, i as pi, s as ps};
use crate::error::{invalid, Error, Result};
use crate::hitl::{Args, ApprovalKind, Risk, APPROVED};
use crate::kernel::{Cap, Kernel};
use crate::kg::ACTIVE;
use crate::tools::{done, req, Ctx, Outcome, Tool};
use nexcortex::claude::SYSTEM as EXPLAIN_SYSTEM;
use nexcortex::explain::{brief_entities, ungrounded_mentions};
use nexcortex::pipeline::{EventSpec, Pipeline, PipelineConfig, Query};
use nexcortex::readout::{self, Readout, ReadoutConfig};
use nexcortex::{Brief, Explainer, Explanation, KbBuilder, KnowledgeBase, TemplateExplainer};
use nexgraph::model::Body;
use nexgraph::{props, Id, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

fn ax(e: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("{e:#}"))
}

// ---- configuration -------------------------------------------------------------------------------

/// Tunables shared by triage and training. They are part of the readout fingerprint, so a readout is
/// only used with the configuration it was trained under.
#[derive(Clone, Debug)]
pub struct CortexConfig {
    /// Refuse scopes larger than this: memory grows roughly like 80 bytes x n^2 (see the NexCortex
    /// scalability report), so 2000 entities is about 320 MB and well under a second per query.
    pub max_entities: usize,
    /// Candidates shown to the human.
    pub top_k: usize,
    /// Severity of an entity an operator confirmed 3+ times, re-injected as weak evidence (and then
    /// excluded from the candidates). NexCortex defaults to 0.3, but recommends 0 with a readout (confirmed
    /// entities would otherwise become evidence and be unlearnable as answers), so AIOS defaults to 0:
    /// decisions still feed the precedent features and the readout. Set it to opt in to the prior loop.
    pub prior_weight: f64,
}

impl Default for CortexConfig {
    fn default() -> Self {
        CortexConfig { max_entities: 2000, top_k: 5, prior_weight: 0.0 }
    }
}

impl CortexConfig {
    /// `AIOS_CORTEX_MAX_ENTITIES`, `AIOS_CORTEX_TOP_K`, `AIOS_CORTEX_PRIOR_WEIGHT`.
    pub fn from_env() -> CortexConfig {
        let mut c = CortexConfig::default();
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<f64>().ok());
        if let Some(v) = num("AIOS_CORTEX_MAX_ENTITIES").filter(|v| *v >= 4.0) {
            c.max_entities = v as usize;
        }
        if let Some(v) = num("AIOS_CORTEX_TOP_K").filter(|v| *v >= 1.0) {
            c.top_k = v as usize;
        }
        if let Some(v) = num("AIOS_CORTEX_PRIOR_WEIGHT").filter(|v| (0.0..=1.0).contains(v)) {
            c.prior_weight = v;
        }
        c
    }

    fn pipeline(&self, top_k: Option<usize>) -> PipelineConfig {
        let mut p = PipelineConfig::default();
        p.top_k = top_k.unwrap_or(self.top_k).max(1);
        p.rerank_pool = p.rerank_pool.max(p.top_k);
        p.prior_weight = self.prior_weight;
        p
    }
}

// ---- evidence parsing ----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct EventIn {
    pub entity: String,
    pub severity: f64,
    pub note: String,
}

/// `name:severity[:note]` items separated by `;` or newlines, earliest first. Severity is in (0, 1].
/// Entity names containing `:` are not supported here.
pub fn parse_events(text: &str) -> Result<Vec<EventIn>> {
    let mut out = Vec::new();
    for item in text.split(|c| c == ';' || c == '\n').map(str::trim).filter(|x| !x.is_empty()) {
        let mut it = item.splitn(3, ':');
        let name = it.next().unwrap_or("").trim();
        let sev = it.next().map(str::trim).unwrap_or("");
        if name.is_empty() || sev.is_empty() {
            return invalid(format!("evidence '{item}' must look like name:severity[:note]"));
        }
        let severity: f64 = sev.parse().map_err(|_| Error::Invalid(format!("severity '{sev}' in '{item}' is not a number")))?;
        if !(severity > 0.0 && severity <= 1.0) {
            return invalid(format!("severity {severity} in '{item}' must be in (0, 1]"));
        }
        out.push(EventIn { entity: name.to_string(), severity, note: it.next().unwrap_or("").trim().to_string() });
    }
    if out.is_empty() {
        return invalid("no evidence given (events=\"entity:severity[:note]; ...\", earliest first)");
    }
    Ok(out)
}

// ---- scope: the part of the knowledge graph one analysis runs on ---------------------------------

#[derive(Clone, Debug)]
pub struct Scope {
    /// (name, kind), sorted by name.
    pub entities: Vec<(String, String)>,
    /// (a, b, predicate, weight); one tie per unordered pair, the strongest fact wins.
    pub ties: Vec<(String, String, String, f64)>,
}

/// The connected part of the graph around the evidence that `clearance` may see: active facts valid now,
/// weighted by (staleness-discounted) confidence. The spectral stages need one connected graph, so all
/// evidence must lie in the component of the first item; `hops` bounds how far from it we look.
pub fn build_scope(k: &Kernel, clearance: Level, seeds: &[String], hops: Option<usize>, max_entities: usize) -> Result<(Scope, Vec<String>)> {
    let now = k.env.clock.now() as i64;
    let mut seed_ids = Vec::new();
    for s in seeds {
        // Unknown and not-cleared look identical, so this is not an existence oracle.
        match k.kg.find_entity(s).filter(|e| k.kg.entity_level(*e) <= clearance) {
            Some(e) => seed_ids.push(e),
            None => return invalid(format!("no entity named '{s}'")),
        }
    }
    if seed_ids.is_empty() {
        return invalid("no evidence entities");
    }
    // strongest visible fact per unordered pair
    let mut ties: BTreeMap<(Id, Id), (String, f64)> = BTreeMap::new();
    let mut names: HashMap<Id, String> = HashMap::new();
    for fa in k.kg.facts_by_status(ACTIVE) {
        if !fa.valid.contains(now) || fa.level > clearance || fa.subj == fa.obj {
            continue;
        }
        let w = k.kg.effective_confidence(&fa, now).clamp(0.01, 1.0);
        names.entry(fa.subj).or_insert_with(|| fa.subj_name.clone());
        names.entry(fa.obj).or_insert_with(|| fa.obj_name.clone());
        let key = (fa.subj.min(fa.obj), fa.subj.max(fa.obj));
        let e = ties.entry(key).or_insert((fa.pred.clone(), 0.0));
        if w > e.1 {
            *e = (fa.pred.clone(), w);
        }
    }
    let mut adj: HashMap<Id, Vec<Id>> = HashMap::new();
    for (a, b) in ties.keys() {
        adj.entry(*a).or_default().push(*b);
        adj.entry(*b).or_default().push(*a);
    }
    let mut depth: HashMap<Id, usize> = HashMap::new();
    let mut q = VecDeque::new();
    depth.insert(seed_ids[0], 0);
    q.push_back(seed_ids[0]);
    while let Some(u) = q.pop_front() {
        let d = depth[&u];
        if hops.map_or(false, |h| d >= h) {
            continue;
        }
        for &v in adj.get(&u).map(|x| x.as_slice()).unwrap_or(&[]) {
            if !depth.contains_key(&v) {
                depth.insert(v, d + 1);
                q.push_back(v);
            }
        }
    }
    let lost: Vec<String> = seed_ids.iter().zip(seeds).filter(|(id, _)| !depth.contains_key(id)).map(|(_, n)| n.clone()).collect();
    if !lost.is_empty() {
        return invalid(format!(
            "evidence {} is not connected to '{}'{} through facts visible to you; the spectral stages need all evidence in one connected graph",
            lost.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", "),
            seeds[0],
            hops.map(|h| format!(" within {h} hop(s)")).unwrap_or_default()
        ));
    }
    if depth.len() < 4 {
        return invalid(format!("only {} connected entit{} around the evidence; the analysis needs at least 4", depth.len(), if depth.len() == 1 { "y" } else { "ies" }));
    }
    if depth.len() > max_entities {
        return invalid(format!(
            "{} connected entities around the evidence exceed the limit of {max_entities}; restrict the scope with hops=N (or raise AIOS_CORTEX_MAX_ENTITIES; memory grows ~80 bytes x n^2)",
            depth.len()
        ));
    }
    let mut ents: Vec<(String, String)> = depth
        .keys()
        .map(|id| {
            let kind = k.kg.entity_kind(*id);
            (names.get(id).cloned().unwrap_or_else(|| k.kg.entity_name(*id)), if kind.is_empty() { "entity".to_string() } else { kind })
        })
        .collect();
    ents.sort();
    let canon: Vec<String> = seed_ids.iter().map(|id| names.get(id).cloned().unwrap_or_else(|| k.kg.entity_name(*id))).collect();
    let tie_list: Vec<(String, String, String, f64)> = ties
        .into_iter()
        .filter(|((a, b), _)| depth.contains_key(a) && depth.contains_key(b))
        .map(|((a, b), (p, w))| (names.get(&a).cloned().unwrap_or_default(), names.get(&b).cloned().unwrap_or_default(), p, w))
        .collect();
    Ok((Scope { entities: ents, ties: tie_list }, canon))
}

// ---- stored briefs / decisions ---------------------------------------------------------------------

fn strs(b: &Body, key: &str) -> Vec<String> {
    match b.props().get(key) {
        Some(Value::List(l)) => l.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

fn floats(b: &Body, key: &str) -> Vec<f64> {
    match b.props().get(key) {
        Some(Value::List(l)) => l.iter().filter_map(|v| v.as_f64()).collect(),
        _ => Vec::new(),
    }
}

fn str_list(v: &[String]) -> Value {
    Value::List(v.iter().map(|s| Value::Str(s.clone())).collect())
}

/// What `cortex_decide` needs to know about the brief a human was shown.
#[derive(Clone, Debug)]
pub struct StoredBrief {
    pub id: Id,
    pub question: String,
    pub level: Level,
    pub confidence: f64,
    pub candidates: Vec<String>,
    /// Evidence the human saw, prior seeds excluded.
    pub evidence: Vec<(String, f64)>,
    /// Every entity the analysis ran on (a human override must name one of them).
    pub scope: Vec<String>,
    pub agent: String,
}

pub fn load_brief(k: &Kernel, id: Id, clearance: Level) -> Result<StoredBrief> {
    let b = k.env.db.read(|v| {
        v.node(id).filter(|b| b.has_label("CortexBrief")).map(|b| StoredBrief {
            id,
            question: ps(b, "question"),
            level: Level::from_i(pi(b, "level")),
            confidence: pf(b, "confidence"),
            candidates: strs(b, "candidates"),
            evidence: strs(b, "ev_names").into_iter().zip(floats(b, "ev_sev")).collect(),
            scope: strs(b, "scope"),
            agent: ps(b, "agent"),
        })
    });
    // not found and not cleared look the same
    match b.filter(|b| b.level <= clearance) {
        Some(b) => Ok(b),
        None => invalid(format!("no brief #{id}")),
    }
}

#[derive(Clone, Debug)]
pub struct StoredDecision {
    pub id: Id,
    pub brief: i64,
    pub kind: String,
    pub operator: String,
    pub via: String,
    pub question: String,
    pub note: String,
    pub confidence: f64,
    pub level: Level,
    pub chosen: Option<String>,
    pub refused: Option<String>,
    pub evidence: Vec<(String, f64)>,
    pub at: i64,
}

/// Every stored decision, oldest first.
pub fn stored_decisions(k: &Kernel) -> Vec<StoredDecision> {
    let mut out: Vec<StoredDecision> = k.env.db.read(|v| {
        v.nodes_with_label("CortexDecision")
            .into_iter()
            .filter_map(|id| {
                let b = v.node(id)?;
                let opt = |key: &str| Some(ps(b, key)).filter(|x| !x.is_empty());
                Some(StoredDecision {
                    id,
                    brief: pi(b, "brief"),
                    kind: ps(b, "kind"),
                    operator: ps(b, "operator"),
                    via: ps(b, "via"),
                    question: ps(b, "question"),
                    note: ps(b, "note"),
                    confidence: pf(b, "confidence"),
                    level: Level::from_i(pi(b, "level")),
                    chosen: opt("chosen"),
                    refused: opt("refused"),
                    evidence: strs(b, "ev_names").into_iter().zip(floats(b, "ev_sev")).collect(),
                    at: pi(b, "at"),
                })
            })
            .collect()
    });
    out.sort_by_key(|d| d.id);
    out
}

/// Build the nexcortex knowledge base for `scope` and replay the decisions this caller may see, in order,
/// so confirmation counters, priors and precedent features exist exactly as if they had been logged in it.
/// Returns (kb, replayed, skipped); skipped decisions name entities outside the scope.
fn build_kb(k: &Kernel, clearance: Level, scope: &Scope) -> Result<(KnowledgeBase, usize, usize)> {
    let mut b = KbBuilder::new();
    for (n, kind) in &scope.entities {
        b = b.entity(n, kind);
    }
    for (a, c, p, w) in &scope.ties {
        b = b.relate(a, c, p, *w);
    }
    let mut kb = b.build().map_err(ax)?;
    let (mut ok, mut skipped) = (0, 0);
    for d in stored_decisions(k).into_iter().filter(|d| d.level <= clearance) {
        let chosen: Vec<String> = d.chosen.iter().cloned().collect();
        let refused: Vec<String> = d.refused.iter().cloned().collect();
        if chosen.iter().chain(&refused).any(|n| kb.entity(n).is_none()) {
            skipped += 1;
            continue;
        }
        match kb.record_decision_logged(&d.kind, &d.question, &d.operator, &d.note, d.confidence, &chosen, &chosen, &refused, &d.evidence) {
            Ok(_) => ok += 1,
            Err(_) => skipped += 1,
        }
    }
    Ok((kb, ok, skipped))
}

// ---- explanation through the kernel's LLM -----------------------------------------------------------

/// Stage 4 on the kernel's own LLM backend. The model sees only the fact sheet (which already respects the
/// caller's clearance); its text must name the top candidate and mention no other entity of the scope, or it
/// is shown as *unverified* behind the deterministic template. The offline `RuleLlm` is not a language
/// model, so it always gets the template. The explanation never changes the ranking.
pub struct KernelExplainer<'a> {
    pub k: &'a Kernel,
    pub known: Vec<String>,
}

impl Explainer for KernelExplainer<'_> {
    fn explain(&self, brief: &Brief) -> anyhow::Result<Explanation> {
        let template = |why: Option<String>| -> anyhow::Result<Explanation> {
            let mut e = TemplateExplainer.explain(brief)?;
            e.warnings.extend(why);
            Ok(e)
        };
        if !self.k.llm.is_language_model() {
            return template(None);
        }
        let text = match self.k.llm.complete(EXPLAIN_SYSTEM, &format!("{}\nExplain this result.", brief.facts())) {
            Ok(t) if !t.trim().is_empty() => t.trim().to_string(),
            Ok(_) => return template(Some("the model returned no text; showing the deterministic template".into())),
            Err(e) => return template(Some(format!("model explanation unavailable ({e}); showing the deterministic template"))),
        };
        let allowed = brief_entities(brief);
        let stray = ungrounded_mentions(&text, &self.known, &allowed);
        let names_top = brief.candidates.first().map_or(true, |c| text.to_lowercase().contains(&c.entity.to_lowercase()));
        let mut warnings = Vec::new();
        if !names_top {
            warnings.push("model text does not mention the top candidate".to_string());
        }
        if !stray.is_empty() {
            warnings.push(format!("model text mentions entities outside the brief: {}", stray.join(", ")));
        }
        if warnings.is_empty() {
            return Ok(Explanation { text, source: "kernel-llm", grounded: true, warnings });
        }
        let mut t = TemplateExplainer.explain(brief)?;
        warnings.push("model text failed the grounding check and is shown only as unverified".into());
        t.text = format!("{}\n\n[unverified model text] {}", t.text, text);
        t.source = "kernel-llm";
        t.grounded = false;
        t.warnings = warnings;
        Ok(t)
    }
}

// ---- readouts in the kernel database ------------------------------------------------------------------

static TMP_N: AtomicU64 = AtomicU64::new(0);

/// A private scratch directory (the nexcortex readout format is file based).
fn with_scratch<T>(f: impl FnOnce(&std::path::Path) -> Result<T>) -> Result<T> {
    let dir = std::env::temp_dir().join(format!("aios_cortex_{}_{}_{}", std::process::id(), TMP_N.fetch_add(1, Ordering::Relaxed), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)));
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
    }
    #[cfg(not(unix))]
    std::fs::create_dir(&dir)?;
    let r = f(&dir.join("readout.txt"));
    let _ = std::fs::remove_dir_all(&dir);
    r
}

fn readout_text(r: &Readout) -> Result<String> {
    with_scratch(|p| {
        r.save(p).map_err(ax)?;
        Ok(std::fs::read_to_string(p)?)
    })
}

fn readout_from_text(t: &str) -> Result<Readout> {
    with_scratch(|p| {
        std::fs::write(p, t)?;
        Readout::load(p).map_err(ax)
    })
}

/// Attach the stored readout trained for exactly this graph state, configuration and clearance, if it beat
/// the untrained rule when it was evaluated. Returns a caveat for the brief when a readout exists but cannot
/// be used.
fn attach_readout(k: &Kernel, clearance: Level, pipe: &mut Pipeline) -> Option<String> {
    let fp = format!("{:016x}", pipe.fingerprint());
    let stored: Vec<(String, String, bool, Level)> = k.env.db.read(|v| {
        v.nodes_with_label("CortexReadout")
            .into_iter()
            .filter_map(|id| v.node(id).map(|b| (ps(b, "fp"), ps(b, "text"), matches!(b.props().get("useful"), Some(Value::Bool(true))), Level::from_i(pi(b, "level")))))
            .collect()
    });
    let visible: Vec<_> = stored.into_iter().filter(|(_, _, _, l)| *l <= clearance).collect();
    if visible.is_empty() {
        return None;
    }
    match visible.iter().rev().find(|(f, ..)| *f == fp) {
        Some((_, _, false, _)) => Some("a learned readout exists for this graph but did not beat the untrained reservoir rule on held-out decisions; not used".into()),
        Some((_, text, true, _)) => match readout_from_text(text).and_then(|r| pipe.set_readout(r).map_err(ax)) {
            Ok(()) => None,
            Err(e) => Some(format!("learned readout could not be attached ({e}); using the fixed reservoir rule")),
        },
        None => Some("learned readouts exist, but none was trained for this exact graph state and configuration (the knowledge graph changed since); using the fixed reservoir rule; retrain with `aios cortex train`".into()),
    }
}

// ---- triage ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TriageRequest {
    pub question: String,
    pub events: Vec<EventIn>,
    pub hops: Option<usize>,
    pub top_k: Option<usize>,
}

#[derive(Debug)]
pub struct Triage {
    pub brief_id: Id,
    pub brief: Brief,
    pub explanation: Explanation,
    pub scope_size: usize,
    pub replayed: usize,
}

impl Triage {
    pub fn render(&self) -> String {
        let mut s = format!("BRIEF #{} (analysed {} connected entities; {} earlier human decision(s) replayed)\n", self.brief_id, self.scope_size, self.replayed);
        s.push_str(&self.brief.facts());
        s.push_str(&format!("\nEXPLANATION [{}{}]:\n{}\n", self.explanation.source, if self.explanation.grounded { "" } else { ", NOT grounded" }, self.explanation.text));
        for w in &self.explanation.warnings {
            s.push_str(&format!("  ! {w}\n"));
        }
        s.push_str(&format!(
            "\nNothing has been done. A human decides: cortex_decide(brief={}, kind=approve|override|reject|defer, entity=<name>, note=<why>)",
            self.brief_id
        ));
        s
    }
}

/// Rank which entities the evidence implicates and store the brief for a later human decision.
pub fn triage(k: &Kernel, clearance: Level, agent: &str, req: &TriageRequest) -> Result<Triage> {
    let cfg = CortexConfig::from_env();
    let seeds: Vec<String> = req.events.iter().map(|e| e.entity.clone()).collect();
    let (scope, canon) = build_scope(k, clearance, &seeds, req.hops, cfg.max_entities)?;
    let (kb, replayed, skipped) = build_kb(k, clearance, &scope)?;
    let known: Vec<String> = scope.entities.iter().map(|e| e.0.clone()).collect();
    let mut pipe = Pipeline::new(kb, cfg.pipeline(None)).map_err(ax)?; // top_k is part of the readout fingerprint: trim below instead
    let readout_flag = attach_readout(k, clearance, &mut pipe);
    let q = Query {
        question: req.question.clone(),
        events: req.events.iter().zip(&canon).map(|(e, name)| EventSpec { entity: name.clone(), severity: e.severity, note: e.note.clone() }).collect(),
    };
    let mut brief = pipe.analyze(&q).map_err(ax)?.brief;
    if let Some(n) = req.top_k.filter(|n| *n >= 1 && *n < brief.candidates.len()) {
        brief.candidates.truncate(n);
    }
    if let Some(f) = readout_flag {
        brief.flags.push(f);
    }
    if skipped > 0 {
        brief.flags.push(format!("{skipped} earlier decision(s) name entities outside this graph scope and were not used"));
    }
    let explanation = KernelExplainer { k, known }.explain(&brief).map_err(ax)?;
    let shown: Vec<&nexcortex::Evidence> = brief.evidence.iter().filter(|e| !e.from_prior).collect();
    let mut t = k.env.db.begin();
    let id = t.create_node(
        &["CortexBrief"],
        props([
            ("question", Value::Str(brief.question.clone())),
            ("level", Value::Int(clearance.as_i())),
            ("agent", Value::Str(agent.to_string())),
            ("confidence", Value::Float(brief.confidence)),
            ("candidates", str_list(&brief.candidates.iter().map(|c| c.entity.clone()).collect::<Vec<_>>())),
            ("ev_names", str_list(&shown.iter().map(|e| e.entity.clone()).collect::<Vec<_>>())),
            ("ev_sev", Value::List(shown.iter().map(|e| Value::Float(e.severity)).collect())),
            ("scope", str_list(&scope.entities.iter().map(|e| e.0.clone()).collect::<Vec<_>>())),
            ("created", Value::Int(k.env.clock.now() as i64)),
        ]),
    )?;
    t.commit()?;
    Ok(Triage { brief_id: id, brief, explanation, scope_size: scope.entities.len(), replayed })
}

// ---- the human decision -----------------------------------------------------------------------------------

/// Record what the human decided about a brief. `kind` is `approve` (act on a candidate), `override` (the
/// human names another entity of the analysed scope), `reject` (none of the candidates) or `defer`.
/// Validation mirrors nexcortex: nothing is written when it fails, and a brief takes one decision.
#[allow(clippy::too_many_arguments)]
pub fn decide(k: &Kernel, clearance: Level, pid: u64, operator: &str, via: &str, brief: Id, kind: &str, entity: Option<&str>, note: &str) -> Result<Id> {
    let b = load_brief(k, brief, clearance)?;
    if let Some(d) = stored_decisions(k).into_iter().find(|d| d.brief == brief as i64) {
        return invalid(format!("brief #{brief} already has decision #{} ({} by {})", d.id, d.kind, d.operator));
    }
    let top = b.candidates.first().cloned();
    let (chosen, refused): (Option<String>, Option<String>) = match kind {
        "approve" => {
            let e = entity.map(str::trim).filter(|e| !e.is_empty()).ok_or_else(|| Error::Invalid("approve needs entity=<one of the candidates>".into()))?;
            match b.candidates.iter().find(|c| c.eq_ignore_ascii_case(e)) {
                Some(c) => (Some(c.clone()), None),
                None => return invalid(format!("'{e}' is not one of the candidates in brief #{brief}; use kind=override to name another entity")),
            }
        }
        "override" => {
            let e = entity.map(str::trim).filter(|e| !e.is_empty()).ok_or_else(|| Error::Invalid("override needs entity=<name>".into()))?;
            match b.scope.iter().find(|c| c.eq_ignore_ascii_case(e)) {
                Some(c) if b.evidence.iter().any(|(n, _)| n == c) => return invalid(format!("'{c}' is itself evidence in brief #{brief}")),
                Some(c) => (Some(c.clone()), top),
                None => return invalid(format!("'{e}' is not an entity of the graph that brief #{brief} analysed")),
            }
        }
        "reject" => (None, top),
        "defer" => (None, None),
        o => return invalid(format!("unknown decision kind '{o}' (approve | override | reject | defer)")),
    };
    let mut t = k.env.db.begin();
    let mut p = props([
        ("brief", Value::Int(brief as i64)),
        ("kind", Value::Str(kind.to_string())),
        ("operator", Value::Str(operator.to_string())),
        ("via", Value::Str(via.to_string())),
        ("question", Value::Str(b.question.clone())),
        ("note", Value::Str(note.to_string())),
        ("confidence", Value::Float(b.confidence)),
        ("level", Value::Int(b.level.as_i())),
        ("chosen", Value::Str(chosen.clone().unwrap_or_default())),
        ("refused", Value::Str(refused.clone().unwrap_or_default())),
        ("at", Value::Int(k.env.clock.now() as i64)),
    ]);
    p.insert("ev_names".into(), str_list(&b.evidence.iter().map(|e| e.0.clone()).collect::<Vec<_>>()));
    p.insert("ev_sev".into(), Value::List(b.evidence.iter().map(|e| Value::Float(e.1)).collect()));
    let id = t.create_node(&["CortexDecision"], p)?;
    t.commit()?;
    k.audit.log(pid, via, "cortex_decision", &format!("#{id} {kind} on brief #{brief}{} by {operator}", chosen.map(|c| format!(" -> {c}")).unwrap_or_default()))?;
    Ok(id)
}

/// Recorded decisions the caller may see, newest last.
pub fn history(k: &Kernel, clearance: Level, limit: usize) -> Vec<StoredDecision> {
    let all: Vec<StoredDecision> = stored_decisions(k).into_iter().filter(|d| d.level <= clearance).collect();
    let skip = all.len().saturating_sub(limit);
    all.into_iter().skip(skip).collect()
}

impl StoredDecision {
    pub fn line(&self) -> String {
        format!(
            "#{} brief #{} {:<8} {}{} by {}{} - {}",
            self.id,
            self.brief,
            self.kind,
            self.chosen.as_deref().unwrap_or("-"),
            self.refused.as_ref().map(|r| format!(" (turned down {r})")).unwrap_or_default(),
            self.operator,
            if self.via.is_empty() { String::new() } else { format!(" via {}", self.via) },
            self.question
        )
    }
}

// ---- training the readout ----------------------------------------------------------------------------------

/// Fit the learned readout for the graph around `seed` from the human decisions logged in it, evaluate it
/// held out, and store it. It is attached by [`triage`] only for this exact graph state and configuration,
/// and only if it beat the untrained reservoir rule. Returns the printable evaluation.
pub fn train(k: &Kernel, clearance: Level, seed: &str) -> Result<String> {
    let cfg = CortexConfig::from_env();
    let (scope, _) = build_scope(k, clearance, &[seed.to_string()], None, cfg.max_entities)?;
    let (kb, replayed, skipped) = build_kb(k, clearance, &scope)?;
    let pipe = Pipeline::new(kb, cfg.pipeline(None)).map_err(ax)?;
    let (model, report, set) = readout::train(&pipe, &ReadoutConfig::default()).map_err(ax)?;
    let useful = report.learned_loo.top1 > report.reservoir_rule.top1;
    let text = readout_text(&model)?;
    let mut t = k.env.db.begin();
    t.create_node(
        &["CortexReadout"],
        props([
            ("fp", Value::Str(format!("{:016x}", pipe.fingerprint()))),
            ("text", Value::Str(text)),
            ("useful", Value::Bool(useful)),
            ("level", Value::Int(clearance.as_i())),
            ("n_train", Value::Int(model.n_train as i64)),
            ("created", Value::Int(k.env.clock.now() as i64)),
        ]),
    )?;
    t.commit()?;
    let mut out = format!("{report}\nreplayed {replayed} decision(s), {skipped} outside this graph; skipped as training examples: {} without logged evidence, {} reject/defer, {} unknown entities, {} chose evidence\n", set.skipped.legacy, set.skipped.no_label, set.skipped.unknown_entity, set.skipped.chose_evidence);
    out.push_str(if useful {
        "held-out top-1 beats the untrained reservoir rule: stored and will be used for this exact graph state"
    } else {
        "WARNING: held-out top-1 does not beat the untrained reservoir rule: stored but NOT used"
    });
    if cfg.prior_weight > 0.0 {
        out.push_str(&format!("\nnote: AIOS_CORTEX_PRIOR_WEIGHT={} re-injects confirmed entities as evidence and removes them from the candidates; NexCortex recommends 0 with a readout", cfg.prior_weight));
    }
    Ok(out)
}

// ---- tools ----------------------------------------------------------------------------------------------------

pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![Box::new(CortexTriage), Box::new(CortexDecide), Box::new(CortexHistory)]
}

fn opt_usize(a: &Args, key: &str) -> Result<Option<usize>> {
    match a.get(key).map(|v| v.trim()).filter(|v| !v.is_empty()) {
        None => Ok(None),
        Some(v) => v.parse::<usize>().map(Some).map_err(|_| Error::Invalid(format!("{key} must be a non-negative integer"))),
    }
}

struct CortexTriage;
impl Tool for CortexTriage {
    fn name(&self) -> &'static str { "cortex_triage" }
    fn usage(&self) -> &'static str { "cortex_triage(events, question, hops, top)" }
    fn describe(&self) -> &'static str {
        "rank the entities most implicated by observed evidence (events=\"entity:severity[:note]; ...\", earliest first) with heat diffusion + connectome-RNN working memory over the facts you may read; stores a brief a human then decides on (cortex_decide); does not act"
    }
    fn cap(&self) -> Cap { Cap::Cortex }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let events = parse_events(req(a, "events")?)?;
        let question = a.get("question").map(|q| q.trim().to_string()).filter(|q| !q.is_empty()).unwrap_or_else(|| format!("Which entities are most implicated by {}?", events.iter().map(|e| e.entity.as_str()).collect::<Vec<_>>().join(", ")));
        let t = triage(k, ctx.clearance, &ctx.agent, &TriageRequest { question, events, hops: opt_usize(a, "hops")?, top_k: opt_usize(a, "top")? })?;
        done(t.render())
    }
}

/// The operator of record for a tool call that a human approved (or edited): the approver(s).
fn approver(k: &Kernel, ctx: &Ctx, tool: &str) -> String {
    k.hitl
        .all()
        .into_iter()
        .filter(|r| r.kind == ApprovalKind::ToolCall && r.agent == ctx.agent && r.pid == ctx.pid && r.action == tool && r.status == APPROVED && !r.decided_by.is_empty())
        .max_by_key(|r| r.id)
        .map(|r| r.decided_by)
        .unwrap_or_else(|| format!("agent:{}", ctx.agent))
}

struct CortexDecide;
impl Tool for CortexDecide {
    fn name(&self) -> &'static str { "cortex_decide" }
    fn usage(&self) -> &'static str { "cortex_decide(brief, kind, entity, note)" }
    fn describe(&self) -> &'static str {
        "propose the human decision on a triage brief: kind=approve entity=<candidate> | override entity=<other entity> | reject | defer. A human must approve; editing the arguments is the human naming their own choice; the approver is recorded as the operator"
    }
    fn cap(&self) -> Cap { Cap::CortexDecide }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let brief: Id = req(a, "brief")?.trim_start_matches('#').parse().map_err(|_| Error::Invalid("brief must be the number from cortex_triage".into()))?;
        let kind = req(a, "kind")?.to_lowercase();
        let operator = approver(k, ctx, self.name());
        let id = decide(k, ctx.clearance, ctx.pid, &operator, &ctx.agent, brief, &kind, a.get("entity").map(|s| s.as_str()), a.get("note").map(|s| s.as_str()).unwrap_or(""))?;
        done(format!("decision #{id} recorded: {kind}{} on brief #{brief} by {operator}", a.get("entity").filter(|e| !e.trim().is_empty()).map(|e| format!(" {e}")).unwrap_or_default()))
    }
}

struct CortexHistory;
impl Tool for CortexHistory {
    fn name(&self) -> &'static str { "cortex_history" }
    fn usage(&self) -> &'static str { "cortex_history(limit)" }
    fn describe(&self) -> &'static str { "recent human decisions on triage briefs (what was chosen, what was turned down, by whom)" }
    fn cap(&self) -> Cap { Cap::Cortex }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let limit = opt_usize(a, "limit")?.unwrap_or(10).clamp(1, 100);
        let h = history(k, ctx.clearance, limit);
        if h.is_empty() {
            return done("no decisions recorded yet");
        }
        done(h.iter().map(|d| d.line()).collect::<Vec<_>>().join("\n"))
    }
}
