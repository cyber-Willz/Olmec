//! Knowledge graph on NexGraph.
//!
//! * `:Entity {name, norm, kind, <emb key>, classification, created}` nodes (unique by normalised name).
//! * `:REL` edges, tail = subject, head = object, `weight` = confidence, props
//!   `predicate, status, source, sources, support, ts, valid_from, valid_to, classification`.
//!   Status is `active`, `quarantined` (awaiting human review: low confidence or contradicting an
//!   active fact) or `rejected` (retracted).
//! * **Bitemporal** (v0.3): `valid_from`/`valid_to` say when the fact holds *in the world* (half-open,
//!   absent = unbounded); `ts` is when the system last learned something about it. A functional
//!   predicate (`located in`) may have one object *at a time*: facts with disjoint validity do not
//!   contradict each other, so "Acme moved from Paris to Berlin in 2021" is history, not a conflict.
//! * **Evidence** (v0.3): independent sources combine by noisy-OR, `c = 1 - (1-c_old)(1-c_new)`; the same
//!   source repeating itself does not inflate confidence (`max` instead). A source's stated confidence is
//!   discounted by its track record ([`crate::trust`]).
//! * **Classification** (v0.3): entities and facts carry a [`Level`]; readers filter by clearance.
//!
//! Extraction from free text is rule based (fixed predicate phrases) so the system works offline;
//! an LLM-backed extractor emits the same `subject | predicate | object | conf | validity` lines and
//! goes through [`parse_triple_lines`]. Time clauses ("since 2019", "from 2018 to 2021") are parsed.

use crate::classify::Level;
use crate::embed::tokenize;
use crate::env::{f, i, s, vecf, Env};
use crate::error::{invalid, Result};
use crate::temporal::{parse_interval, Freshness, Interval, Ts};
use crate::trust::{source_key, Kind, TrustStore};
use nexgraph::model::Body;
use nexgraph::{props, Direction, Id, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const ACTIVE: &str = "active";
pub const QUARANTINED: &str = "quarantined";
pub const REJECTED: &str = "rejected";

/// Facts below this confidence are quarantined for human review instead of becoming active.
pub const REVIEW_THRESHOLD: f64 = 0.5;

#[derive(Clone, Debug, PartialEq)]
pub struct Fact {
    pub edge: Id,
    pub subj: Id,
    pub subj_name: String,
    pub pred: String,
    pub obj: Id,
    pub obj_name: String,
    pub confidence: f64,
    pub status: String,
    /// The first source that asserted the fact.
    pub source: String,
    /// Every distinct source that has asserted it.
    pub sources: Vec<String>,
    pub support: i64,
    /// When the fact holds in the world (unbounded sides = open).
    pub valid: Interval,
    /// When the system last learned something about it.
    pub recorded: i64,
    /// `max(edge label, subject label, object label)`.
    pub level: Level,
}

impl Fact {
    /// Holds at `t` and has not been retracted or quarantined.
    pub fn holds_at(&self, t: Ts) -> bool {
        self.status == ACTIVE && self.valid.contains(t)
    }
}

impl std::fmt::Display for Fact {
    fn fmt(&self, fm: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(fm, "({}) -[{}]-> ({}) [conf {:.2}, {}, src {}", self.subj_name, self.pred, self.obj_name, self.confidence, self.status, self.source)?;
        if !self.valid.is_forever() {
            write!(fm, ", valid {}", self.valid)?;
        }
        write!(fm, "]")
    }
}

#[derive(Clone, Debug)]
pub struct AssertOutcome {
    pub edge: Id,
    pub status: String,
    pub confidence: f64,
    /// Active facts this assertion contradicts (functional predicate, different object, overlapping validity).
    pub conflicts: Vec<Id>,
    pub created: bool,
    pub valid: Interval,
}

#[derive(Clone, Debug)]
pub struct EntityHit {
    pub id: Id,
    pub name: String,
    pub kind: String,
    pub similarity: f32,
}

/// One boundary of a fact's validity on an entity's timeline.
#[derive(Clone, Debug)]
pub struct TimelineEntry {
    pub at: Ts,
    pub begins: bool,
    pub fact: Fact,
}

#[derive(Clone, Debug, Default)]
pub struct Timeline {
    /// Validity boundaries in chronological order.
    pub events: Vec<TimelineEntry>,
    /// Active facts with no known validity bounds.
    pub undated: Vec<Fact>,
}

/// Dense snapshot of the currently-valid active graph for the GNN.
#[derive(Clone, Debug, Default)]
pub struct KgSnapshot {
    pub ids: Vec<Id>,
    pub names: Vec<String>,
    pub kinds: Vec<String>,
    pub emb: Vec<Vec<f32>>,
    /// Undirected, `i < j`, merged by max confidence.
    pub edges: Vec<(usize, usize, f64)>,
    /// Predicates of active facts where the node is the subject / object (for role features).
    pub out_preds: Vec<Vec<String>>,
    pub in_preds: Vec<Vec<String>>,
}

impl KgSnapshot {
    pub fn index_of(&self) -> HashMap<Id, usize> {
        self.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect()
    }
}

#[derive(Clone)]
pub struct KnowledgeGraph {
    env: Env,
    functional: Vec<String>,
    trust: TrustStore,
    pub freshness: Freshness,
}

pub fn norm_name(name: &str) -> String {
    name.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

pub fn norm_pred(p: &str) -> String {
    p.replace('_', " ").split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn sources_of(b: &Body) -> Vec<String> {
    match b.props().get("sources") {
        Some(Value::List(l)) => l.iter().filter_map(|x| x.as_str()).map(String::from).collect(),
        _ => {
            let one = s(b, "source");
            if one.is_empty() { vec![] } else { vec![one] }
        }
    }
}

fn valid_of(b: &Body) -> Interval {
    let get = |k: &str| b.props().get(k).and_then(|v| v.as_i64());
    Interval { start: get("valid_from"), end: get("valid_to") }
}

/// Property updates that make an edge's stored validity equal `v` (absent props = unbounded).
fn valid_parts(v: &Interval) -> (Vec<(&'static str, Value)>, Vec<&'static str>) {
    let (mut set, mut rm) = (vec![], vec![]);
    match v.start {
        Some(x) => set.push(("valid_from", Value::Int(x))),
        None => rm.push("valid_from"),
    }
    match v.end {
        Some(x) => set.push(("valid_to", Value::Int(x))),
        None => rm.push("valid_to"),
    }
    (set, rm)
}

fn node_level(b: &Body) -> Level {
    Level::from_i(i(b, "classification"))
}

impl KnowledgeGraph {
    pub fn new(env: Env) -> Self {
        let trust = TrustStore::new(env.clone());
        KnowledgeGraph {
            env,
            functional: ["located in", "headquartered in", "reports to", "born in", "capital of", "married to"].iter().map(|x| x.to_string()).collect(),
            trust,
            freshness: Freshness::none(),
        }
    }

    /// Share one reputation store (and its configuration) with the rest of the system.
    pub fn with_trust(mut self, t: TrustStore) -> Self {
        self.trust = t;
        self
    }

    pub fn trust(&self) -> &TrustStore {
        &self.trust
    }

    pub fn set_functional(&mut self, preds: &[&str]) {
        self.functional = preds.iter().map(|p| norm_pred(p)).collect();
    }

    pub fn is_functional(&self, pred: &str) -> bool {
        self.functional.contains(&norm_pred(pred))
    }

    // ---- entities -------------------------------------------------------------------------

    pub fn find_entity(&self, name: &str) -> Option<Id> {
        let n = norm_name(name);
        self.env.db.read(|v| v.lookup("Entity", "norm", &Value::Str(n)).first().copied())
    }

    pub fn upsert_entity(&self, name: &str, kind: &str) -> Result<Id> {
        let name = name.trim();
        if name.is_empty() {
            return invalid("empty entity name");
        }
        let key = self.env.emb_key.clone();
        if let Some(id) = self.find_entity(name) {
            let (cur_kind, has_emb) = self.env.db.read(|v| v.node(id).map(|b| (s(b, "kind"), !vecf(b, &key).is_empty())).unwrap_or_default());
            let kind_update = !kind.is_empty() && cur_kind.is_empty();
            if kind_update || !has_emb {
                let k = if kind_update { kind } else { cur_kind.as_str() };
                // A missing embedding (embedding model switched, or an earlier API failure) is repaired on touch.
                let emb = self.entity_embedding(name, k);
                if kind_update || emb.is_ok() {
                    let mut t = self.env.db.begin();
                    if kind_update {
                        t.set_prop(id, "kind", kind)?;
                    }
                    match emb {
                        Ok(e) => t.set_prop(id, &key, e)?,
                        Err(e) if kind_update => {
                            t.rollback();
                            return Err(e);
                        }
                        Err(_) => {}
                    }
                    t.commit()?;
                }
            }
            return Ok(id);
        }
        let emb = self.entity_embedding(name, kind)?;
        let mut t = self.env.db.begin();
        let id = t.create_node(
            &["Entity"],
            props([
                ("name", Value::from(name)),
                ("norm", Value::from(norm_name(name))),
                ("kind", Value::from(kind)),
                (key.as_str(), Value::from(emb)),
                ("created", Value::Int(self.env.clock.now() as i64)),
            ]),
        )?;
        t.commit()?;
        Ok(id)
    }

    fn entity_embedding(&self, name: &str, kind: &str) -> Result<Vec<f32>> {
        self.env.embed_doc(&format!("{name} {kind}"))
    }

    pub fn entity_name(&self, id: Id) -> String {
        self.env.db.read(|v| v.node(id).map(|b| s(b, "name")).unwrap_or_default())
    }

    pub fn entity_kind(&self, id: Id) -> String {
        self.env.db.read(|v| v.node(id).map(|b| s(b, "kind")).unwrap_or_default())
    }

    pub fn entity_count(&self) -> usize {
        self.env.db.read(|v| v.nodes_with_label("Entity").len())
    }

    pub fn entity_level(&self, id: Id) -> Level {
        self.env.db.read(|v| v.node(id).map(node_level).unwrap_or(Level::Public))
    }

    /// Label an entity. Facts touching it inherit at least this level.
    pub fn set_classification(&self, id: Id, level: Level) -> Result<()> {
        let mut t = self.env.db.begin();
        t.set_prop(id, "classification", Value::Int(level.as_i()))?;
        t.commit()?;
        Ok(())
    }

    /// Label one fact (stricter than its entities, e.g. a sensitive relationship between public parties).
    pub fn set_fact_classification(&self, edge: Id, level: Level) -> Result<()> {
        let mut t = self.env.db.begin();
        t.set_prop(edge, "classification", Value::Int(level.as_i()))?;
        t.commit()?;
        Ok(())
    }

    /// Entities whose name appears in `text` (n-grams up to 4 words, exact normalised match).
    pub fn find_mentions(&self, text: &str) -> Vec<Id> {
        let toks = tokenize(text);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        self.env.db.read(|v| {
            for n in 1..=4usize {
                for w in toks.windows(n) {
                    let key = w.join(" ");
                    for id in v.lookup("Entity", "norm", &Value::Str(key)) {
                        if seen.insert(id) {
                            out.push(id);
                        }
                    }
                }
            }
        });
        out
    }

    /// Nearest entities to a free-text query (HNSW on entity embeddings). Empty if the embedder is down.
    pub fn search(&self, query: &str, k: usize) -> Vec<EntityHit> {
        let Some(q) = self.env.embed_query(query) else { return vec![] };
        let key = self.env.emb_key.clone();
        self.env.db.read(|v| {
            v.vector_search("Entity", &key, &q, k, 64, false)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(id, d)| v.node(id).map(|b| EntityHit { id, name: s(b, "name"), kind: s(b, "kind"), similarity: 1.0 - d }))
                .collect()
        })
    }

    // ---- facts ----------------------------------------------------------------------------

    fn fact_from(&self, v: &nexgraph::View, id: Id) -> Option<Fact> {
        let b = v.edge(id)?;
        if !b.has_label("REL") {
            return None;
        }
        let Body::Edge { tail, head, weight, .. } = b else { return None };
        let (subj, obj) = (*tail.first()?, *head.first()?);
        let nm = |x: Id| v.node(x).map(|n| s(n, "name")).unwrap_or_default();
        let lv = |x: Id| v.node(x).map(node_level).unwrap_or(Level::Public);
        let sources = sources_of(b);
        Some(Fact {
            edge: id,
            subj,
            subj_name: nm(subj),
            pred: s(b, "predicate"),
            obj,
            obj_name: nm(obj),
            confidence: *weight,
            status: s(b, "status"),
            source: sources.first().cloned().unwrap_or_default(),
            sources,
            support: i(b, "support"),
            valid: valid_of(b),
            recorded: i(b, "ts"),
            level: Level::from_i(i(b, "classification")).max(lv(subj)).max(lv(obj)),
        })
    }

    pub fn fact(&self, edge: Id) -> Option<Fact> {
        self.env.db.read(|v| self.fact_from(v, edge))
    }

    /// Every fact touching `entity` (as subject or object), optionally including non-active ones.
    /// Includes facts whose validity has ended; use [`facts_current`](Self::facts_current) for "now".
    pub fn facts_about(&self, entity: Id, include_inactive: bool) -> Vec<Fact> {
        self.env.db.read(|v| {
            let mut out: Vec<Fact> = v
                .adj_ids(entity, Direction::Any)
                .iter()
                .filter_map(|&e| self.fact_from(v, e))
                .filter(|fa| include_inactive || fa.status == ACTIVE)
                .collect();
            out.sort_by(|a, b| b.confidence.total_cmp(&a.confidence).then(a.edge.cmp(&b.edge)));
            out
        })
    }

    /// Active facts about `entity` that hold at `t` (the world as it was / is at that instant).
    pub fn facts_as_of(&self, entity: Id, t: Ts) -> Vec<Fact> {
        self.facts_about(entity, false).into_iter().filter(|f| f.valid.contains(t)).collect()
    }

    /// Active facts about `entity` that hold now.
    pub fn facts_current(&self, entity: Id) -> Vec<Fact> {
        self.facts_as_of(entity, self.env.clock.now() as i64)
    }

    /// Active facts about `entity` whose validity overlaps `iv`.
    pub fn facts_during(&self, entity: Id, iv: &Interval) -> Vec<Fact> {
        self.facts_about(entity, false).into_iter().filter(|f| f.valid.overlaps(iv)).collect()
    }

    /// All facts `(subject, pred, *)` (any status), oldest validity first: how a value changed over time.
    pub fn history(&self, subj: Id, pred: &str) -> Vec<Fact> {
        let pred = norm_pred(pred);
        let mut out: Vec<Fact> = self
            .facts_about(subj, true)
            .into_iter()
            .filter(|f| f.subj == subj && f.pred == pred)
            .collect();
        out.sort_by_key(|f| (f.valid.start.unwrap_or(i64::MIN), f.edge));
        out
    }

    /// Chronological validity boundaries of the active facts about `entity`.
    pub fn timeline(&self, entity: Id) -> Timeline {
        let mut tl = Timeline::default();
        for fa in self.facts_about(entity, false) {
            if fa.valid.is_forever() {
                tl.undated.push(fa);
                continue;
            }
            if let Some(s0) = fa.valid.start {
                tl.events.push(TimelineEntry { at: s0, begins: true, fact: fa.clone() });
            }
            if let Some(e0) = fa.valid.end {
                tl.events.push(TimelineEntry { at: e0, begins: false, fact: fa });
            }
        }
        tl.events.sort_by_key(|e| (e.at, !e.begins, e.fact.edge));
        tl
    }

    /// Confidence discounted for staleness: an open-ended fact nobody has re-confirmed for a long time
    /// is less credible (see [`Freshness`]). Closed and retracted facts are unaffected here.
    pub fn effective_confidence(&self, fa: &Fact, now: Ts) -> f64 {
        if fa.valid.end.is_some() {
            return fa.confidence;
        }
        fa.confidence * self.freshness.weight(&fa.pred, now - fa.recorded)
    }

    pub fn facts_by_status(&self, status: &str) -> Vec<Fact> {
        self.env.db.read(|v| v.edges_with_label("REL").into_iter().filter_map(|e| self.fact_from(v, e)).filter(|fa| fa.status == status).collect())
    }

    pub fn fact_count(&self, status: &str) -> usize {
        self.facts_by_status(status).len()
    }

    /// The edge for this triple whose validity overlaps or touches `valid` (live edges preferred).
    fn find_edge_valid(&self, subj: Id, pred: &str, obj: Id, valid: &Interval) -> Option<Id> {
        self.env.db.read(|v| {
            let mut best: Option<(Id, bool)> = None;
            for &e in v.adj_ids(subj, Direction::Out) {
                let Some(b) = v.edge(e) else { continue };
                if !(b.has_label("REL") && s(b, "predicate") == pred && matches!(b, Body::Edge { head, .. } if head.first() == Some(&obj))) {
                    continue;
                }
                if !valid_of(b).overlaps_or_touches(valid) {
                    continue;
                }
                let live = s(b, "status") != REJECTED;
                if best.map(|(_, l)| !l && live).unwrap_or(true) {
                    best = Some((e, live));
                }
            }
            best.map(|(e, _)| e)
        })
    }

    /// Any edge for this triple, live ones first (used for retraction).
    fn find_edge(&self, subj: Id, pred: &str, obj: Id) -> Option<Id> {
        self.find_edge_valid(subj, pred, obj, &Interval::forever())
    }

    /// Assert `(subject, predicate, object)` with a confidence and a source tag, valid for all time.
    pub fn assert_fact(&self, subj: &str, pred: &str, obj: &str, confidence: f64, source: &str) -> Result<AssertOutcome> {
        self.assert_fact_valid(subj, pred, obj, confidence, source, Interval::forever())
    }

    /// Like [`assert_fact`](Self::assert_fact) but the fact holds only during `valid`.
    pub fn assert_fact_valid(&self, subj: &str, pred: &str, obj: &str, confidence: f64, source: &str, valid: Interval) -> Result<AssertOutcome> {
        if let (Some(s0), Some(e0)) = (valid.start, valid.end) {
            if e0 <= s0 {
                return invalid(format!("validity interval ends ({e0}) before it starts ({s0})"));
            }
        }
        let pred = norm_pred(pred);
        if pred.is_empty() {
            return invalid("empty predicate");
        }
        // reputation only discounts: a source with a poor track record cannot assert at full confidence
        let conf = (confidence.clamp(0.0, 1.0) * self.trust.source_weight(source)).clamp(0.0, 1.0);
        let sid = self.upsert_entity(subj, "")?;
        let oid = self.upsert_entity(obj, "")?;
        if pred == "is a" || pred == "is an" {
            // Type assertions give the GNN its class labels.
            if let Some(k) = obj.split_whitespace().last() {
                self.upsert_entity(subj, &k.to_lowercase())?;
            }
        }
        let now = self.env.clock.now() as i64;
        let src_key = source_key(source);
        if let Some(e) = self.find_edge_valid(sid, &pred, oid, &valid) {
            let (old, support, status, sources, old_valid) = self.env.db.read(|v| {
                let b = v.edge(e).unwrap();
                (match b { Body::Edge { weight, .. } => *weight, _ => 0.0 }, i(b, "support"), s(b, "status"), sources_of(b), valid_of(b))
            });
            if status == REJECTED {
                // A human retracted this; new automated evidence does not silently resurrect it.
                return Ok(AssertOutcome { edge: e, status, confidence: old, conflicts: vec![], created: false, valid: old_valid });
            }
            // Independent sources corroborate; the same source repeating itself does not.
            let known = sources.iter().any(|x| source_key(x) == src_key && x == source) || sources.iter().any(|x| x == source);
            let merged = if known { old.max(conf) } else { 1.0 - (1.0 - old) * (1.0 - conf) };
            let new_valid = if valid.is_forever() || old_valid.is_forever() { old_valid } else { old_valid.hull(&valid) };
            let mut new_status = status.clone();
            if status == QUARANTINED && merged >= REVIEW_THRESHOLD && self.conflicts_for(sid, &pred, oid, &new_valid).is_empty() {
                new_status = ACTIVE.into();
            }
            let mut srcs = sources;
            if !known {
                srcs.push(source.to_string());
            }
            let (vset, vrm) = valid_parts(&new_valid);
            let mut p = props([
                ("support", Value::Int(support + 1)),
                ("status", Value::from(new_status.as_str())),
                ("ts", Value::Int(now)),
                ("sources", Value::List(srcs.into_iter().map(Value::from).collect())),
            ]);
            p.extend(vset.into_iter().map(|(k, v)| (k.to_string(), v)));
            let mut t = self.env.db.begin();
            t.set_weight(e, merged);
            t.set_props(e, p, &vrm)?;
            t.commit()?;
            return Ok(AssertOutcome { edge: e, status: new_status, confidence: merged, conflicts: vec![], created: false, valid: new_valid });
        }
        let conflicts = if self.is_functional(&pred) { self.conflicts_for(sid, &pred, oid, &valid) } else { vec![] };
        let status = if !conflicts.is_empty() || conf < REVIEW_THRESHOLD { QUARANTINED } else { ACTIVE };
        let (vset, _) = valid_parts(&valid);
        let mut p = props([
            ("predicate", Value::from(pred.as_str())),
            ("status", Value::from(status)),
            ("source", Value::from(source)),
            ("sources", Value::List(vec![Value::from(source)])),
            ("support", Value::Int(1)),
            ("ts", Value::Int(now)),
        ]);
        p.extend(vset.into_iter().map(|(k, v)| (k.to_string(), v)));
        if let Some(c) = conflicts.first() {
            p.insert("conflicts_with".into(), Value::Int(*c as i64));
        }
        let mut t = self.env.db.begin();
        let e = t.create_hyperedge("REL", &[sid], &[oid], conf, p)?;
        t.commit()?;
        Ok(AssertOutcome { edge: e, status: status.into(), confidence: conf, conflicts, created: true, valid })
    }

    /// Active facts with the same subject and functional predicate, a different object and overlapping validity.
    fn conflicts_for(&self, subj: Id, pred: &str, obj: Id, valid: &Interval) -> Vec<Id> {
        if !self.is_functional(pred) {
            return vec![];
        }
        self.env.db.read(|v| {
            v.adj_ids(subj, Direction::Out)
                .iter()
                .copied()
                .filter(|&e| {
                    v.edge(e)
                        .map(|b| {
                            b.has_label("REL")
                                && s(b, "predicate") == pred
                                && s(b, "status") == ACTIVE
                                && !matches!(b, Body::Edge { head, .. } if head.first() == Some(&obj))
                                && valid_of(b).overlaps(valid)
                        })
                        .unwrap_or(false)
                })
                .collect()
        })
    }

    /// Re-scan the whole graph for active functional-predicate violations (e.g. after imports): pairs of
    /// facts with the same subject and predicate, different objects and **overlapping validity**.
    pub fn find_contradictions(&self) -> Vec<(Id, Id)> {
        let mut by_key: BTreeMap<(Id, String), Vec<Fact>> = BTreeMap::new();
        for fa in self.facts_by_status(ACTIVE) {
            if self.is_functional(&fa.pred) {
                by_key.entry((fa.subj, fa.pred.clone())).or_default().push(fa);
            }
        }
        let mut out = Vec::new();
        for (_, mut fs) in by_key {
            fs.sort_by_key(|f| f.edge);
            for a in 0..fs.len() {
                for b in a + 1..fs.len() {
                    if fs[a].obj != fs[b].obj && fs[a].valid.overlaps(&fs[b].valid) {
                        out.push((fs[a].edge, fs[b].edge));
                    }
                }
            }
        }
        out
    }

    /// Active facts whose validity is inverted or empty (corrupt imports): returns their edges.
    pub fn invalid_intervals(&self) -> Vec<Id> {
        self.facts_by_status(ACTIVE).into_iter().filter(|f| matches!((f.valid.start, f.valid.end), (Some(s0), Some(e0)) if e0 <= s0)).map(|f| f.edge).collect()
    }

    /// Set the validity of an existing fact.
    pub fn set_valid(&self, edge: Id, valid: Interval) -> Result<()> {
        if let (Some(s0), Some(e0)) = (valid.start, valid.end) {
            if e0 <= s0 {
                return invalid("validity interval ends before it starts");
            }
        }
        let (set, rm) = valid_parts(&valid);
        let mut t = self.env.db.begin();
        t.set_props(edge, props(set), &rm)?;
        t.commit()?;
        Ok(())
    }

    /// End a fact's validity at `end` ("Alice stopped working for Acme as of 2021-06").
    pub fn close_fact(&self, edge: Id, end: Ts) -> Result<()> {
        let Some(fa) = self.fact(edge) else { return invalid(format!("no fact #{edge}")) };
        if let Some(s0) = fa.valid.start {
            if end <= s0 {
                return invalid(format!("cannot end a fact at {} - it only starts at {}", crate::temporal::ts_to_iso(end), crate::temporal::ts_to_iso(s0)));
            }
        }
        if fa.valid.end.map(|e| e <= end).unwrap_or(false) {
            return Ok(()); // already ended earlier
        }
        self.set_valid(edge, Interval { start: fa.valid.start, end: Some(end) })
    }

    /// Record a change of a functional value at `at`: active `(subj, pred, other)` facts still valid at
    /// `at` are closed there and `(subj, pred, new_obj)` becomes valid from `at`. Returns the new
    /// assertion and the edges that were closed. This is history, so nothing is quarantined.
    pub fn supersede(&self, subj: &str, pred: &str, new_obj: &str, at: Ts, confidence: f64, source: &str) -> Result<(AssertOutcome, Vec<Id>)> {
        let pred_n = norm_pred(pred);
        let mut closed = Vec::new();
        if let (Some(sid), Some(oid)) = (self.find_entity(subj), self.find_entity(new_obj)) {
            for fa in self.history(sid, &pred_n) {
                if fa.status == ACTIVE && fa.obj != oid && fa.valid.end.map(|e| e > at).unwrap_or(true) && fa.valid.start.map(|s0| s0 < at).unwrap_or(true) {
                    self.close_fact(fa.edge, at)?;
                    closed.push(fa.edge);
                }
            }
        } else if let Some(sid) = self.find_entity(subj) {
            for fa in self.history(sid, &pred_n) {
                if fa.status == ACTIVE && fa.valid.end.map(|e| e > at).unwrap_or(true) && fa.valid.start.map(|s0| s0 < at).unwrap_or(true) {
                    self.close_fact(fa.edge, at)?;
                    closed.push(fa.edge);
                }
            }
        }
        let out = self.assert_fact_valid(subj, &pred_n, new_obj, confidence, source, Interval::from(at))?;
        Ok((out, closed))
    }

    pub fn set_status(&self, edge: Id, status: &str, confidence: Option<f64>) -> Result<()> {
        let mut t = self.env.db.begin();
        t.set_prop(edge, "status", status)?;
        if let Some(c) = confidence {
            t.set_weight(edge, c.clamp(0.0, 1.0));
        }
        t.commit()?;
        Ok(())
    }

    /// Mark a fact as retracted. History stays in the store; the fact stops being used.
    pub fn retract(&self, edge: Id) -> Result<()> {
        self.set_status(edge, REJECTED, Some(0.0))
    }

    pub fn retract_triple(&self, subj: &str, pred: &str, obj: &str) -> Result<Option<Id>> {
        let (Some(a), Some(b)) = (self.find_entity(subj), self.find_entity(obj)) else { return Ok(None) };
        match self.find_edge(a, &norm_pred(pred), b) {
            Some(e) => {
                self.retract(e)?;
                Ok(Some(e))
            }
            None => Ok(None),
        }
    }

    /// A human judged a fact: credit or debit every source that asserted it.
    pub fn record_source_outcome(&self, edge: Id, correct: bool) -> Result<()> {
        let Some(fa) = self.fact(edge) else { return Ok(()) };
        let cfg = self.trust.config();
        let mut seen = HashSet::new();
        for src in &fa.sources {
            let k = source_key(src);
            if k.is_empty() || !seen.insert(k.clone()) {
                continue;
            }
            self.trust.observe(Kind::Source, &k, correct, if correct { 1.0 } else { cfg.source_fail_weight })?;
        }
        Ok(())
    }

    /// Replace an entity's embedding (used to write GNN-refined vectors back for retrieval).
    pub fn set_embedding(&self, id: Id, emb: Vec<f32>) -> Result<()> {
        let emb = self.env.check_vec(emb)?;
        let mut t = self.env.db.begin();
        t.set_prop(id, &self.env.emb_key, emb)?;
        t.commit()?;
        Ok(())
    }

    pub fn set_prediction(&self, id: Id, kind: &str, conf: f64) -> Result<()> {
        let mut t = self.env.db.begin();
        t.set_props(id, props([("predicted_kind", Value::from(kind)), ("predicted_conf", Value::Float(conf))]), &[])?;
        t.commit()?;
        Ok(())
    }

    pub fn prediction(&self, id: Id) -> Option<(String, f64)> {
        self.env.db.read(|v| {
            let b = v.node(id)?;
            let k = s(b, "predicted_kind");
            if k.is_empty() { None } else { Some((k, f(b, "predicted_conf"))) }
        })
    }

    /// Snapshot of active entities and facts that are valid now, for graph learning.
    pub fn snapshot(&self) -> KgSnapshot {
        let now = self.env.clock.now() as i64;
        let key = self.env.emb_key.clone();
        self.env.db.read(|v| {
            let mut ids = v.nodes_with_label("Entity");
            ids.sort_unstable();
            let idx: HashMap<Id, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
            let mut names = Vec::new();
            let mut kinds = Vec::new();
            let mut emb = Vec::new();
            for &id in &ids {
                let b = v.node(id).unwrap();
                names.push(s(b, "name"));
                kinds.push(s(b, "kind"));
                emb.push(vecf(b, &key));
            }
            let mut merged: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            let mut out_preds = vec![Vec::new(); ids.len()];
            let mut in_preds = vec![Vec::new(); ids.len()];
            for e in v.edges_with_label("REL") {
                let Some(b) = v.edge(e) else { continue };
                if s(b, "status") != ACTIVE || !valid_of(b).contains(now) {
                    continue;
                }
                let Body::Edge { tail, head, weight, .. } = b else { continue };
                let (Some(a), Some(o)) = (tail.first().and_then(|x| idx.get(x)), head.first().and_then(|x| idx.get(x))) else { continue };
                if a == o {
                    continue;
                }
                out_preds[*a].push(s(b, "predicate"));
                in_preds[*o].push(s(b, "predicate"));
                let key = (*a.min(o), *a.max(o));
                let w = merged.entry(key).or_insert(0.0);
                *w = w.max(*weight);
            }
            KgSnapshot { ids, names, kinds, emb, edges: merged.into_iter().map(|((a, b), w)| (a, b, w)).collect(), out_preds, in_preds }
        })
    }

    // ---- extraction -----------------------------------------------------------------------

    /// Rule-based triple extraction from prose and explicit `s | p | o` lines (validity dropped).
    pub fn extract(&self, text: &str) -> Vec<(String, String, String, f64)> {
        extract_triples(text)
    }

    /// Extract and assert everything in `text`, honouring time clauses. Returns one outcome per triple found.
    pub fn ingest(&self, text: &str, source: &str) -> Result<Vec<(String, String, String, AssertOutcome)>> {
        let now = self.env.clock.now() as i64;
        let mut out = Vec::new();
        for t in extract_triples_valid(text, now) {
            let o = self.assert_fact_valid(&t.subj, &t.pred, &t.obj, t.conf, source, t.valid)?;
            out.push((t.subj, t.pred, t.obj, o));
        }
        Ok(out)
    }

    /// Possible duplicate entities by embedding similarity (for human-approved merging).
    pub fn duplicate_candidates(&self, threshold: f32) -> Vec<(Id, Id, f32)> {
        let snap = self.snapshot();
        let key = self.env.emb_key.clone();
        let mut out = Vec::new();
        for (a, ea) in snap.emb.iter().enumerate() {
            if ea.is_empty() {
                continue;
            }
            let hits = self.env.db.read(|v| v.vector_search("Entity", &key, ea, 4, 32, false).unwrap_or_default());
            for (id, d) in hits {
                if id > snap.ids[a] && 1.0 - d >= threshold {
                    out.push((snap.ids[a], id, 1.0 - d));
                }
            }
        }
        out
    }
}

/// (surface phrase, canonical predicate)
const PREDICATES: &[(&str, &str)] = &[
    ("is the capital of", "capital of"),
    ("is headquartered in", "headquartered in"),
    ("is located in", "located in"),
    ("is a part of", "part of"),
    ("is part of", "part of"),
    ("is married to", "married to"),
    ("is related to", "related to"),
    ("was founded by", "founded by"),
    ("was born in", "born in"),
    ("is an", "is a"),
    ("is a", "is a"),
    ("works for", "works for"),
    ("works at", "works for"),
    ("reports to", "reports to"),
    ("depends on", "depends on"),
    ("connects to", "connects to"),
    ("located in", "located in"),
    ("part of", "part of"),
    ("lives in", "lives in"),
    ("founded", "founded"),
    ("acquired", "acquired"),
    ("owns", "owns"),
    ("uses", "uses"),
    ("causes", "causes"),
    ("manages", "manages"),
    ("leads", "leads"),
    ("supplies", "supplies"),
    ("funds", "funds"),
    ("regulates", "regulates"),
    ("monitors", "monitors"),
    ("contains", "contains"),
];

const STOP_EDGE: &[&str] = &["the", "a", "an", "this", "that", "our", "their", "his", "her", "its"];
const CLAUSE_END: &[&str] = &["and", "but", "which", "that", "because", "while", "when", "where", "who", "although"];
const TIME_LEAD: &[&str] = &["since", "from", "until", "till", "between", "during", "in", "on", "after", "before", "through"];

fn clean_np(words: &[&str], from_right: bool) -> String {
    let mut w: Vec<&str> = words.to_vec();
    if from_right {
        // subject: keep the trailing noun phrase after the last clause word
        if let Some(p) = w.iter().rposition(|x| CLAUSE_END.contains(&x.to_lowercase().as_str())) {
            w = w[p + 1..].to_vec();
        }
        if w.len() > 5 {
            w = w[w.len() - 5..].to_vec();
        }
    } else {
        if let Some(p) = w.iter().position(|x| CLAUSE_END.contains(&x.to_lowercase().as_str())) {
            w.truncate(p);
        }
        w.truncate(5);
    }
    while w.first().map(|x| STOP_EDGE.contains(&x.to_lowercase().as_str())).unwrap_or(false) {
        w.remove(0);
    }
    w.join(" ").trim_matches(|c: char| !c.is_alphanumeric()).to_string()
}

/// A triple with the interval during which it holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Triple {
    pub subj: String,
    pub pred: String,
    pub obj: String,
    pub conf: f64,
    pub valid: Interval,
}

/// Parse `subject | predicate | object [| confidence [| validity]]` lines. Validity is a time
/// expression (`2018..2021`, `since 2019`, `march 2020`).
pub fn parse_triple_lines_valid(text: &str, now: Ts) -> Vec<Triple> {
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('|').map(|p| p.trim()).collect();
        if parts.len() >= 3 && !parts[0].is_empty() && !parts[1].is_empty() && !parts[2].is_empty() {
            let c = parts.get(3).and_then(|c| c.parse::<f64>().ok()).unwrap_or(0.9);
            let valid = parts.get(4).filter(|v| !v.is_empty()).and_then(|v| parse_interval(v, now).ok()).unwrap_or_else(Interval::forever);
            out.push(Triple { subj: parts[0].to_string(), pred: parts[1].to_string(), obj: parts[2].to_string(), conf: c.clamp(0.0, 1.0), valid });
        }
    }
    out
}

/// Parse `subject | predicate | object [| confidence]` lines (validity, if present, is ignored).
pub fn parse_triple_lines(text: &str) -> Vec<(String, String, String, f64)> {
    parse_triple_lines_valid(text, 0).into_iter().map(|t| (t.subj, t.pred, t.obj, t.conf)).collect()
}

/// Cut a trailing/embedded time clause (`since 2019`, `from 2018 to 2021`, `in march 2020`) out of a
/// sentence; returns the remaining words and the interval.
fn split_time_clause<'a>(words: &[&'a str], now: Ts) -> (Vec<&'a str>, Option<Interval>) {
    let lower: Vec<String> = words.iter().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-').to_lowercase()).collect();
    for i in 1..words.len() {
        if !TIME_LEAD.contains(&lower[i].as_str()) {
            continue;
        }
        for len in (2..=(words.len() - i).min(8)).rev() {
            let expr = lower[i..i + len].join(" ");
            if let Ok(iv) = parse_interval(&expr, now) {
                let mut rest: Vec<&str> = words[..i].to_vec();
                rest.extend_from_slice(&words[i + len..]);
                return (rest, Some(iv));
            }
        }
    }
    (words.to_vec(), None)
}

/// Rule-based extraction with validity intervals from time clauses.
pub fn extract_triples_valid(text: &str, now: Ts) -> Vec<Triple> {
    let mut out = parse_triple_lines_valid(text, now);
    let mut phrases: Vec<(Vec<&str>, &str)> = PREDICATES.iter().map(|(p, c)| (p.split(' ').collect(), *c)).collect();
    phrases.sort_by_key(|(p, _)| std::cmp::Reverse(p.len()));
    for sent in text.split(|c| matches!(c, '.' | '?' | '!' | '\n' | ';')) {
        if sent.contains('|') {
            continue;
        }
        let all: Vec<&str> = sent.split_whitespace().collect();
        let (words, valid) = split_time_clause(&all, now);
        let valid = valid.unwrap_or_else(Interval::forever);
        let lower: Vec<String> = words.iter().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).collect();
        'phr: for (ph, canon) in &phrases {
            if lower.len() < ph.len() + 2 {
                continue;
            }
            for i in 1..=lower.len() - ph.len() - 1 {
                if lower[i..i + ph.len()].iter().map(|x| x.as_str()).eq(ph.iter().copied()) {
                    let subj = clean_np(&words[..i], true);
                    let obj = clean_np(&words[i + ph.len()..], false);
                    if !subj.is_empty() && !obj.is_empty() {
                        out.push(Triple { subj, pred: canon.to_string(), obj, conf: 0.6, valid });
                        break 'phr;
                    }
                }
            }
        }
    }
    out
}

pub fn extract_triples(text: &str) -> Vec<(String, String, String, f64)> {
    extract_triples_valid(text, 0).into_iter().map(|t| (t.subj, t.pred, t.obj, t.conf)).collect()
}
