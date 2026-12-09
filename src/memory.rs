//! Long-term memory.
//!
//! Three kinds, all stored as `:Memory` nodes in NexGraph with an HNSW-indexed embedding:
//!
//! * **episodic**   what happened (task outcomes, observations, conversations);
//! * **semantic**   consolidated knowledge distilled from clusters of related episodes;
//! * **procedural** lessons about how to act, including human feedback on agent actions.
//!
//! Retrieval blends vector similarity, recency, importance and use-count, and also pulls in memories
//! linked (`:MENTIONS`) to entities named in the query, so recall follows the knowledge graph as
//! well as embedding distance. Recalled memories are reinforced. `consolidate` clusters unconsolidated
//! episodes into semantic memories; `decay_and_forget` removes consolidated episodes whose strength has
//! decayed away. Everything survives restarts because it lives in the database.

use crate::classify::Level;
use crate::embed::cosine;
use crate::env::{f, i, s, vecf, Env};
use crate::error::Result;
use crate::kg::KnowledgeGraph;
use nexgraph::{props, Direction, Id, Value};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemKind {
    Episodic,
    Semantic,
    Procedural,
}

impl MemKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemKind::Episodic => "episodic",
            MemKind::Semantic => "semantic",
            MemKind::Procedural => "procedural",
        }
    }
    pub fn parse(x: &str) -> Option<MemKind> {
        match x {
            "episodic" => Some(MemKind::Episodic),
            "semantic" => Some(MemKind::Semantic),
            "procedural" => Some(MemKind::Procedural),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Recalled {
    pub id: Id,
    pub kind: String,
    pub text: String,
    pub score: f64,
    pub similarity: f64,
    pub importance: f64,
    pub age_secs: u64,
    /// Highest classification among the entities this memory mentions.
    pub level: Level,
}

#[derive(Clone, Debug, Default)]
pub struct MemoryStats {
    pub episodic: usize,
    pub semantic: usize,
    pub procedural: usize,
}

#[derive(Clone, Debug)]
pub struct MemoryConfig {
    /// Recency half-life for episodic memories (seconds).
    pub half_life: f64,
    /// Cosine threshold for joining an episode cluster during consolidation.
    pub cluster_threshold: f32,
    pub min_cluster: usize,
    /// Consolidated episodes whose strength falls below this are forgotten.
    pub forget_below: f64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        MemoryConfig { half_life: 7.0 * 86400.0, cluster_threshold: 0.5, min_cluster: 3, forget_below: 0.05 }
    }
}

#[derive(Clone)]
pub struct LongTermMemory {
    env: Env,
    kg: KnowledgeGraph,
    pub cfg: MemoryConfig,
}

impl LongTermMemory {
    pub fn new(env: Env, kg: KnowledgeGraph) -> Self {
        LongTermMemory { env, kg, cfg: MemoryConfig::default() }
    }

    pub fn remember(&self, kind: MemKind, text: &str, importance: f64, agent: &str) -> Result<Id> {
        let now = self.env.clock.now() as i64;
        let mentions = self.kg.find_mentions(text);
        let emb = self.env.embed_doc(text)?; // before the transaction: a failed embedding stores nothing
        let key = self.env.emb_key.clone();
        let mut t = self.env.db.begin();
        let id = t.create_node(
            &["Memory"],
            props([
                ("kind", Value::from(kind.as_str())),
                ("text", Value::from(text)),
                (key.as_str(), Value::from(emb)),
                ("importance", Value::Float(importance.clamp(0.0, 1.0))),
                ("created", Value::Int(now)),
                ("last_access", Value::Int(now)),
                ("access_count", Value::Int(0)),
                ("consolidated", Value::Bool(false)),
                ("agent", Value::from(agent)),
            ]),
        )?;
        for m in mentions {
            t.create_edge("MENTIONS", id, m, 1.0, Default::default())?;
        }
        t.commit()?;
        Ok(id)
    }

    fn strength_of(&self, importance: f64, access: i64, last_access: i64, now: i64, kind: &str) -> f64 {
        let hl = if kind == "episodic" { self.cfg.half_life } else { self.cfg.half_life * 10.0 };
        let age = (now - last_access).max(0) as f64;
        importance * 0.5f64.powf(age / hl) * (1.0 + (1.0 + access as f64).ln())
    }

    /// Retrieve the `k` most relevant memories; returned memories are reinforced.
    pub fn recall(&self, query: &str, k: usize) -> Result<Vec<Recalled>> {
        self.recall_for(query, k, Level::Restricted)
    }

    /// Recall limited to memories whose mentioned entities the caller is cleared to read.
    pub fn recall_for(&self, query: &str, k: usize, clearance: Level) -> Result<Vec<Recalled>> {
        let hits = self.recall_inner(query, k, clearance);
        if !hits.is_empty() {
            let now = self.env.clock.now() as i64;
            let counts: Vec<(Id, i64)> = self.env.db.read(|v| hits.iter().map(|h| (h.id, v.node(h.id).map(|b| i(b, "access_count")).unwrap_or(0))).collect());
            let mut t = self.env.db.begin();
            for (id, c) in counts {
                t.set_props(id, props([("last_access", Value::Int(now)), ("access_count", Value::Int(c + 1))]), &[])?;
            }
            t.commit()?;
        }
        Ok(hits)
    }

    /// Like [`recall`](Self::recall) but without reinforcement.
    pub fn peek(&self, query: &str, k: usize) -> Vec<Recalled> {
        self.recall_inner(query, k, Level::Restricted)
    }

    pub fn peek_for(&self, query: &str, k: usize, clearance: Level) -> Vec<Recalled> {
        self.recall_inner(query, k, clearance)
    }

    fn recall_inner(&self, query: &str, k: usize, clearance: Level) -> Vec<Recalled> {
        let q = self.env.embed_query(query);
        let key = self.env.emb_key.clone();
        let now = self.env.clock.now() as i64;
        let mentioned = self.kg.find_mentions(query);
        self.env.db.read(|v| {
            let mut cand: HashMap<Id, ()> = HashMap::new();
            if let Some(q) = &q {
                for (id, _) in v.vector_search("Memory", &key, q, (k * 4).max(16), 128, false).unwrap_or_default() {
                    cand.insert(id, ());
                }
            }
            for e in mentioned {
                for &edge in v.adj_ids(e, Direction::In) {
                    if let Some(nexgraph::model::Body::Edge { tail, label, .. }) = v.edge(edge) {
                        if label == "MENTIONS" {
                            if let Some(&m) = tail.first() {
                                cand.insert(m, ());
                            }
                        }
                    }
                }
            }
            let mut out: Vec<Recalled> = cand
                .keys()
                .filter_map(|&id| {
                    let b = v.node(id)?;
                    let kind = s(b, "kind");
                    let level = v
                        .adj_ids(id, Direction::Out)
                        .iter()
                        .filter_map(|&e| match v.edge(e) {
                            Some(nexgraph::model::Body::Edge { label, head, .. }) if label == "MENTIONS" => head.first().and_then(|h| v.node(*h)).map(|n| Level::from_i(i(n, "classification"))),
                            _ => None,
                        })
                        .max()
                        .unwrap_or(Level::Public);
                    if level > clearance {
                        return None;
                    }
                    let sim = q.as_ref().map(|q| cosine(q, &vecf(b, &key)) as f64).unwrap_or(0.0);
                    let imp = f(b, "importance");
                    let acc = i(b, "access_count");
                    let last = i(b, "last_access");
                    let hl = if kind == "episodic" { self.cfg.half_life } else { self.cfg.half_life * 10.0 };
                    let recency = 0.5f64.powf((now - last).max(0) as f64 / hl);
                    let use_boost = ((1.0 + acc as f64).ln() / 10f64.ln()).min(1.0);
                    let score = 0.55 * sim.max(0.0) + 0.15 * recency + 0.2 * imp + 0.1 * use_boost;
                    Some(Recalled { id, kind, text: s(b, "text"), score, similarity: sim, importance: imp, age_secs: (now - i(b, "created")).max(0) as u64, level })
                })
                .collect();
            out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
            out.truncate(k);
            out
        })
    }

    pub fn stats(&self) -> MemoryStats {
        self.env.db.read(|v| {
            let mut st = MemoryStats::default();
            for id in v.nodes_with_label("Memory") {
                match v.node(id).map(|b| s(b, "kind")).as_deref() {
                    Some("episodic") => st.episodic += 1,
                    Some("semantic") => st.semantic += 1,
                    Some("procedural") => st.procedural += 1,
                    _ => {}
                }
            }
            st
        })
    }

    pub fn list(&self, kind: Option<MemKind>) -> Vec<Recalled> {
        let now = self.env.clock.now();
        self.env.db.read(|v| {
            let mut ids = v.nodes_with_label("Memory");
            ids.sort_unstable();
            ids.into_iter()
                .filter_map(|id| {
                    let b = v.node(id)?;
                    if let Some(k) = kind {
                        if s(b, "kind") != k.as_str() {
                            return None;
                        }
                    }
                    Some(Recalled { id, kind: s(b, "kind"), text: s(b, "text"), score: 0.0, similarity: 0.0, importance: f(b, "importance"), age_secs: now.saturating_sub(i(b, "created").max(0) as u64), level: Level::Public })
                })
                .collect()
        })
    }

    /// Cluster unconsolidated episodes and distil each large-enough cluster into a semantic memory.
    /// `summarize` receives the member texts (most central first); `None` uses the central episode
    /// plus a count. Returns the ids of the new semantic memories.
    pub fn consolidate(&self, summarize: Option<&dyn Fn(&[String]) -> String>) -> Result<Vec<Id>> {
        struct Ep {
            id: Id,
            text: String,
            emb: Vec<f32>,
            imp: f64,
        }
        let mut eps: Vec<Ep> = self.env.db.read(|v| {
            let mut ids = v.nodes_with_label("Memory");
            ids.sort_unstable();
            ids.into_iter()
                .filter_map(|id| {
                    let b = v.node(id)?;
                    if s(b, "kind") != "episodic" || matches!(b.props().get("consolidated"), Some(Value::Bool(true))) {
                        return None;
                    }
                    Some(Ep { id, text: s(b, "text"), emb: vecf(b, &self.env.emb_key), imp: f(b, "importance") })
                })
                .collect()
        });
        eps.sort_by_key(|e| e.id);
        let mut clusters: Vec<(Vec<f32>, Vec<usize>)> = Vec::new();
        for (ix, e) in eps.iter().enumerate() {
            let mut best: Option<(usize, f32)> = None;
            for (ci, (cent, _)) in clusters.iter().enumerate() {
                let c = cosine(cent, &e.emb);
                if c >= self.cfg.cluster_threshold && best.map(|b| c > b.1).unwrap_or(true) {
                    best = Some((ci, c));
                }
            }
            match best {
                Some((ci, _)) => {
                    let (cent, mem) = &mut clusters[ci];
                    let n = mem.len() as f32;
                    for (c, x) in cent.iter_mut().zip(&e.emb) {
                        *c = (*c * n + x) / (n + 1.0);
                    }
                    mem.push(ix);
                }
                None => clusters.push((e.emb.clone(), vec![ix])),
            }
        }
        let mut created = Vec::new();
        for (cent, mem) in clusters.into_iter().filter(|(_, m)| m.len() >= self.cfg.min_cluster) {
            let mut order = mem.clone();
            order.sort_by(|&a, &b| cosine(&cent, &eps[b].emb).total_cmp(&cosine(&cent, &eps[a].emb)));
            let texts: Vec<String> = order.iter().map(|&ix| eps[ix].text.clone()).collect();
            let summary = match summarize {
                Some(fun) => fun(&texts),
                None => format!("{} (+{} related episodes)", texts[0], texts.len() - 1),
            };
            let imp = mem.iter().map(|&ix| eps[ix].imp).fold(0.0, f64::max);
            let sem = self.remember(MemKind::Semantic, &summary, (imp + 0.1).min(1.0), "consolidator")?;
            let mut t = self.env.db.begin();
            for &ix in &mem {
                t.create_edge("CONSOLIDATES", sem, eps[ix].id, 1.0, Default::default())?;
                t.set_prop(eps[ix].id, "consolidated", Value::Bool(true))?;
            }
            t.commit()?;
            created.push(sem);
        }
        Ok(created)
    }

    /// Forget consolidated episodes whose strength has decayed below the threshold. Semantic and
    /// procedural memories and unconsolidated episodes are never removed here.
    pub fn decay_and_forget(&self) -> Result<usize> {
        let now = self.env.clock.now() as i64;
        let doomed: Vec<Id> = self.env.db.read(|v| {
            v.nodes_with_label("Memory")
                .into_iter()
                .filter(|&id| {
                    let Some(b) = v.node(id) else { return false };
                    s(b, "kind") == "episodic"
                        && matches!(b.props().get("consolidated"), Some(Value::Bool(true)))
                        && self.strength_of(f(b, "importance"), i(b, "access_count"), i(b, "last_access"), now, "episodic") < self.cfg.forget_below
                })
                .collect()
        });
        if !doomed.is_empty() {
            let mut t = self.env.db.begin();
            for id in &doomed {
                t.delete(*id);
            }
            t.commit()?;
        }
        Ok(doomed.len())
    }
}
