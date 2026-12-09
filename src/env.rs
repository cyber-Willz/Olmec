//! Shared handles every subsystem is built on: the NexGraph database, the embedder and the clock.

use crate::clock::Clock;
use crate::embed::{emb_key_for, is_zero, Embedder};
use crate::error::{invalid, Result};
use nexgraph::model::Body;
use nexgraph::{Database, Metric, Value};
use std::sync::Arc;

#[derive(Clone)]
pub struct Env {
    pub db: Arc<Database>,
    pub emb: Arc<dyn Embedder>,
    pub clock: Arc<dyn Clock>,
    /// Property key holding this embedder's vectors (`emb` for the v0.2 default space).
    pub emb_key: String,
}

impl Env {
    pub fn new(db: Arc<Database>, emb: Arc<dyn Embedder>, clock: Arc<dyn Clock>) -> Result<Env> {
        if emb.dim() % 8 != 0 || emb.dim() == 0 {
            return invalid(format!("embedding dimension {} must be a positive multiple of 8 (use embed::FitDim to adapt)", emb.dim()));
        }
        let emb_key = emb_key_for(&emb.id());
        let env = Env { db, emb, clock, emb_key };
        env.init_schema()?;
        Ok(env)
    }

    /// Idempotently create the indexes the OS relies on (also upgrades v0.2 databases in place).
    pub fn init_schema(&self) -> Result<()> {
        let dim = self.emb.dim() as u32;
        let k = self.emb_key.as_str();
        let props: [(&str, &str); 7] = [("Entity", "norm"), ("Approval", "key"), ("Process", "pid"), ("Audit", "seq"), ("Reputation", "rk"), ("PolicyRule", "rid"), ("Job", "jid")];
        let vecs: [(&str, &str); 2] = [("Entity", k), ("Memory", k)];
        let (need_p, need_v) = self.db.read(|v| {
            (
                props.iter().filter(|(l, p)| !v.has_prop_index(l, p)).copied().collect::<Vec<_>>(),
                vecs.iter().filter(|(l, p)| !v.has_vector_index(l, p)).copied().collect::<Vec<_>>(),
            )
        });
        if !need_p.is_empty() || !need_v.is_empty() {
            let mut t = self.db.begin();
            for (l, p) in need_p {
                t.create_property_index(l, p);
            }
            for (l, p) in need_v {
                t.create_vector_index(l, p, dim, Metric::Cosine);
            }
            t.commit()?;
        }
        Ok(())
    }

    /// Embed text for storage; failures propagate (a half-written or zero vector would poison search).
    pub fn embed_doc(&self, text: &str) -> Result<Vec<f32>> {
        let v = self.emb.try_embed(text)?;
        self.check_vec(v)
    }

    /// Embed a search query; `None` when the embedder is unavailable (callers fall back to lexical retrieval).
    pub fn embed_query(&self, text: &str) -> Option<Vec<f32>> {
        self.emb.embed_query(text).ok().and_then(|v| self.check_vec(v).ok())
    }

    pub fn check_vec(&self, v: Vec<f32>) -> Result<Vec<f32>> {
        if v.len() != self.emb.dim() {
            return invalid(format!("embedder returned {} dims, expected {}", v.len(), self.emb.dim()));
        }
        if is_zero(&v) {
            return invalid("embedder returned an all-zero / non-finite vector");
        }
        Ok(v)
    }

    /// `(embedded, total)` over entities and memories for the current embedding space.
    pub fn embedding_coverage(&self) -> (usize, usize) {
        let k = self.emb_key.clone();
        self.db.read(|v| {
            let mut have = 0;
            let mut total = 0;
            for label in ["Entity", "Memory"] {
                for id in v.nodes_with_label(label) {
                    total += 1;
                    if matches!(v.node(id).and_then(|b| b.props().get(&k)), Some(Value::Vector(x)) if !x.is_empty()) {
                        have += 1;
                    }
                }
            }
            (have, total)
        })
    }
}

// ---- small property accessors over nexgraph bodies -------------------------------------------

pub(crate) fn s(b: &Body, k: &str) -> String {
    b.props().get(k).and_then(|v| v.as_str()).unwrap_or("").to_string()
}
pub(crate) fn f(b: &Body, k: &str) -> f64 {
    b.props().get(k).and_then(|v| v.as_f64()).unwrap_or(0.0)
}
pub(crate) fn i(b: &Body, k: &str) -> i64 {
    b.props().get(k).and_then(|v| v.as_i64()).unwrap_or(0)
}
pub(crate) fn vecf(b: &Body, k: &str) -> Vec<f32> {
    match b.props().get(k) {
        Some(Value::Vector(v)) => v.clone(),
        _ => Vec::new(),
    }
}
