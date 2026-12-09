//! Text embeddings.
//!
//! [`Embedder`] is the seam every subsystem uses. Implementations:
//!
//! * [`HashEmbedder`]: dependency-free feature hashing (word unigrams/bigrams, character trigrams). It
//!   captures **lexical overlap, not meaning**. Deterministic, offline, instant. The default.
//! * `HttpEmbedder` (feature `http-llm`, see `embed_http.rs`): any OpenAI-compatible `/v1/embeddings`
//!   endpoint: OpenAI, Voyage/Cohere gateways, or a local model server (Ollama, vLLM, text-embeddings-
//!   inference, LM Studio). This is how foundation-model embeddings enter the system.
//! * [`CachedEmbedder`]: memoises any embedder (and de-duplicates batches), so re-embedding the same
//!   entity names does not cost another API call.
//! * [`FitDim`]: truncates (Matryoshka models) or zero-pads to the multiple-of-8 dimension the GNN needs.
//!
//! Vectors live in the database under a **per-model property key** (`Env::emb_key`), so switching
//! models never collides with an existing vector index; `Kernel::reembed` back-fills the new key.
//! [`eval`] measures retrieval quality (recall@k, MRR) so a model choice can be checked, not assumed.

use crate::error::{invalid, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub trait Embedder: Send + Sync {
    fn dim(&self) -> usize;
    /// Infallible embedding for query paths and legacy callers. Network embedders return a zero
    /// vector on failure; storage paths use [`Embedder::try_embed`] and propagate the error instead.
    fn embed(&self, text: &str) -> Vec<f32>;
    fn try_embed(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.embed(text))
    }
    /// Embed a search query (asymmetric models prepend a different instruction than for documents).
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.try_embed(text)
    }
    /// Embed many documents; network embedders send them in as few requests as possible.
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|t| self.try_embed(t)).collect()
    }
    /// Stable identity of the embedding *space* (model + dimension). Vectors from different ids are not comparable.
    fn id(&self) -> String {
        format!("custom-{}", self.dim())
    }
}

pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        assert!(dim >= 8 && dim % 8 == 0, "dim must be a multiple of 8 (the GNN stalk dimension)");
        HashEmbedder { dim }
    }
}

impl Default for HashEmbedder {
    fn default() -> Self {
        HashEmbedder::new(128)
    }
}

pub(crate) fn fnv(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed.wrapping_mul(0x9E3779B97F4A7C15);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // final avalanche
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// Lower-cased alphanumeric word tokens.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect()
}

const STOP: &[&str] = &["the", "a", "an", "of", "and", "to", "in", "is", "are", "was", "were", "it", "that", "this", "for", "on", "with", "as", "by", "at"];

impl Embedder for HashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }
    fn id(&self) -> String {
        format!("hash-{}-v1", self.dim)
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dim];
        let toks = tokenize(text);
        let mut add = |feat: &[u8], w: f32| {
            let h = fnv(feat, 7);
            let idx = (h % self.dim as u64) as usize;
            let sign = if (h >> 40) & 1 == 0 { 1.0 } else { -1.0 };
            v[idx] += sign * w;
        };
        let content: Vec<&String> = toks.iter().filter(|t| !STOP.contains(&t.as_str())).collect();
        for t in &content {
            add(t.as_bytes(), 1.0);
            let padded = format!("^{t}$");
            let chars: Vec<char> = padded.chars().collect();
            for w in chars.windows(3) {
                let s: String = w.iter().collect();
                add(s.as_bytes(), 0.3);
            }
        }
        for w in content.windows(2) {
            add(format!("{} {}", w[0], w[1]).as_bytes(), 0.6);
        }
        normalize(&mut v);
        v
    }
}

pub fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-12 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub fn is_zero(v: &[f32]) -> bool {
    v.iter().all(|x| *x == 0.0 || !x.is_finite())
}

/// Round up to the next multiple of 8 (the GNN stalk dimension).
pub fn ceil8(d: usize) -> usize {
    d.div_ceil(8) * 8
}

/// Property key under which a model's vectors are stored. The default 128-d hash space keeps the v0.2
/// key (`emb`) so existing databases open unchanged; every other space gets its own key.
pub fn emb_key_for(id: &str) -> String {
    if id == "hash-128-v1" {
        "emb".to_string()
    } else {
        format!("emb_{:08x}", (fnv(id.as_bytes(), 11) & 0xffff_ffff) as u32)
    }
}

// ---- adapters -------------------------------------------------------------------------------------------

/// Fit any embedder to a target dimension: truncate (valid for Matryoshka-trained models only) or
/// zero-pad, then re-normalise. Zero padding preserves cosine similarity exactly.
pub struct FitDim {
    inner: Arc<dyn Embedder>,
    dim: usize,
}

impl FitDim {
    pub fn new(inner: Arc<dyn Embedder>, dim: usize) -> Result<FitDim> {
        if dim < 8 || dim % 8 != 0 {
            return invalid(format!("target dimension {dim} must be a positive multiple of 8"));
        }
        Ok(FitDim { inner, dim })
    }
    fn fit(&self, mut v: Vec<f32>) -> Vec<f32> {
        v.resize(self.dim, 0.0);
        normalize(&mut v);
        v
    }
}

impl Embedder for FitDim {
    fn dim(&self) -> usize {
        self.dim
    }
    fn id(&self) -> String {
        format!("{}@{}", self.inner.id(), self.dim)
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        self.try_embed(text).unwrap_or_else(|_| vec![0.0; self.dim])
    }
    fn try_embed(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.fit(self.inner.try_embed(text)?))
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.fit(self.inner.embed_query(text)?))
    }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(self.inner.embed_batch(texts)?.into_iter().map(|v| self.fit(v)).collect())
    }
}

/// Memoising wrapper: identical texts are embedded once; batches are de-duplicated and only the misses
/// reach the inner embedder (one request). Bounded: when full, a quarter of the entries are dropped.
pub struct CachedEmbedder {
    inner: Arc<dyn Embedder>,
    cap: usize,
    docs: Mutex<HashMap<u128, Arc<Vec<f32>>>>,
    queries: Mutex<HashMap<u128, Arc<Vec<f32>>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

fn key128(text: &str) -> u128 {
    ((fnv(text.as_bytes(), 1) as u128) << 64) | fnv(text.as_bytes(), 2) as u128
}

impl CachedEmbedder {
    pub fn new(inner: Arc<dyn Embedder>, capacity: usize) -> CachedEmbedder {
        CachedEmbedder { inner, cap: capacity.max(16), docs: Mutex::new(HashMap::new()), queries: Mutex::new(HashMap::new()), hits: AtomicU64::new(0), misses: AtomicU64::new(0) }
    }
    /// `(hits, misses)` since creation.
    pub fn stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }
    fn put(&self, map: &Mutex<HashMap<u128, Arc<Vec<f32>>>>, k: u128, v: Vec<f32>) -> Arc<Vec<f32>> {
        let mut m = map.lock().unwrap();
        if m.len() >= self.cap {
            let drop: Vec<u128> = m.keys().copied().take(self.cap / 4 + 1).collect();
            drop.iter().for_each(|k| {
                m.remove(k);
            });
        }
        let a = Arc::new(v);
        m.insert(k, a.clone());
        a
    }
}

impl Embedder for CachedEmbedder {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn id(&self) -> String {
        self.inner.id()
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        self.try_embed(text).unwrap_or_else(|_| vec![0.0; self.inner.dim()])
    }
    fn try_embed(&self, text: &str) -> Result<Vec<f32>> {
        let k = key128(text);
        if let Some(v) = self.docs.lock().unwrap().get(&k) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((**v).clone());
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let v = self.inner.try_embed(text)?;
        self.put(&self.docs, k, v.clone());
        Ok(v)
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        let k = key128(text);
        if let Some(v) = self.queries.lock().unwrap().get(&k) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((**v).clone());
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let v = self.inner.embed_query(text)?;
        self.put(&self.queries, k, v.clone());
        Ok(v)
    }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut missing: Vec<(u128, String)> = Vec::new();
        {
            let m = self.docs.lock().unwrap();
            for (i, t) in texts.iter().enumerate() {
                let k = key128(t);
                match m.get(&k) {
                    Some(v) => {
                        self.hits.fetch_add(1, Ordering::Relaxed);
                        out[i] = Some((**v).clone());
                    }
                    None => {
                        if !missing.iter().any(|(mk, _)| *mk == k) {
                            missing.push((k, t.clone()));
                        }
                    }
                }
            }
        }
        if !missing.is_empty() {
            self.misses.fetch_add(missing.len() as u64, Ordering::Relaxed);
            let texts_m: Vec<String> = missing.iter().map(|(_, t)| t.clone()).collect();
            let vs = self.inner.embed_batch(&texts_m)?;
            if vs.len() != missing.len() {
                return invalid(format!("embedder returned {} vectors for {} inputs", vs.len(), missing.len()));
            }
            let by_key: HashMap<u128, Vec<f32>> = missing.iter().map(|(k, _)| *k).zip(vs).collect();
            for (k, v) in &by_key {
                self.put(&self.docs, *k, v.clone());
            }
            for (i, t) in texts.iter().enumerate() {
                if out[i].is_none() {
                    out[i] = by_key.get(&key128(t)).cloned();
                }
            }
        }
        Ok(out.into_iter().map(|o| o.unwrap_or_default()).collect())
    }
}

// ---- retrieval evaluation ---------------------------------------------------------------------------------

/// Measure how well an embedder retrieves: no claim about a model should be taken on trust.
pub mod eval {
    use super::{cosine, Embedder};
    use crate::error::Result;

    #[derive(Clone, Debug)]
    pub struct EvalSet {
        pub name: String,
        pub docs: Vec<String>,
        /// `(query, index of the one relevant document)`.
        pub queries: Vec<(String, usize)>,
    }

    #[derive(Clone, Debug)]
    pub struct Metrics {
        pub recall_at_1: f64,
        pub recall_at_3: f64,
        pub mrr: f64,
        pub queries: usize,
    }

    impl std::fmt::Display for Metrics {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "recall@1 {:.2}  recall@3 {:.2}  MRR {:.2}  ({} queries)", self.recall_at_1, self.recall_at_3, self.mrr, self.queries)
        }
    }

    pub fn retrieval(e: &dyn Embedder, set: &EvalSet) -> Result<Metrics> {
        let dv = e.embed_batch(&set.docs)?;
        let (mut r1, mut r3, mut mrr) = (0.0, 0.0, 0.0);
        for (q, rel) in &set.queries {
            let qv = e.embed_query(q)?;
            let mut order: Vec<(usize, f32)> = dv.iter().enumerate().map(|(i, d)| (i, cosine(&qv, d))).collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let rank = order.iter().position(|(i, _)| i == rel).unwrap_or(order.len());
            if rank == 0 {
                r1 += 1.0;
            }
            if rank < 3 {
                r3 += 1.0;
            }
            mrr += 1.0 / (rank as f64 + 1.0);
        }
        let n = set.queries.len().max(1) as f64;
        Ok(Metrics { recall_at_1: r1 / n, recall_at_3: r3 / n, mrr: mrr / n, queries: set.queries.len() })
    }

    fn docs() -> Vec<String> {
        [
            "The company hired a new chief financial officer last quarter.",
            "Heavy rain caused flooding across the coastal region.",
            "The engineer repaired the broken server in the data center.",
            "Researchers published results on a new cancer treatment.",
            "The central bank raised interest rates to fight inflation.",
            "The striker scored twice in the championship match.",
            "A software update fixed the security vulnerability.",
            "Farmers reported a poor harvest because of drought.",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    /// Queries that reuse the documents' own words: what lexical embedders are good at.
    pub fn lexical_set() -> EvalSet {
        let q = [
            ("new chief financial officer hired", 0),
            ("flooding in the coastal region after heavy rain", 1),
            ("engineer repaired the server", 2),
            ("cancer treatment research results", 3),
            ("central bank interest rates inflation", 4),
            ("striker scored in the championship match", 5),
            ("security vulnerability fixed by software update", 6),
            ("poor harvest drought farmers", 7),
        ];
        EvalSet { name: "lexical".into(), docs: docs(), queries: q.iter().map(|(a, b)| (a.to_string(), *b)).collect() }
    }

    /// Paraphrases with almost no shared words: what needs real semantic embeddings.
    pub fn paraphrase_set() -> EvalSet {
        let q = [
            ("an executive in charge of money matters was recruited recently", 0),
            ("storms inundated towns near the sea", 1),
            ("technician fixed the malfunctioning machine in the facility", 2),
            ("scientists announced findings about a novel oncology therapy", 3),
            ("monetary authority tightened borrowing costs against rising prices", 4),
            ("forward netted a brace in the final game", 5),
            ("patch closed a hole that hackers could exploit", 6),
            ("crops failed since there was no water from the sky", 7),
        ];
        EvalSet { name: "paraphrase".into(), docs: docs(), queries: q.iter().map(|(a, b)| (a.to_string(), *b)).collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Counting(AtomicU64, AtomicU64);
    impl Embedder for Counting {
        fn dim(&self) -> usize {
            8
        }
        fn embed(&self, t: &str) -> Vec<f32> {
            self.try_embed(t).unwrap()
        }
        fn try_embed(&self, t: &str) -> Result<Vec<f32>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(HashEmbedder::new(8).embed(t))
        }
        fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            self.1.fetch_add(1, Ordering::SeqCst);
            Ok(texts.iter().map(|t| HashEmbedder::new(8).embed(t)).collect())
        }
    }

    #[test]
    fn cache_dedupes_and_batches() {
        let inner = Arc::new(Counting(AtomicU64::new(0), AtomicU64::new(0)));
        let c = CachedEmbedder::new(inner.clone(), 100);
        c.try_embed("alpha").unwrap();
        c.try_embed("alpha").unwrap();
        assert_eq!(inner.0.load(Ordering::SeqCst), 1);
        let texts: Vec<String> = ["alpha", "beta", "beta", "gamma"].iter().map(|s| s.to_string()).collect();
        let out = c.embed_batch(&texts).unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(out[1], out[2]);
        assert_eq!(inner.1.load(Ordering::SeqCst), 1, "one batch call");
        let (h, m) = c.stats();
        assert!(h >= 2 && m >= 3, "hits {h} misses {m}");
    }

    #[test]
    fn fit_dim_pads_without_changing_cosine_and_truncates() {
        let e: Arc<dyn Embedder> = Arc::new(HashEmbedder::new(8));
        let f = FitDim::new(e.clone(), 16).unwrap();
        let (a, b) = ("solar panel array", "solar panels installed");
        let c0 = cosine(&e.embed(a), &e.embed(b));
        let c1 = cosine(&f.embed(a), &f.embed(b));
        assert!((c0 - c1).abs() < 1e-5, "{c0} vs {c1}");
        assert_eq!(f.dim(), 16);
        let t = FitDim::new(Arc::new(HashEmbedder::new(64)), 8).unwrap();
        let v = t.embed("anything at all");
        assert_eq!(v.len(), 8);
        assert!((v.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4, "re-normalised");
        assert!(FitDim::new(e, 12).is_err());
    }

    #[test]
    fn eval_harness_separates_lexical_from_semantic_ability() {
        let h = HashEmbedder::default();
        let lex = eval::retrieval(&h, &eval::lexical_set()).unwrap();
        let par = eval::retrieval(&h, &eval::paraphrase_set()).unwrap();
        assert!(lex.recall_at_1 >= 0.85, "hash embedder should do well on lexical queries: {lex}");
        assert!(par.recall_at_1 < lex.recall_at_1, "...and worse on paraphrases (that is why a real model is needed): lexical {lex} vs paraphrase {par}");
        // an oracle that knows the topics proves the harness itself reaches 1.0
        struct Topics;
        impl Embedder for Topics {
            fn dim(&self) -> usize {
                8
            }
            fn embed(&self, t: &str) -> Vec<f32> {
                let t = t.to_lowercase();
                let groups: [&[&str]; 8] = [&["financ", "money", "executive"], &["flood", "storm", "inundat", "rain"], &["server", "machine", "technician", "engineer"], &["cancer", "oncology", "therapy"], &["bank", "monetary", "interest", "borrowing"], &["striker", "forward", "match", "game"], &["vulnerab", "patch", "hackers", "security"], &["harvest", "crops", "drought", "water"]];
                let mut v: Vec<f32> = groups.iter().map(|g| g.iter().filter(|w| t.contains(*w)).count() as f32).collect();
                normalize(&mut v);
                v
            }
        }
        assert_eq!(eval::retrieval(&Topics, &eval::paraphrase_set()).unwrap().recall_at_1, 1.0);
    }

    #[test]
    fn emb_keys_keep_v02_compat() {
        assert_eq!(emb_key_for(&HashEmbedder::default().id()), "emb");
        assert_ne!(emb_key_for("http:text-embedding-3-small:1536"), "emb");
        assert_ne!(emb_key_for(&HashEmbedder::new(64).id()), "emb");
        assert_eq!(ceil8(1536), 1536);
        assert_eq!(ceil8(10), 16);
    }
}
