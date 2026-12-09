//! Graph learning on the knowledge graph with **HilbNet** (sheaf neural network).
//!
//! Each entity is a node whose stalk is a `d`-dimensional space carrying `F` channels. Node features
//! are *leak-free*: a folded name embedding plus role histograms (which predicates the entity is the
//! subject / object of). The stored entity `kind` is never an input, so it can be a label.
//! Transports (the sheaf's restriction maps) are learned per fact (Householder reflections, near
//! identity at init) and trained jointly with the convolution weights through HilbNet's hand-written
//! backward pass.
//!
//! Two tasks share one trainer:
//!
//! * **link model**: self-supervised, logistic loss on observed facts against sampled non-facts.
//!   Gives entity embeddings, link suggestions (`related`) and per-fact *surprise* scores.
//! * **kind model**: supervised classification of entities into the kinds that humans/facts have
//!   already labelled; predicts the kind of unlabelled entities.
//!
//! Each training run first fits on a split and reports held-out quality next to a baseline that does
//! not use the graph, then refits on everything. Nothing the GNN produces is written back as fact:
//! outputs are *proposals* for the human-in-the-loop gate.

use crate::embed::normalize;
use crate::env::{i as geti, s as gets, Env};
use crate::error::{invalid, Result};
use crate::kg::{KgSnapshot, KnowledgeGraph};
use hilbnet::linalg::Mat;
use hilbnet::model::{Activation, Grads, HilbNet, HilbNetConfig};
use hilbnet::optim::{clip_global_norm, cosine_lr, Adam};
use hilbnet::sheaf::{Edge, Graph, Normalization, SheafLaplacian};
use hilbnet::transport::{TransportKind, TransportParams};
use nexgraph::{props, Id, Value};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, RwLock};

pub const MAX_NODES: usize = 5000;

#[derive(Clone, Debug)]
pub struct GnnConfig {
    pub stalk: usize,
    pub hidden: usize,
    pub order: usize,
    pub out_dim: usize,
    pub epochs: usize,
    pub lr: f64,
    pub holdout: f64,
    pub seed: u64,
    pub transport: TransportKind,
}

impl Default for GnnConfig {
    fn default() -> Self {
        GnnConfig { stalk: 8, hidden: 32, order: 2, out_dim: 32, epochs: 600, lr: 0.05, holdout: 0.15, seed: 7, transport: TransportKind::Householder { r: 2 } }
    }
}

#[derive(Clone)]
struct Model {
    net: HilbNet,
    pair_t: HashMap<(Id, Id), Mat>,
    classes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct LinkReport {
    pub nodes: usize,
    pub facts: usize,
    pub first_loss: f64,
    pub last_loss: f64,
    /// Held-out facts vs random non-facts; `None` when the graph is too small to hold any out.
    pub holdout_auc: Option<f64>,
    /// Same metric using cosine of the raw input features (no graph): the baseline to beat.
    pub baseline_auc: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct KindReport {
    pub labelled: usize,
    pub classes: Vec<String>,
    pub holdout_accuracy: Option<f64>,
    pub majority_baseline: Option<f64>,
    pub last_loss: f64,
}

#[derive(Clone, Debug)]
pub struct LinkCandidate {
    pub entity: Id,
    pub name: String,
    pub score: f64,
    pub probability: f64,
}

#[derive(Clone, Debug)]
pub struct EdgeScore {
    pub a: Id,
    pub b: Id,
    pub a_name: String,
    pub b_name: String,
    /// `1 - sigmoid(z_a . z_b)`: how unexpected the link model finds this fact.
    pub surprise: f64,
    /// Sheaf Dirichlet energy of the pair under the learned transport: `w |x_a - P x_b|^2`.
    pub energy: f64,
}

#[derive(Clone, Debug)]
pub struct KindPrediction {
    pub entity: Id,
    pub name: String,
    pub kind: String,
    /// Softmax of the model outputs for the top class: a heuristic, not a calibrated probability.
    pub confidence: f64,
}

#[derive(Clone)]
pub struct Gnn {
    env: Env,
    kg: KnowledgeGraph,
    pub cfg: GnnConfig,
    link: Arc<RwLock<Option<Model>>>,
    kind: Arc<RwLock<Option<Model>>>,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ (h >> 29)
}

impl Gnn {
    pub fn new(env: Env, kg: KnowledgeGraph) -> Gnn {
        let g = Gnn { env, kg, cfg: GnnConfig::default(), link: Arc::new(RwLock::new(None)), kind: Arc::new(RwLock::new(None)) };
        *g.link.write().unwrap() = g.load_model("link");
        *g.kind.write().unwrap() = g.load_model("kind");
        g
    }

    pub fn is_trained(&self) -> bool {
        self.link.read().unwrap().is_some()
    }
    pub fn kind_trained(&self) -> bool {
        self.kind.read().unwrap().is_some()
    }

    fn channels0(&self) -> Result<usize> {
        let d = self.env.emb.dim();
        if d % self.cfg.stalk != 0 {
            return invalid(format!("embedding dim {d} not divisible by stalk {}", self.cfg.stalk));
        }
        Ok(d / self.cfg.stalk)
    }

    /// Node features as an `(n d) x F` signal: `[folded name embedding | out-role | in-role]`.
    fn features(&self, snap: &KgSnapshot) -> Result<Mat> {
        let dim = self.env.emb.dim();
        let (d, f0) = (self.cfg.stalk, self.channels0()?);
        let (nm, rl) = (dim / 2, dim / 4);
        let n = snap.ids.len();
        let mut x = Mat::zeros(n * d, f0);
        for i in 0..n {
            let mut v = vec![0f32; dim];
            let e = self.env.emb.try_embed(&snap.names[i])?;
            for k in 0..dim {
                v[k % nm] += e[k];
            }
            for (off, preds) in [(nm, &snap.out_preds[i]), (nm + rl, &snap.in_preds[i])] {
                for p in preds {
                    v[off + (fnv(p) % rl as u64) as usize] += 1.0;
                }
                for k in off..off + rl {
                    v[k] = (1.0 + v[k]).ln();
                }
            }
            // each block is L2-normalised so no block dominates
            for (a, b) in [(0, nm), (nm, nm + rl), (nm + rl, dim)] {
                normalize(&mut v[a..b]);
            }
            for t in 0..d {
                for c in 0..f0 {
                    x.data[(i * d + t) * f0 + c] = v[t * f0 + c] as f64;
                }
            }
        }
        Ok(x)
    }

    fn graph(snap: &KgSnapshot, edges: &[(usize, usize, f64)]) -> Graph {
        Graph { n: snap.ids.len(), edges: edges.iter().map(|&(i, j, w)| Edge { i, j, w: w.max(1e-3) }).collect() }
    }

    fn net_cfg(&self, n: usize, t_out: usize) -> Result<HilbNetConfig> {
        Ok(HilbNetConfig { n, d: self.cfg.stalk, channels: vec![self.channels0()?, self.cfg.hidden], order: self.cfg.order, t_out, activation: Activation::Tanh })
    }

    /// Generic full-batch trainer. `loss` maps predictions to `(loss, dloss/dpred)`.
    fn fit(&self, snap: &KgSnapshot, edges: &[(usize, usize, f64)], x: &Mat, t_out: usize, mut loss: impl FnMut(&Mat) -> (f64, Mat)) -> Result<(HilbNet, TransportParams, Vec<f64>)> {
        let g = Self::graph(snap, edges);
        let cfg = self.net_cfg(g.n, t_out)?;
        let mut rng = StdRng::seed_from_u64(self.cfg.seed);
        let mut net = HilbNet::new(cfg.clone(), &mut rng);
        let mut tp = TransportParams::new_near_identity(self.cfg.transport, cfg.d, g.edges.len(), 0.05, &mut rng);
        let (mut oc, mut or_, mut ot) = (Adam::new(net.conv.len()), Adam::new(net.readout.len()), Adam::new(tp.n_params()));
        let mut losses = Vec::with_capacity(self.cfg.epochs);
        for ep in 0..self.cfg.epochs {
            let lap = SheafLaplacian::new(&g, cfg.d, tp.matrices(), Normalization::Symmetric);
            let (pred, cache) = net.forward(&lap, x);
            let (l, dpred) = loss(&pred);
            losses.push(l);
            let mut gr = Grads::zeros(&cfg, g.edges.len());
            net.backward(&lap, &cache, &dpred, &mut gr);
            let mut tg = tp.backward(&gr.transports);
            clip_global_norm(&mut [&mut gr.conv, &mut gr.readout, &mut tg], 5.0);
            let lr = cosine_lr(self.cfg.lr, self.cfg.lr * 0.05, ep, self.cfg.epochs);
            oc.step(&mut net.conv, &gr.conv, lr);
            or_.step(&mut net.readout, &gr.readout, lr);
            ot.step(&mut tp.params, &tg, lr);
        }
        // Quantise to f32 so the live model is bit-identical to what is persisted.
        net.conv.iter_mut().for_each(|v| *v = *v as f32 as f64);
        net.readout.iter_mut().for_each(|v| *v = *v as f32 as f64);
        tp.params.iter_mut().for_each(|v| *v = *v as f32 as f64);
        Ok((net, tp, losses))
    }

    fn pair_map(snap: &KgSnapshot, edges: &[(usize, usize, f64)], tp: &TransportParams) -> HashMap<(Id, Id), Mat> {
        edges.iter().enumerate().map(|(e, &(i, j, _))| ((snap.ids[i], snap.ids[j]), tp.matrix(e))).collect()
    }

    fn infer(&self, m: &Model, snap: &KgSnapshot, x: &Mat) -> Result<Mat> {
        let g = Self::graph(snap, &snap.edges);
        let d = self.cfg.stalk;
        let tr: Vec<Mat> = snap.edges.iter().map(|&(i, j, _)| m.pair_t.get(&(snap.ids[i], snap.ids[j])).cloned().unwrap_or_else(|| Mat::eye(d))).collect();
        let lap = SheafLaplacian::new(&g, d, tr, Normalization::Symmetric);
        let mut net = m.net.clone();
        net.cfg.n = snap.ids.len();
        Ok(net.forward(&lap, x).0)
    }

    fn check_size(snap: &KgSnapshot) -> Result<()> {
        if snap.ids.len() > MAX_NODES {
            return invalid(format!("graph has {} entities; the dense GNN trainer is capped at {MAX_NODES}", snap.ids.len()));
        }
        Ok(())
    }

    // ---- link model -----------------------------------------------------------------------

    pub fn train_link(&self) -> Result<LinkReport> {
        let snap = self.kg.snapshot();
        Self::check_size(&snap)?;
        if snap.edges.len() < 3 {
            return invalid("need at least 3 active facts to train the link model");
        }
        let x = self.features(&snap)?;
        let n = snap.ids.len();
        let all: HashSet<(usize, usize)> = snap.edges.iter().map(|&(a, b, _)| (a, b)).collect();
        let mut rng = StdRng::seed_from_u64(self.cfg.seed ^ 0xA11);

        let mut holdout_auc = None;
        let mut baseline_auc = None;
        let n_hold = ((snap.edges.len() as f64) * self.cfg.holdout).floor() as usize;
        if snap.edges.len() >= 20 && n_hold >= 2 {
            let mut idx: Vec<usize> = (0..snap.edges.len()).collect();
            for k in (1..idx.len()).rev() {
                idx.swap(k, rng.gen_range(0..=k));
            }
            let hold: BTreeSet<usize> = idx[..n_hold].iter().copied().collect();
            let train: Vec<(usize, usize, f64)> = snap.edges.iter().enumerate().filter(|(k, _)| !hold.contains(k)).map(|(_, e)| *e).collect();
            let (net, tp, _) = self.fit(&snap, &train, &x, self.cfg.out_dim, link_loss(train.clone(), n, all.clone(), self.cfg.seed))?;
            let model = Model { net, pair_t: Self::pair_map(&snap, &train, &tp), classes: vec![] };
            let train_snap = KgSnapshot { edges: train, ..snap.clone() };
            let z = self.infer(&model, &train_snap, &x)?;
            let pos: Vec<(usize, usize)> = hold.iter().map(|&k| (snap.edges[k].0, snap.edges[k].1)).collect();
            let neg = sample_negatives(&mut rng, n, &all, pos.len());
            holdout_auc = Some(auc(&pos.iter().map(|&(a, b)| dot(&z, a, b)).collect::<Vec<_>>(), &neg.iter().map(|&(a, b)| dot(&z, a, b)).collect::<Vec<_>>()));
            let fx = feature_rows(&x, n, self.cfg.stalk);
            baseline_auc = Some(auc(&pos.iter().map(|&(a, b)| cos(&fx[a], &fx[b])).collect::<Vec<_>>(), &neg.iter().map(|&(a, b)| cos(&fx[a], &fx[b])).collect::<Vec<_>>()));
        }

        let (net, tp, losses) = self.fit(&snap, &snap.edges, &x, self.cfg.out_dim, link_loss(snap.edges.clone(), n, all, self.cfg.seed))?;
        let model = Model { net, pair_t: Self::pair_map(&snap, &snap.edges, &tp), classes: vec![] };
        self.save_model("link", &model)?;
        *self.link.write().unwrap() = Some(model);
        Ok(LinkReport { nodes: n, facts: snap.edges.len(), first_loss: losses[0], last_loss: *losses.last().unwrap(), holdout_auc, baseline_auc })
    }

    /// Entities most likely to be related to `entity` but not yet linked to it.
    pub fn related(&self, entity: Id, k: usize) -> Result<Vec<LinkCandidate>> {
        let guard = self.link.read().unwrap();
        let Some(m) = guard.as_ref() else { return invalid("link model not trained (run gnn train)") };
        let snap = self.kg.snapshot();
        let idx = snap.index_of();
        let Some(&i) = idx.get(&entity) else { return invalid("unknown entity") };
        let x = self.features(&snap)?;
        let z = self.infer(m, &snap, &x)?;
        let linked: HashSet<usize> = snap.edges.iter().filter_map(|&(a, b, _)| if a == i { Some(b) } else if b == i { Some(a) } else { None }).collect();
        let mut c: Vec<LinkCandidate> = (0..snap.ids.len())
            .filter(|&j| j != i && !linked.contains(&j))
            .map(|j| {
                let sc = dot(&z, i, j);
                LinkCandidate { entity: snap.ids[j], name: snap.names[j].clone(), score: sc, probability: sigmoid(sc) }
            })
            .collect();
        c.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.entity.cmp(&b.entity)));
        c.truncate(k);
        Ok(c)
    }

    /// Per-fact surprise and sheaf energy, most surprising first.
    pub fn edge_scores(&self) -> Result<Vec<EdgeScore>> {
        let guard = self.link.read().unwrap();
        let Some(m) = guard.as_ref() else { return invalid("link model not trained (run gnn train)") };
        let snap = self.kg.snapshot();
        let x = self.features(&snap)?;
        let z = self.infer(m, &snap, &x)?;
        let (d, f0) = (self.cfg.stalk, self.channels0()?);
        let mut out = Vec::new();
        for &(i, j, w) in &snap.edges {
            let p = m.pair_t.get(&(snap.ids[i], snap.ids[j])).cloned().unwrap_or_else(|| Mat::eye(d));
            // energy = w * |x_i - P x_j|^2 over the d x F stalk
            let mut e = 0.0;
            for r in 0..d {
                for c in 0..f0 {
                    let mut px = 0.0;
                    for t in 0..d {
                        px += p.at(r, t) * x.data[(j * d + t) * f0 + c];
                    }
                    let diff = x.data[(i * d + r) * f0 + c] - px;
                    e += diff * diff;
                }
            }
            out.push(EdgeScore { a: snap.ids[i], b: snap.ids[j], a_name: snap.names[i].clone(), b_name: snap.names[j].clone(), surprise: 1.0 - sigmoid(dot(&z, i, j)), energy: w * e });
        }
        out.sort_by(|a, b| b.surprise.total_cmp(&a.surprise).then(a.a.cmp(&b.a)));
        Ok(out)
    }

    // ---- kind model -----------------------------------------------------------------------

    pub fn train_kind(&self) -> Result<KindReport> {
        let snap = self.kg.snapshot();
        Self::check_size(&snap)?;
        if snap.edges.is_empty() {
            return invalid("need active facts to train the kind model");
        }
        let classes: Vec<String> = snap.kinds.iter().filter(|k| !k.is_empty()).cloned().collect::<BTreeSet<_>>().into_iter().collect();
        let labelled: Vec<usize> = (0..snap.ids.len()).filter(|&i| !snap.kinds[i].is_empty()).collect();
        if classes.len() < 2 || labelled.len() < 4 {
            return invalid("need at least 2 kinds and 4 labelled entities to train the kind model");
        }
        let cidx: HashMap<&str, usize> = classes.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
        let x = self.features(&snap)?;
        let n = snap.ids.len();
        let c = classes.len();
        let mut target = Mat::zeros(n, c);
        for &i in &labelled {
            target.data[i * c + cidx[snap.kinds[i].as_str()]] = 1.0;
        }
        let mut rng = StdRng::seed_from_u64(self.cfg.seed ^ 0xB22);
        let (mut hold_acc, mut maj) = (None, None);
        if labelled.len() >= 12 {
            let mut l = labelled.clone();
            for k in (1..l.len()).rev() {
                l.swap(k, rng.gen_range(0..=k));
            }
            let nh = (l.len() / 5).max(2);
            let (hold, train) = l.split_at(nh);
            let mut mask = vec![false; n];
            train.iter().for_each(|&i| mask[i] = true);
            let (net, tp, _) = self.fit(&snap, &snap.edges, &x, c, |p| masked_mse(p, &target, &mask))?;
            let model = Model { net, pair_t: Self::pair_map(&snap, &snap.edges, &tp), classes: classes.clone() };
            let z = self.infer(&model, &snap, &x)?;
            let correct = hold.iter().filter(|&&i| argmax(&z.data[i * c..(i + 1) * c]) == cidx[snap.kinds[i].as_str()]).count();
            hold_acc = Some(correct as f64 / hold.len() as f64);
            let mut cnt = vec![0usize; c];
            train.iter().for_each(|&i| cnt[cidx[snap.kinds[i].as_str()]] += 1);
            let major = argmax(&cnt.iter().map(|&v| v as f64).collect::<Vec<_>>());
            maj = Some(hold.iter().filter(|&&i| cidx[snap.kinds[i].as_str()] == major).count() as f64 / hold.len() as f64);
        }
        let mut mask = vec![false; n];
        labelled.iter().for_each(|&i| mask[i] = true);
        let (net, tp, losses) = self.fit(&snap, &snap.edges, &x, c, |p| masked_mse(p, &target, &mask))?;
        let model = Model { net, pair_t: Self::pair_map(&snap, &snap.edges, &tp), classes: classes.clone() };
        self.save_model("kind", &model)?;
        *self.kind.write().unwrap() = Some(model);
        Ok(KindReport { labelled: labelled.len(), classes, holdout_accuracy: hold_acc, majority_baseline: maj, last_loss: *losses.last().unwrap() })
    }

    /// Predicted kinds for entities that have no kind yet (also stored as `predicted_kind`).
    pub fn predict_kinds(&self) -> Result<Vec<KindPrediction>> {
        let guard = self.kind.read().unwrap();
        let Some(m) = guard.as_ref() else { return invalid("kind model not trained (run gnn train)") };
        let snap = self.kg.snapshot();
        let x = self.features(&snap)?;
        let z = self.infer(m, &snap, &x)?;
        let c = m.classes.len();
        let mut out = Vec::new();
        for i in 0..snap.ids.len() {
            if !snap.kinds[i].is_empty() {
                continue;
            }
            let row = &z.data[i * c..(i + 1) * c];
            let top = argmax(row);
            let mx = row.iter().cloned().fold(f64::MIN, f64::max);
            let den: f64 = row.iter().map(|v| (v - mx).exp()).sum();
            let conf = 1.0 / den;
            self.kg.set_prediction(snap.ids[i], &m.classes[top], conf)?;
            out.push(KindPrediction { entity: snap.ids[i], name: snap.names[i].clone(), kind: m.classes[top].clone(), confidence: conf });
        }
        out.sort_by(|a, b| b.confidence.total_cmp(&a.confidence).then(a.entity.cmp(&b.entity)));
        Ok(out)
    }

    // ---- persistence ----------------------------------------------------------------------

    fn save_model(&self, name: &str, m: &Model) -> Result<()> {
        let old: Vec<Id> = self.env.db.read(|v| v.nodes_with_label("GnnModel").into_iter().filter(|&id| v.node(id).map(|b| gets(b, "name") == name).unwrap_or(false)).collect());
        let mut pairs: Vec<(&(Id, Id), &Mat)> = m.pair_t.iter().collect();
        pairs.sort_by_key(|(k, _)| **k);
        let ids: Vec<Value> = pairs.iter().flat_map(|(k, _)| [Value::Int(k.0 as i64), Value::Int(k.1 as i64)]).collect();
        let tm: Vec<f32> = pairs.iter().flat_map(|(_, mat)| mat.data.iter().map(|&v| v as f32)).collect();
        let mut t = self.env.db.begin();
        for id in old {
            t.delete(id);
        }
        t.create_node(
            &["GnnModel"],
            props([
                ("name", Value::from(name)),
                ("conv", Value::Vector(m.net.conv.iter().map(|&v| v as f32).collect())),
                ("readout", Value::Vector(m.net.readout.iter().map(|&v| v as f32).collect())),
                ("t_out", Value::Int(m.net.cfg.t_out as i64)),
                ("d", Value::Int(m.net.cfg.d as i64)),
                ("order", Value::Int(m.net.cfg.order as i64)),
                ("channels", Value::List(m.net.cfg.channels.iter().map(|&c| Value::Int(c as i64)).collect())),
                ("pairs", Value::List(ids)),
                ("tmats", Value::Vector(tm)),
                ("classes", Value::List(m.classes.iter().map(|c| Value::from(c.as_str())).collect())),
                ("trained_at", Value::Int(self.env.clock.now() as i64)),
            ]),
        )?;
        t.commit()?;
        Ok(())
    }

    fn load_model(&self, name: &str) -> Option<Model> {
        self.env.db.read(|v| {
            let id = v.nodes_with_label("GnnModel").into_iter().find(|&id| v.node(id).map(|b| gets(b, "name") == name).unwrap_or(false))?;
            let b = v.node(id)?;
            let vec = |k: &str| match b.props().get(k) {
                Some(Value::Vector(x)) => x.iter().map(|&f| f as f64).collect::<Vec<f64>>(),
                _ => vec![],
            };
            let list_i = |k: &str| match b.props().get(k) {
                Some(Value::List(l)) => l.iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>(),
                _ => vec![],
            };
            let channels: Vec<usize> = list_i("channels").into_iter().map(|c| c as usize).collect();
            let cfg = HilbNetConfig { n: 0, d: geti(b, "d") as usize, channels, order: geti(b, "order") as usize, t_out: geti(b, "t_out") as usize, activation: Activation::Tanh };
            let (conv, readout) = (vec("conv"), vec("readout"));
            if cfg.channels.len() < 2 || conv.len() != cfg.n_conv() || readout.len() != cfg.n_readout() {
                return None;
            }
            let ids = list_i("pairs");
            let tm = vec("tmats");
            let dd = cfg.d * cfg.d;
            if tm.len() != ids.len() / 2 * dd {
                return None;
            }
            let mut pair_t = HashMap::new();
            for (k, ch) in ids.chunks(2).enumerate() {
                pair_t.insert((ch[0] as Id, ch[1] as Id), Mat::from_vec(cfg.d, cfg.d, tm[k * dd..(k + 1) * dd].to_vec()));
            }
            let classes = match b.props().get("classes") {
                Some(Value::List(l)) => l.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
                _ => vec![],
            };
            Some(Model { net: HilbNet { cfg, conv, readout }, pair_t, classes })
        })
    }
}

// ---- losses and metrics -----------------------------------------------------------------------

fn dot(z: &Mat, a: usize, b: usize) -> f64 {
    let c = z.cols;
    (0..c).map(|k| z.data[a * c + k] * z.data[b * c + k]).sum()
}

fn cos(a: &[f64], b: &[f64]) -> f64 {
    let (d, na, nb) = a.iter().zip(b).fold((0.0, 0.0, 0.0), |(d, na, nb), (x, y)| (d + x * y, na + x * x, nb + y * y));
    if na > 0.0 && nb > 0.0 { d / (na.sqrt() * nb.sqrt()) } else { 0.0 }
}

fn argmax(v: &[f64]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
}

fn feature_rows(x: &Mat, n: usize, d: usize) -> Vec<Vec<f64>> {
    (0..n).map(|i| x.data[i * d * x.cols..(i + 1) * d * x.cols].to_vec()).collect()
}

fn sample_negatives(rng: &mut StdRng, n: usize, positives: &HashSet<(usize, usize)>, count: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(count);
    let mut guard = 0;
    while out.len() < count && guard < count * 200 + 1000 && n > 1 {
        guard += 1;
        let (a, b) = (rng.gen_range(0..n), rng.gen_range(0..n));
        if a == b {
            continue;
        }
        if !positives.contains(&(a.min(b), a.max(b))) {
            out.push((a, b));
        }
    }
    out
}

/// Mann-Whitney AUC: probability a positive outscores a negative (ties count half).
fn auc(pos: &[f64], neg: &[f64]) -> f64 {
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut w = 0.0;
    for p in pos {
        for q in neg {
            w += if p > q { 1.0 } else if p == q { 0.5 } else { 0.0 };
        }
    }
    w / (pos.len() * neg.len()) as f64
}

fn masked_mse(pred: &Mat, target: &Mat, mask: &[bool]) -> (f64, Mat) {
    let c = pred.cols;
    let rows = mask.iter().filter(|m| **m).count().max(1) as f64;
    let cnt = rows * c as f64;
    let (mut l, mut d) = (0.0, Mat::zeros(pred.rows, c));
    for i in 0..pred.rows {
        if !mask[i] {
            continue;
        }
        for k in 0..c {
            let diff = pred.data[i * c + k] - target.data[i * c + k];
            l += diff * diff;
            d.data[i * c + k] = 2.0 * diff / cnt;
        }
    }
    (l / cnt, d)
}

/// Logistic link loss: observed facts as positives, 2 resampled non-facts per positive.
fn link_loss(edges: Vec<(usize, usize, f64)>, n: usize, all: HashSet<(usize, usize)>, seed: u64) -> impl FnMut(&Mat) -> (f64, Mat) {
    let mut rng = StdRng::seed_from_u64(seed ^ 0xC33);
    move |z: &Mat| {
        let c = z.cols;
        let mut d = Mat::zeros(z.rows, c);
        let mut loss = 0.0;
        let neg = sample_negatives(&mut rng, n, &all, edges.len() * 2);
        let total = (edges.len() + neg.len()).max(1) as f64;
        let add = |a: usize, b: usize, label: f64, d: &mut Mat, loss: &mut f64| {
            let s = dot(z, a, b);
            let p = sigmoid(s);
            *loss += if label > 0.5 { -(p.max(1e-12)).ln() } else { -((1.0 - p).max(1e-12)).ln() };
            let g = (p - label) / total;
            for k in 0..c {
                d.data[a * c + k] += g * z.data[b * c + k];
                d.data[b * c + k] += g * z.data[a * c + k];
            }
        };
        for &(a, b, _) in &edges {
            add(a, b, 1.0, &mut d, &mut loss);
        }
        for &(a, b) in &neg {
            add(a, b, 0.0, &mut d, &mut loss);
        }
        (loss / total, d)
    }
}
