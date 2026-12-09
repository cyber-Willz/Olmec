//! Trust and reputation scoring.
//!
//! Every principal whose behaviour can be judged has a **reputation**: a time-decayed Beta posterior over
//! "behaves well", fed by outcomes that humans (or consensus) actually decided:
//!
//! * `agent_tool` — an agent using a tool; a human approving the call is a success, a rejection a heavy
//!   failure, an edit-before-approve a light failure. Replaces the v0.2 "5 approvals and zero rejections,
//!   forever" rule: autonomy is now *earned, can be lost by one rejection, and expires with disuse*.
//! * `source` — where a fact came from (`agent:curator`, `13F 2023-12-31`, ...). Facts from sources with
//!   a poor track record are discounted and so land in human review more often.
//! * `node` — a distributed worker; consensus outcomes feed it (see [`crate::dist`]).
//!
//! [`eigentrust`] / [`PeerTrust`] additionally compute *global* trust from pairwise agreement
//! (Kamvar et al., EigenTrust) anchored on pre-trusted peers, so a crowd of colluding identities that only
//! vouch for each other gets no trust.
//!
//! Scores are *evidence summaries*, not guarantees: new principals start at the prior, and a Beta
//! posterior is only as honest as the outcomes fed into it.

use crate::env::{f, i, s, Env};
use crate::error::Result;
use nexgraph::{props, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock};

/// Serialises read-modify-write updates of reputation nodes (all stores in the process share it).
static UPDATE: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    AgentTool,
    Source,
    Node,
}

impl Kind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Kind::AgentTool => "agent_tool",
            Kind::Source => "source",
            Kind::Node => "node",
        }
    }
    pub fn parse(x: &str) -> Option<Kind> {
        match x {
            "agent_tool" | "agent" => Some(Kind::AgentTool),
            "source" => Some(Kind::Source),
            "node" | "worker" => Some(Kind::Node),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrustConfig {
    /// Evidence halves every `half_life` seconds (trust must be maintained).
    pub half_life: f64,
    /// A rejection counts as this many failures: trust is hard to gain and easy to lose.
    pub fail_weight: f64,
    /// A human rejecting a fact counts this many failures against the source that asserted it.
    pub source_fail_weight: f64,
    /// Width of the conservative lower bound (standard deviations below the posterior mean).
    pub z: f64,
    pub prior_agent: (f64, f64),
    pub prior_source: (f64, f64),
    pub prior_node: (f64, f64),
    /// A source whose posterior mean is at or below this gets the minimum weight.
    pub source_floor: f64,
    pub min_source_weight: f64,
    /// Autonomy needs `lower >= threshold(graduate_after) * autonomy_slack` (slack absorbs tiny decay
    /// between approvals made minutes apart).
    pub autonomy_slack: f64,
}

impl Default for TrustConfig {
    fn default() -> Self {
        TrustConfig {
            half_life: 90.0 * 86_400.0,
            fail_weight: 4.0,
            source_fail_weight: 2.0,
            z: 1.0,
            prior_agent: (1.0, 1.0),
            prior_source: (4.0, 1.0),
            prior_node: (2.0, 1.0),
            source_floor: 0.2,
            min_source_weight: 0.1,
            autonomy_slack: 0.98,
        }
    }
}

impl TrustConfig {
    pub fn prior(&self, k: Kind) -> (f64, f64) {
        match k {
            Kind::AgentTool => self.prior_agent,
            Kind::Source => self.prior_source,
            Kind::Node => self.prior_node,
        }
    }
}

/// Decayed evidence counts (excluding the prior).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Evidence {
    pub succ: f64,
    pub fail: f64,
    /// Time of the last update (seconds).
    pub t: i64,
    /// Raw number of observations ever recorded (not decayed; for reporting).
    pub obs: i64,
}

impl Evidence {
    pub fn decayed(&self, now: i64, half_life: f64) -> Evidence {
        let dt = (now - self.t).max(0) as f64;
        let k = if half_life > 0.0 { 0.5f64.powf(dt / half_life) } else { 1.0 };
        Evidence { succ: self.succ * k, fail: self.fail * k, t: now, obs: self.obs }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// Posterior mean of "behaves well".
    pub mean: f64,
    /// Conservative lower bound (`mean - z * sd`).
    pub lower: f64,
    /// Decayed success / failure mass actually behind the score (excluding the prior).
    pub succ: f64,
    pub fail: f64,
    pub obs: i64,
}

pub fn beta_score(prior: (f64, f64), ev: &Evidence, z: f64) -> Score {
    let (a, b) = (prior.0 + ev.succ, prior.1 + ev.fail);
    let n = a + b;
    let mean = a / n;
    let sd = (a * b / (n * n * (n + 1.0))).sqrt();
    Score { mean, lower: (mean - z * sd).max(0.0), succ: ev.succ, fail: ev.fail, obs: ev.obs }
}

#[derive(Clone, Debug)]
pub struct ReputationRow {
    pub kind: Kind,
    pub key: String,
    pub score: Score,
}

#[derive(Clone)]
pub struct TrustStore {
    env: Env,
    cfg: Arc<RwLock<TrustConfig>>,
}

fn rk(kind: Kind, key: &str) -> String {
    format!("{}:{}", kind.as_str(), key)
}

/// Group sources into families so `13F 2023-12-31` and `13F 2024-03-31` share one reputation.
pub fn source_key(src: &str) -> String {
    let mut words = src.split_whitespace();
    let mut keep: Vec<&str> = words.next().into_iter().collect();
    keep.extend(words.take_while(|w| !w.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false)));
    keep.join(" ").to_lowercase()
}

pub fn agent_tool_key(agent: &str, tool: &str) -> String {
    format!("{agent}/{tool}")
}

impl TrustStore {
    pub fn new(env: Env) -> TrustStore {
        TrustStore { env, cfg: Arc::new(RwLock::new(TrustConfig::default())) }
    }
    pub fn with_config(env: Env, cfg: TrustConfig) -> TrustStore {
        TrustStore { env, cfg: Arc::new(RwLock::new(cfg)) }
    }
    pub fn config(&self) -> TrustConfig {
        self.cfg.read().unwrap().clone()
    }
    pub fn set_config(&self, cfg: TrustConfig) {
        *self.cfg.write().unwrap() = cfg;
    }

    fn node(&self, kind: Kind, key: &str) -> Option<(nexgraph::Id, Evidence)> {
        let k = rk(kind, key);
        self.env.db.read(|v| {
            let id = v.lookup("Reputation", "rk", &Value::from(k.as_str())).first().copied()?;
            let b = v.node(id)?;
            Some((id, Evidence { succ: f(b, "succ"), fail: f(b, "fail"), t: i(b, "t"), obs: i(b, "obs") }))
        })
    }

    pub fn exists(&self, kind: Kind, key: &str) -> bool {
        self.node(kind, key).is_some()
    }

    /// Current score (evidence decayed to now, plus the prior).
    pub fn score(&self, kind: Kind, key: &str) -> Score {
        let cfg = self.config();
        let ev = self.node(kind, key).map(|(_, e)| e).unwrap_or_default();
        beta_score(cfg.prior(kind), &ev.decayed(self.env.clock.now() as i64, cfg.half_life), cfg.z)
    }

    /// Record one outcome. `weight` scales its mass (a rejection passes `fail_weight`).
    pub fn observe(&self, kind: Kind, key: &str, success: bool, weight: f64) -> Result<Score> {
        let _g = UPDATE.lock().unwrap();
        let cfg = self.config();
        let now = self.env.clock.now() as i64;
        let existing = self.node(kind, key);
        let mut ev = existing.map(|(_, e)| e).unwrap_or_default().decayed(now, cfg.half_life);
        if success {
            ev.succ += weight;
        } else {
            ev.fail += weight;
        }
        ev.obs += 1;
        self.write(existing.map(|(id, _)| id), kind, key, &ev)?;
        Ok(beta_score(cfg.prior(kind), &ev, cfg.z))
    }

    /// Import pre-existing counts (v0.2 `:Trust` nodes) once, without decay history.
    pub fn seed(&self, kind: Kind, key: &str, succ: f64, fail: f64) -> Result<()> {
        let _g = UPDATE.lock().unwrap();
        if self.node(kind, key).is_some() {
            return Ok(());
        }
        let ev = Evidence { succ, fail, t: self.env.clock.now() as i64, obs: (succ + fail) as i64 };
        self.write(None, kind, key, &ev)
    }

    fn write(&self, id: Option<nexgraph::Id>, kind: Kind, key: &str, ev: &Evidence) -> Result<()> {
        let mut t = self.env.db.begin();
        let p = props([("succ", Value::Float(ev.succ)), ("fail", Value::Float(ev.fail)), ("t", Value::Int(ev.t)), ("obs", Value::Int(ev.obs))]);
        match id {
            Some(id) => t.set_props(id, p, &[])?,
            None => {
                let mut p = p;
                p.insert("kind".into(), Value::from(kind.as_str()));
                p.insert("key".into(), Value::from(key));
                p.insert("rk".into(), Value::from(rk(kind, key).as_str()));
                t.create_node(&["Reputation"], p)?;
            }
        }
        t.commit()?;
        Ok(())
    }

    /// Lower-bound score an autonomous action must reach: what `graduate_after` clean approvals earn.
    pub fn autonomy_threshold(&self, kind: Kind, graduate_after: i64) -> f64 {
        let cfg = self.config();
        let ev = Evidence { succ: graduate_after.max(0) as f64, fail: 0.0, t: 0, obs: graduate_after };
        beta_score(cfg.prior(kind), &ev, cfg.z).lower * cfg.autonomy_slack
    }

    /// May `agent` run `tool` unattended (Medium risk)? Needs the equivalent of `graduate_after` clean
    /// approvals *after* decay and after weighing rejections.
    pub fn autonomous(&self, agent: &str, tool: &str, graduate_after: i64) -> bool {
        self.score(Kind::AgentTool, &agent_tool_key(agent, tool)).lower >= self.autonomy_threshold(Kind::AgentTool, graduate_after)
    }

    /// Multiplier in `[min_source_weight, 1]` applied to the confidence a source asserts. A source with
    /// no track record (or a good one) is not boosted above its stated confidence: reputation only discounts.
    pub fn source_weight(&self, source: &str) -> f64 {
        let cfg = self.config();
        let key = source_key(source);
        if !self.exists(Kind::Source, &key) {
            return 1.0;
        }
        let mean = self.score(Kind::Source, &key).mean;
        let pm = cfg.prior_source.0 / (cfg.prior_source.0 + cfg.prior_source.1);
        ((mean - cfg.source_floor) / (pm - cfg.source_floor)).clamp(cfg.min_source_weight, 1.0)
    }

    pub fn report(&self, kind: Option<Kind>) -> Vec<ReputationRow> {
        let cfg = self.config();
        let now = self.env.clock.now() as i64;
        let mut rows: Vec<ReputationRow> = self.env.db.read(|v| {
            v.nodes_with_label("Reputation")
                .into_iter()
                .filter_map(|id| v.node(id))
                .filter_map(|b| {
                    let k = Kind::parse(&s(b, "kind"))?;
                    if kind.map(|w| w != k).unwrap_or(false) {
                        return None;
                    }
                    let ev = Evidence { succ: f(b, "succ"), fail: f(b, "fail"), t: i(b, "t"), obs: i(b, "obs") };
                    Some(ReputationRow { kind: k, key: s(b, "key"), score: beta_score(cfg.prior(k), &ev.decayed(now, cfg.half_life), cfg.z) })
                })
                .collect()
        });
        rows.sort_by(|a, b| a.kind.cmp(&b.kind).then(b.score.lower.total_cmp(&a.score.lower)).then(a.key.cmp(&b.key)));
        rows
    }
}

// ---- EigenTrust -------------------------------------------------------------------------------------------

/// Global trust from local trust. `local[i][j] >= 0` is how much `i` trusts `j`; `pre` is the
/// distribution over pre-trusted peers (sums to 1); `alpha` is the weight of the pre-trusted anchor
/// (0.1-0.3 typical). Returns a distribution over peers. Rows with no outgoing trust fall back to `pre`.
pub fn eigentrust(local: &[Vec<f64>], pre: &[f64], alpha: f64, tol: f64, max_iter: usize) -> Vec<f64> {
    let n = local.len();
    if n == 0 {
        return vec![];
    }
    let c: Vec<Vec<f64>> = local
        .iter()
        .map(|row| {
            let s: f64 = row.iter().map(|x| x.max(0.0)).sum();
            if s > 0.0 { row.iter().map(|x| x.max(0.0) / s).collect() } else { pre.to_vec() }
        })
        .collect();
    let mut t = pre.to_vec();
    for _ in 0..max_iter {
        let mut nt = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                nt[j] += (1.0 - alpha) * c[i][j] * t[i];
            }
        }
        for j in 0..n {
            nt[j] += alpha * pre[j];
        }
        let diff: f64 = nt.iter().zip(&t).map(|(a, b)| (a - b).abs()).sum();
        t = nt;
        if diff < tol {
            break;
        }
    }
    t
}

/// Pairwise agreement ledger -> global trust. Record `agree(i, j)` when `i` and `j` returned the same
/// answer to the same question and `disagree(i, j)` when they differed.
#[derive(Clone, Debug, Default)]
pub struct PeerTrust {
    names: Vec<String>,
    idx: HashMap<String, usize>,
    sat: BTreeMap<(usize, usize), f64>,
    unsat: BTreeMap<(usize, usize), f64>,
}

impl PeerTrust {
    pub fn new() -> PeerTrust {
        PeerTrust::default()
    }
    fn id(&mut self, name: &str) -> usize {
        if let Some(&i) = self.idx.get(name) {
            return i;
        }
        self.names.push(name.to_string());
        self.idx.insert(name.to_string(), self.names.len() - 1);
        self.names.len() - 1
    }
    /// Symmetric: both peers learn the other agreed.
    pub fn agree(&mut self, a: &str, b: &str) {
        let (i, j) = (self.id(a), self.id(b));
        *self.sat.entry((i, j)).or_default() += 1.0;
        *self.sat.entry((j, i)).or_default() += 1.0;
    }
    pub fn disagree(&mut self, a: &str, b: &str) {
        let (i, j) = (self.id(a), self.id(b));
        *self.unsat.entry((i, j)).or_default() += 1.0;
        *self.unsat.entry((j, i)).or_default() += 1.0;
    }
    pub fn peers(&self) -> &[String] {
        &self.names
    }
    /// Global trust per peer, anchored on `pretrusted` (peers not yet seen are ignored). With no
    /// pre-trusted anchor the anchor is uniform, which weakens sybil resistance.
    pub fn compute(&self, pretrusted: &[&str]) -> BTreeMap<String, f64> {
        let n = self.names.len();
        if n == 0 {
            return BTreeMap::new();
        }
        let mut local = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    let s = self.sat.get(&(i, j)).copied().unwrap_or(0.0) - self.unsat.get(&(i, j)).copied().unwrap_or(0.0);
                    local[i][j] = s.max(0.0);
                }
            }
        }
        let anchors: Vec<usize> = pretrusted.iter().filter_map(|p| self.idx.get(*p).copied()).collect();
        let mut pre = vec![0.0; n];
        if anchors.is_empty() {
            pre.iter_mut().for_each(|x| *x = 1.0 / n as f64);
        } else {
            anchors.iter().for_each(|&a| pre[a] = 1.0 / anchors.len() as f64);
        }
        let t = eigentrust(&local, &pre, 0.2, 1e-10, 500);
        self.names.iter().cloned().zip(t).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::ManualClock;
    use crate::embed::HashEmbedder;
    use nexgraph::Database;

    fn store() -> (TrustStore, Arc<ManualClock>) {
        let c = Arc::new(ManualClock::new(1_000_000));
        let env = Env::new(Arc::new(Database::in_memory()), Arc::new(HashEmbedder::default()), c.clone()).unwrap();
        (TrustStore::new(env), c)
    }

    #[test]
    fn five_clean_approvals_earn_autonomy_and_one_rejection_revokes_it() {
        let (t, _) = store();
        let key = agent_tool_key("curator", "kg_assert");
        assert!(!t.autonomous("curator", "kg_assert", 5));
        for _ in 0..4 {
            t.observe(Kind::AgentTool, &key, true, 1.0).unwrap();
        }
        assert!(!t.autonomous("curator", "kg_assert", 5), "4 approvals is not enough");
        t.observe(Kind::AgentTool, &key, true, 1.0).unwrap();
        assert!(t.autonomous("curator", "kg_assert", 5));
        t.observe(Kind::AgentTool, &key, false, t.config().fail_weight).unwrap();
        assert!(!t.autonomous("curator", "kg_assert", 5), "a rejection revokes autonomy");
        for _ in 0..30 {
            t.observe(Kind::AgentTool, &key, true, 1.0).unwrap();
        }
        assert!(t.autonomous("curator", "kg_assert", 5), "sustained good behaviour re-earns it");
    }

    #[test]
    fn trust_expires_with_disuse() {
        let (t, c) = store();
        let key = agent_tool_key("a", "x");
        for _ in 0..6 {
            t.observe(Kind::AgentTool, &key, true, 1.0).unwrap();
        }
        assert!(t.autonomous("a", "x", 5));
        c.advance(365 * 86_400);
        assert!(!t.autonomous("a", "x", 5), "a year of silence decays the evidence below the bar");
        let s = t.score(Kind::AgentTool, &key);
        assert!(s.succ < 1.0 && s.obs == 6);
    }

    #[test]
    fn source_weight_only_discounts_and_groups_families() {
        let (t, _) = store();
        assert_eq!(t.source_weight("agent:curator"), 1.0, "unknown source: stated confidence stands");
        for _ in 0..3 {
            t.observe(Kind::Source, &source_key("agent:curator"), false, 1.0).unwrap();
        }
        let w = t.source_weight("agent:curator");
        assert!(w < 0.8 && w >= 0.1, "w = {w}");
        for _ in 0..20 {
            t.observe(Kind::Source, &source_key("good"), true, 1.0).unwrap();
        }
        assert_eq!(t.source_weight("good"), 1.0, "good sources are never boosted past their stated confidence");
        assert_eq!(source_key("13F 2023-12-31"), source_key("13F 2024-03-31"));
        assert_eq!(source_key("agent:curator"), "agent:curator");
    }

    #[test]
    fn reputation_persists_and_reports() {
        let (t, _) = store();
        t.observe(Kind::Node, "w1", true, 1.0).unwrap();
        t.observe(Kind::Node, "w2", false, 1.0).unwrap();
        let rows = t.report(Some(Kind::Node));
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].key, "w1");
        assert!(rows[0].score.lower > rows[1].score.lower);
        assert!(t.report(Some(Kind::Source)).is_empty());
    }

    #[test]
    fn eigentrust_gives_colluding_sybils_almost_no_trust() {
        let mut p = PeerTrust::new();
        let honest = ["h0", "h1", "h2", "h3"];
        for a in 0..honest.len() {
            for b in a + 1..honest.len() {
                for _ in 0..5 {
                    p.agree(honest[a], honest[b]);
                }
            }
        }
        let sybils = ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"];
        for a in 0..sybils.len() {
            for b in a + 1..sybils.len() {
                for _ in 0..50 {
                    p.agree(sybils[a], sybils[b]); // loud mutual vouching
                }
            }
        }
        for s in sybils {
            for h in honest {
                p.disagree(s, h); // but they contradict honest peers when they meet
            }
        }
        let t = p.compute(&["h0"]);
        let honest_mass: f64 = honest.iter().map(|h| t[*h]).sum();
        let sybil_mass: f64 = sybils.iter().map(|s| t[*s]).sum();
        assert!((honest_mass + sybil_mass - 1.0).abs() < 1e-6);
        assert!(honest_mass > 0.99, "honest {honest_mass:.4} vs sybil {sybil_mass:.6}");
        assert!(sybil_mass < 0.01);
        // without an anchor the loud clique dominates: the anchor is what provides the resistance
        let naive = p.compute(&[]);
        let sybil_naive: f64 = sybils.iter().map(|s| naive[*s]).sum();
        assert!(sybil_naive > sybil_mass * 10.0);
    }
}
