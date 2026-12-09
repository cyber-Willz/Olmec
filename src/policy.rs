//! Policy-aware access control.
//!
//! Capabilities ([`crate::kernel::Cap`]) say what an agent is *ever* allowed to do. Policies say what it
//! may do **right now, with these arguments, via this delegation chain, given its track record**. They
//! are evaluated on every tool call, after the capability check and before the human gate, and again at
//! execution time on the arguments a human may have edited.
//!
//! ## Rule language (one rule per line, `#` comments)
//!
//! ```text
//! [id[@priority]:] EFFECT [selector=glob[,glob]]... [if COND [and COND]...] [reason "text"]
//!
//! EFFECT    allow | deny | escalate <low|medium|high|critical> | approvers <n>
//! selector  agent= | tool= | cap= | chain=         (globs: `*` only; comma = any of)
//! COND      arg.NAME <op> VALUE | arg.NAME exists|missing | risk <op> LEVEL | trust <op> N
//!           depth <op> N | clearance <op> LEVEL | chain contains TEXT | hour <op> N
//!           time in HH:MM-HH:MM | weekday in mon-fri | calls <op> N per 1h
//! op        = != < <= > >= contains startswith like in
//! ```
//!
//! Examples:
//!
//! ```text
//! cap_trades@50: deny tool=book_rebalance if arg.max_weight > 0.25 reason "single-name cap is 25%"
//! two_eyes: approvers 2 tool=book_rebalance if risk >= high
//! office_hours: deny tool=kg_retract if not time in 08:00-18:00
//! budget: deny tool=cluster_* if calls >= 50 per 1h reason "hourly job budget"
//! low_trust: escalate high agent=curator tool=kg_assert if trust < 0.4
//! ```
//!
//! ## Semantics
//!
//! * `allow`/`deny` are *terminal*: the highest-priority matching one decides (deny wins ties).
//!   With none matching, the default applies (allow: capabilities already gate).
//! * `escalate` and `approvers` are *obligations*: every matching one applies and they stack (the call's
//!   risk becomes at least the level; the approval needs at least that many distinct people).
//! * Rules are stored in the graph, versioned, audited and changeable only through a gated tool (or
//!   the operator CLI). A malformed rule is rejected when set; a stored rule that no longer parses is
//!   skipped *and reported*, never silently treated as allow-all.
//!
//! ## Data classification
//!
//! Orthogonal to rules: entities/facts/memories carry a [`Level`], agents a clearance, and readers
//! filter ("no read up"). See [`crate::classify`].

use crate::env::{i, s, Env};
use crate::error::{invalid, Result};
use crate::hitl::{Args, Risk};
use crate::kernel::Cap;
use crate::temporal::{parse_duration, DAY};
use crate::classify::Level;
use nexgraph::{props, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, RwLock};

#[derive(Clone, Debug, PartialEq)]
pub enum Effect {
    Allow,
    Deny,
    Escalate(Risk),
    Approvers(usize),
}

#[derive(Clone, Debug, PartialEq)]
enum Lhs {
    Arg(String),
    Risk,
    Trust,
    Depth,
    Clearance,
    Chain,
    Hour,
    Time,
    Weekday,
    Calls(i64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Contains,
    StartsWith,
    Like,
    In,
    Exists,
    Missing,
}

#[derive(Clone, Debug, PartialEq)]
struct Cond {
    not: bool,
    lhs: Lhs,
    op: Op,
    rhs: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    pub id: String,
    pub priority: i32,
    pub effect: Effect,
    selectors: Vec<(String, Vec<String>)>,
    conds: Vec<Cond>,
    pub reason: String,
    pub enabled: bool,
    pub text: String,
}

/// Everything a rule can look at.
pub struct PolicyCtx<'a> {
    pub agent: &'a str,
    pub tool: &'a str,
    pub cap: Cap,
    pub args: &'a Args,
    pub risk: Risk,
    /// Delegation chain, root first: `orchestrator>pm`. A directly started process is just its agent name.
    pub chain: String,
    pub depth: usize,
    /// Lower-bound reputation of (agent, tool).
    pub trust: f64,
    pub clearance: Level,
    pub now: i64,
}

#[derive(Clone, Debug)]
pub struct Verdict {
    pub allow: bool,
    pub reason: String,
    /// The terminal rule that decided (if any).
    pub rule: Option<String>,
    pub risk_floor: Option<Risk>,
    pub min_approvers: usize,
    /// Every rule that matched.
    pub matched: Vec<String>,
}

impl Verdict {
    fn open() -> Verdict {
        Verdict { allow: true, reason: String::new(), rule: None, risk_floor: None, min_approvers: 0, matched: vec![] }
    }
}

// ---- parsing ---------------------------------------------------------------------------------------------

fn tokenize(line: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut in_q = false;
    for c in line.chars() {
        match c {
            '"' => {
                in_q = !in_q;
                quoted = true;
            }
            c if c.is_whitespace() && !in_q => {
                if !cur.is_empty() || quoted {
                    out.push(std::mem::take(&mut cur));
                    quoted = false;
                }
            }
            c => cur.push(c),
        }
    }
    if in_q {
        return invalid(format!("unterminated quote in rule: {line}"));
    }
    if !cur.is_empty() || quoted {
        out.push(cur);
    }
    Ok(out)
}

fn parse_op(t: &str) -> Option<Op> {
    Some(match t {
        "=" | "==" => Op::Eq,
        "!=" => Op::Ne,
        "<" => Op::Lt,
        "<=" => Op::Le,
        ">" => Op::Gt,
        ">=" => Op::Ge,
        "contains" => Op::Contains,
        "startswith" => Op::StartsWith,
        "like" => Op::Like,
        "in" => Op::In,
        "exists" => Op::Exists,
        "missing" => Op::Missing,
        _ => return None,
    })
}

fn parse_risk(x: &str) -> Option<Risk> {
    match x.to_lowercase().as_str() {
        "low" => Some(Risk::Low),
        "medium" => Some(Risk::Medium),
        "high" => Some(Risk::High),
        "critical" => Some(Risk::Critical),
        _ => None,
    }
}

const SELECTOR_KEYS: [&str; 4] = ["agent", "tool", "cap", "chain"];
const WEEKDAYS: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

fn parse_cond(toks: &[String], rule: &str) -> Result<Cond> {
    let bad = |m: &str| crate::error::Error::Invalid(format!("{m} in condition `{}` of rule: {rule}", toks.join(" ")));
    let (not, toks) = if toks.first().map(|t| t == "not").unwrap_or(false) { (true, &toks[1..]) } else { (false, toks) };
    let name = toks.first().ok_or_else(|| bad("empty condition"))?;
    let lhs = match name.as_str() {
        "risk" => Lhs::Risk,
        "trust" => Lhs::Trust,
        "depth" => Lhs::Depth,
        "clearance" => Lhs::Clearance,
        "chain" => Lhs::Chain,
        "hour" => Lhs::Hour,
        "time" => Lhs::Time,
        "weekday" => Lhs::Weekday,
        "calls" => {
            // calls OP N per DUR
            let per = toks.iter().position(|t| t == "per").ok_or_else(|| bad("`calls` needs `per <window>` (e.g. per 1h)"))?;
            let w = parse_duration(toks.get(per + 1).ok_or_else(|| bad("missing window"))?)?;
            if w <= 0 || w > DAY {
                return Err(bad("window must be between 1s and 24h"));
            }
            let op = parse_op(toks.get(1).ok_or_else(|| bad("missing operator"))?).ok_or_else(|| bad("unknown operator"))?;
            let rhs = toks.get(2).ok_or_else(|| bad("missing value"))?.clone();
            rhs.parse::<f64>().map_err(|_| bad("calls compares with a number"))?;
            return Ok(Cond { not, lhs: Lhs::Calls(w), op, rhs });
        }
        n if n.starts_with("arg.") && n.len() > 4 => Lhs::Arg(n[4..].to_string()),
        other => return Err(bad(&format!("unknown condition subject `{other}`"))),
    };
    let op = parse_op(toks.get(1).ok_or_else(|| bad("missing operator"))?).ok_or_else(|| bad("unknown operator"))?;
    let rhs = if matches!(op, Op::Exists | Op::Missing) { String::new() } else { toks.get(2).ok_or_else(|| bad("missing value"))?.clone() };
    if toks.len() > if matches!(op, Op::Exists | Op::Missing) { 2 } else { 3 } {
        return Err(bad("unexpected extra words (quote values that contain spaces)"));
    }
    match &lhs {
        Lhs::Risk if parse_risk(&rhs).is_none() => return Err(bad("risk must be low|medium|high|critical")),
        Lhs::Clearance if Level::parse(&rhs).is_none() => return Err(bad("clearance must be public|internal|confidential|restricted")),
        Lhs::Trust | Lhs::Depth | Lhs::Hour if rhs.parse::<f64>().is_err() => return Err(bad("expected a number")),
        Lhs::Time => {
            let (a, b) = rhs.split_once('-').ok_or_else(|| bad("time range is HH:MM-HH:MM"))?;
            if hhmm(a).is_none() || hhmm(b).is_none() {
                return Err(bad("time range is HH:MM-HH:MM"));
            }
        }
        Lhs::Weekday => {
            for d in rhs.split(['-', ',']) {
                if !WEEKDAYS.contains(&d.to_lowercase().as_str()) {
                    return Err(bad("weekdays are mon..sun (e.g. mon-fri or sat,sun)"));
                }
            }
        }
        _ => {}
    }
    Ok(Cond { not, lhs, op, rhs })
}

fn hhmm(x: &str) -> Option<i64> {
    let (h, m) = x.split_once(':')?;
    let (h, m): (i64, i64) = (h.parse().ok()?, m.parse().ok()?);
    ((0..24).contains(&h) && (0..60).contains(&m)).then_some(h * 60 + m)
}

/// Parse one rule. `default_id` names rules written without an explicit id.
pub fn parse_rule(text: &str, default_id: &str) -> Result<Rule> {
    let text = text.trim();
    let toks = tokenize(text)?;
    if toks.is_empty() {
        return invalid("empty rule");
    }
    let (mut id, mut priority, mut at) = (default_id.to_string(), 0i32, 0usize);
    if let Some(head) = toks[0].strip_suffix(':') {
        let (name, pr) = match head.split_once('@') {
            Some((n, p)) => (n, Some(p)),
            None => (head, None),
        };
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '.') {
            return invalid(format!("bad rule id `{name}` (letters, digits, _ - . only)"));
        }
        id = name.to_string();
        if let Some(p) = pr {
            priority = p.parse().map_err(|_| crate::error::Error::Invalid(format!("bad priority `{p}`")))?;
        }
        at = 1;
    }
    let eff = toks.get(at).ok_or_else(|| crate::error::Error::Invalid(format!("rule has no effect: {text}")))?.to_lowercase();
    at += 1;
    let effect = match eff.as_str() {
        "allow" => Effect::Allow,
        "deny" => Effect::Deny,
        "escalate" => {
            let r = toks.get(at).and_then(|x| parse_risk(x)).ok_or_else(|| crate::error::Error::Invalid(format!("`escalate` needs a risk level: {text}")))?;
            at += 1;
            Effect::Escalate(r)
        }
        "approvers" => {
            let n: usize = toks.get(at).and_then(|x| x.parse().ok()).filter(|n| (1..=5).contains(n)).ok_or_else(|| crate::error::Error::Invalid(format!("`approvers` needs a number 1-5: {text}")))?;
            at += 1;
            Effect::Approvers(n)
        }
        other => return invalid(format!("unknown effect `{other}` (allow|deny|escalate|approvers): {text}")),
    };
    let mut selectors = Vec::new();
    while let Some(t) = toks.get(at) {
        if t == "if" || t == "reason" {
            break;
        }
        let (k, v) = t.split_once('=').ok_or_else(|| crate::error::Error::Invalid(format!("expected selector key=glob, found `{t}` in: {text}")))?;
        if !SELECTOR_KEYS.contains(&k) {
            return invalid(format!("unknown selector `{k}` (agent|tool|cap|chain) in: {text}"));
        }
        selectors.push((k.to_string(), v.split(',').map(|x| x.to_lowercase()).collect()));
        at += 1;
    }
    let mut conds = Vec::new();
    if toks.get(at).map(|t| t == "if").unwrap_or(false) {
        at += 1;
        let end = toks[at..].iter().position(|t| t == "reason").map(|p| at + p).unwrap_or(toks.len());
        let mut cur: Vec<String> = Vec::new();
        for t in &toks[at..end] {
            if t == "and" {
                conds.push(parse_cond(&std::mem::take(&mut cur), text)?);
            } else {
                cur.push(t.clone());
            }
        }
        if cur.is_empty() {
            return invalid(format!("empty condition after `if`/`and` in: {text}"));
        }
        conds.push(parse_cond(&cur, text)?);
        at = end;
    }
    let mut reason = String::new();
    if toks.get(at).map(|t| t == "reason").unwrap_or(false) {
        reason = toks.get(at + 1).cloned().ok_or_else(|| crate::error::Error::Invalid(format!("`reason` needs text: {text}")))?;
        at += 2;
    }
    if at < toks.len() {
        return invalid(format!("unexpected `{}` at the end of: {text}", toks[at]));
    }
    if matches!(effect, Effect::Allow | Effect::Deny) && selectors.is_empty() && conds.is_empty() {
        return invalid(format!("an unconditional `{eff}` of everything needs at least one selector: {text}"));
    }
    Ok(Rule { id, priority, effect, selectors, conds, reason, enabled: true, text: text.to_string() })
}

// ---- evaluation ---------------------------------------------------------------------------------------------

fn glob(pat: &str, s: &str) -> bool {
    let parts: Vec<&str> = pat.split('*').collect();
    if parts.len() == 1 {
        return pat == s;
    }
    let mut pos = 0;
    for (n, p) in parts.iter().enumerate() {
        if p.is_empty() {
            continue;
        }
        if n == 0 {
            if !s.starts_with(p) {
                return false;
            }
            pos = p.len();
        } else if n == parts.len() - 1 {
            return s.len() >= pos + p.len() && s.ends_with(p);
        } else {
            match s[pos..].find(p) {
                Some(f) => pos += f + p.len(),
                None => return false,
            }
        }
    }
    true
}

fn cmp_num(op: Op, a: f64, b: f64) -> bool {
    match op {
        Op::Eq => (a - b).abs() < 1e-12,
        Op::Ne => (a - b).abs() >= 1e-12,
        Op::Lt => a < b,
        Op::Le => a <= b,
        Op::Gt => a > b,
        Op::Ge => a >= b,
        _ => false,
    }
}

fn weekday_set(rhs: &str) -> Vec<usize> {
    let idx = |d: &str| WEEKDAYS.iter().position(|w| *w == d.to_lowercase()).unwrap_or(0);
    let mut out = Vec::new();
    for part in rhs.split(',') {
        if let Some((a, b)) = part.split_once('-') {
            let (mut x, y) = (idx(a), idx(b));
            loop {
                out.push(x);
                if x == y {
                    break;
                }
                x = (x + 1) % 7;
            }
        } else {
            out.push(idx(part));
        }
    }
    out
}

impl Rule {
    fn selects(&self, c: &PolicyCtx) -> bool {
        let cap = format!("{:?}", c.cap).to_lowercase();
        self.selectors.iter().all(|(k, pats)| {
            let val = match k.as_str() {
                "agent" => c.agent.to_lowercase(),
                "tool" => c.tool.to_lowercase(),
                "cap" => cap.clone(),
                _ => c.chain.to_lowercase(),
            };
            pats.iter().any(|p| glob(p, &val))
        })
    }

    fn cond_holds(&self, cd: &Cond, c: &PolicyCtx, calls: &dyn Fn(i64) -> usize) -> bool {
        let r = match &cd.lhs {
            Lhs::Arg(name) => match (c.args.get(name), cd.op) {
                (v, Op::Exists) => v.is_some(),
                (v, Op::Missing) => v.is_none(),
                (None, _) => false,
                (Some(v), op) => match op {
                    Op::Contains => v.to_lowercase().contains(&cd.rhs.to_lowercase()),
                    Op::StartsWith => v.to_lowercase().starts_with(&cd.rhs.to_lowercase()),
                    Op::Like => glob(&cd.rhs.to_lowercase(), &v.to_lowercase()),
                    Op::In => cd.rhs.split(',').any(|x| x.trim().eq_ignore_ascii_case(v.trim())),
                    Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge => match (v.trim().parse::<f64>(), cd.rhs.parse::<f64>()) {
                        (Ok(a), Ok(b)) => cmp_num(op, a, b),
                        _ => match op {
                            Op::Eq => v.eq_ignore_ascii_case(&cd.rhs),
                            Op::Ne => !v.eq_ignore_ascii_case(&cd.rhs),
                            _ => false,
                        },
                    },
                    _ => false,
                },
            },
            Lhs::Risk => cmp_num(cd.op, c.risk as i64 as f64, parse_risk(&cd.rhs).map(|r| r as i64).unwrap_or(0) as f64),
            Lhs::Clearance => cmp_num(cd.op, c.clearance.as_i() as f64, Level::parse(&cd.rhs).map(|l| l.as_i()).unwrap_or(0) as f64),
            Lhs::Trust => cmp_num(cd.op, c.trust, cd.rhs.parse().unwrap_or(0.0)),
            Lhs::Depth => cmp_num(cd.op, c.depth as f64, cd.rhs.parse().unwrap_or(0.0)),
            Lhs::Hour => cmp_num(cd.op, (c.now.rem_euclid(DAY) / 3600) as f64, cd.rhs.parse().unwrap_or(0.0)),
            Lhs::Chain => match cd.op {
                Op::Contains => c.chain.to_lowercase().contains(&cd.rhs.to_lowercase()),
                Op::StartsWith => c.chain.to_lowercase().starts_with(&cd.rhs.to_lowercase()),
                Op::Like => glob(&cd.rhs.to_lowercase(), &c.chain.to_lowercase()),
                Op::Eq => c.chain.eq_ignore_ascii_case(&cd.rhs),
                Op::Ne => !c.chain.eq_ignore_ascii_case(&cd.rhs),
                _ => false,
            },
            Lhs::Time => {
                let (a, b) = cd.rhs.split_once('-').map(|(a, b)| (hhmm(a).unwrap_or(0), hhmm(b).unwrap_or(0))).unwrap_or((0, 0));
                let m = c.now.rem_euclid(DAY) / 60;
                if a <= b { m >= a && m < b } else { m >= a || m < b }
            }
            Lhs::Weekday => weekday_set(&cd.rhs).contains(&(crate::temporal::weekday(c.now) as usize)),
            Lhs::Calls(w) => cmp_num(cd.op, calls(*w) as f64, cd.rhs.parse().unwrap_or(0.0)),
        };
        r != cd.not
    }

    fn matches(&self, c: &PolicyCtx, calls: &dyn Fn(i64) -> usize) -> bool {
        self.enabled && self.selects(c) && self.conds.iter().all(|cd| self.cond_holds(cd, c, calls))
    }
}

/// Combine rules (pure function: easy to test and to explain).
pub fn evaluate_rules(rules: &[Rule], c: &PolicyCtx, calls: &dyn Fn(i64) -> usize, default_allow: bool) -> Verdict {
    let mut v = Verdict::open();
    let mut decider: Option<&Rule> = None;
    for r in rules.iter().filter(|r| r.matches(c, calls)) {
        v.matched.push(r.id.clone());
        match &r.effect {
            Effect::Allow | Effect::Deny => {
                let better = match decider {
                    None => true,
                    Some(d) => r.priority > d.priority || (r.priority == d.priority && r.effect == Effect::Deny && d.effect == Effect::Allow),
                };
                if better {
                    decider = Some(r);
                }
            }
            Effect::Escalate(level) => v.risk_floor = Some(v.risk_floor.map(|x| x.max(*level)).unwrap_or(*level)),
            Effect::Approvers(n) => v.min_approvers = v.min_approvers.max(*n),
        }
    }
    match decider {
        Some(d) => {
            v.allow = d.effect == Effect::Allow;
            v.rule = Some(d.id.clone());
            if !v.allow {
                v.reason = if d.reason.is_empty() { format!("denied by policy rule '{}'", d.id) } else { format!("policy '{}': {}", d.id, d.reason) };
            }
        }
        None => {
            v.allow = default_allow;
            if !default_allow {
                v.reason = "no policy rule allows this (default deny)".into();
            }
        }
    }
    v
}

// ---- engine + store ---------------------------------------------------------------------------------------------

/// Rules installed on a fresh database. Edit or remove them like any other rule.
pub const DEFAULT_RULES: &[&str] = &[
    "no_path_traversal@1000: deny tool=* if arg.path contains \"..\" reason \"path traversal in 'path'\"",
    "privileged_not_delegated@900: deny tool=kg_retract,export_kg,policy_set,policy_remove,kg_classify if chain contains \">\" reason \"privileged actions must be requested by the privileged agent itself, not through a delegation chain\"",
];

pub struct PolicyEngine {
    env: Env,
    rules: RwLock<Vec<Rule>>,
    /// Stored rules that no longer parse (reported by `skipped()`).
    skipped: RwLock<Vec<String>>,
    pub default_allow: bool,
    rate: Mutex<HashMap<(String, String), VecDeque<i64>>>,
}

impl PolicyEngine {
    pub fn new(env: Env) -> Result<PolicyEngine> {
        let e = PolicyEngine { env, rules: RwLock::new(vec![]), skipped: RwLock::new(vec![]), default_allow: true, rate: Mutex::new(HashMap::new()) };
        e.install_defaults()?;
        e.reload();
        Ok(e)
    }

    fn install_defaults(&self) -> Result<()> {
        let done = self.env.db.read(|v| !v.nodes_with_label("PolicyMeta").is_empty());
        if done {
            return Ok(());
        }
        for (n, text) in DEFAULT_RULES.iter().enumerate() {
            self.store(&parse_rule(text, &format!("default{n}"))?, "system")?;
        }
        let mut t = self.env.db.begin();
        t.create_node(&["PolicyMeta"], props([("initialized", Value::Bool(true))]))?;
        t.commit()?;
        Ok(())
    }

    fn store(&self, r: &Rule, author: &str) -> Result<()> {
        let existing = self.env.db.read(|v| v.lookup("PolicyRule", "rid", &Value::from(r.id.as_str())).first().copied());
        let now = self.env.clock.now() as i64;
        let mut t = self.env.db.begin();
        match existing {
            Some(id) => {
                let ver = self.env.db.read(|v| v.node(id).map(|b| i(b, "version")).unwrap_or(0));
                t.set_props(
                    id,
                    props([("text", Value::from(r.text.as_str())), ("priority", Value::Int(r.priority as i64)), ("enabled", Value::Bool(r.enabled)), ("version", Value::Int(ver + 1)), ("author", Value::from(author)), ("updated", Value::Int(now))]),
                    &[],
                )?;
            }
            None => {
                t.create_node(
                    &["PolicyRule"],
                    props([
                        ("rid", Value::from(r.id.as_str())),
                        ("text", Value::from(r.text.as_str())),
                        ("priority", Value::Int(r.priority as i64)),
                        ("enabled", Value::Bool(r.enabled)),
                        ("version", Value::Int(1)),
                        ("author", Value::from(author)),
                        ("updated", Value::Int(now)),
                    ]),
                )?;
            }
        }
        t.commit()?;
        Ok(())
    }

    /// Reload rules from the graph (highest priority first).
    pub fn reload(&self) {
        let (mut rules, mut skipped) = (Vec::new(), Vec::new());
        let rows: Vec<(String, String, i64, bool)> = self.env.db.read(|v| {
            v.nodes_with_label("PolicyRule")
                .into_iter()
                .filter_map(|id| v.node(id))
                .map(|b| (s(b, "rid"), s(b, "text"), i(b, "priority"), !matches!(b.props().get("enabled"), Some(Value::Bool(false)))))
                .collect()
        });
        for (rid, text, prio, enabled) in rows {
            match parse_rule(&text, &rid) {
                Ok(mut r) => {
                    r.id = rid;
                    r.priority = prio as i32;
                    r.enabled = enabled;
                    rules.push(r);
                }
                Err(e) => skipped.push(format!("{rid}: {e}")),
            }
        }
        rules.sort_by(|a, b| b.priority.cmp(&a.priority).then(a.id.cmp(&b.id)));
        *self.rules.write().unwrap() = rules;
        *self.skipped.write().unwrap() = skipped;
    }

    pub fn rules(&self) -> Vec<Rule> {
        self.rules.read().unwrap().clone()
    }

    pub fn skipped(&self) -> Vec<String> {
        self.skipped.read().unwrap().clone()
    }

    /// Validate and store a rule (replacing one with the same id).
    pub fn set_rule(&self, text: &str, author: &str) -> Result<Rule> {
        let n = self.rules.read().unwrap().len();
        let r = parse_rule(text, &format!("rule{}", n + 1))?;
        self.store(&r, author)?;
        self.reload();
        Ok(r)
    }

    pub fn remove_rule(&self, id: &str) -> Result<bool> {
        let node = self.env.db.read(|v| v.lookup("PolicyRule", "rid", &Value::from(id)).first().copied());
        let Some(node) = node else { return Ok(false) };
        let mut t = self.env.db.begin();
        t.delete(node);
        t.commit()?;
        self.reload();
        Ok(true)
    }

    pub fn set_enabled(&self, id: &str, enabled: bool) -> Result<bool> {
        let Some(r) = self.rules().into_iter().find(|r| r.id == id) else { return Ok(false) };
        let mut r2 = r;
        r2.enabled = enabled;
        self.store(&r2, "operator")?;
        self.reload();
        Ok(true)
    }

    fn calls(&self, agent: &str, tool: &str, window: i64, now: i64) -> usize {
        self.rate.lock().unwrap().get(&(agent.to_string(), tool.to_string())).map(|q| q.iter().filter(|t| now - **t < window).count()).unwrap_or(0)
    }

    /// Count one executed call (rate limits). Called by the kernel after a tool really ran.
    pub fn record_exec(&self, agent: &str, tool: &str, now: i64) {
        let mut m = self.rate.lock().unwrap();
        let q = m.entry((agent.to_string(), tool.to_string())).or_default();
        q.push_back(now);
        while q.front().map(|t| now - *t > DAY).unwrap_or(false) {
            q.pop_front();
        }
    }

    /// Rebuild the rate counters from the audit trail so limits survive a restart.
    pub fn seed_from_audit(&self, entries: &[crate::audit::AuditEntry], now: i64) {
        for e in entries.iter().filter(|e| e.event == "exec" && now - e.ts <= DAY) {
            if let Some((tool, _)) = e.detail.split_once(':') {
                self.record_exec(&e.agent, tool.trim(), e.ts);
            }
        }
    }

    pub fn evaluate(&self, c: &PolicyCtx) -> Verdict {
        let calls = |w: i64| self.calls(c.agent, c.tool, w, c.now);
        evaluate_rules(&self.rules.read().unwrap(), c, &calls, self.default_allow)
    }

    /// Human-readable account of what would happen (no side effects).
    pub fn explain(&self, c: &PolicyCtx) -> String {
        let v = self.evaluate(c);
        let mut out = format!(
            "{} {} {:?} (risk {}, chain {}, trust {:.2}, clearance {})\n=> {}",
            c.agent,
            c.tool,
            c.args,
            c.risk.name(),
            c.chain,
            c.trust,
            c.clearance,
            if v.allow { "ALLOWED".to_string() } else { format!("DENIED - {}", v.reason) }
        );
        if let Some(r) = v.risk_floor {
            out += &format!("\n   risk raised to at least {}", r.name());
        }
        if v.min_approvers > 0 {
            out += &format!("\n   needs {} distinct human approver(s)", v.min_approvers);
        }
        out += &format!("\n   matched rules: {}", if v.matched.is_empty() { "(none)".into() } else { v.matched.join(", ") });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx<'a>(agent: &'a str, tool: &'a str, args: &'a Args, risk: Risk) -> PolicyCtx<'a> {
        PolicyCtx { agent, tool, cap: Cap::Trade, args, risk, chain: agent.to_string(), depth: 0, trust: 0.5, clearance: Level::Internal, now: 1_700_000_000 + 10 * 3600 }
    }
    fn a(kv: &[(&str, &str)]) -> Args {
        kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }
    fn ev(rules: &[&str], c: &PolicyCtx) -> Verdict {
        let rs: Vec<Rule> = {
            let mut v: Vec<Rule> = rules.iter().enumerate().map(|(n, t)| parse_rule(t, &format!("r{n}")).unwrap()).collect();
            v.sort_by(|x, y| y.priority.cmp(&x.priority));
            v
        };
        evaluate_rules(&rs, c, &|_| 0, true)
    }

    #[test]
    fn parses_and_rejects_malformed_rules() {
        let r = parse_rule("cap1@50: deny tool=book_rebalance if arg.max_weight > 0.25 and risk >= high reason \"too big\"", "x").unwrap();
        assert_eq!((r.id.as_str(), r.priority, r.reason.as_str()), ("cap1", 50, "too big"));
        assert_eq!(r.conds.len(), 2);
        for bad in ["", "frobnicate tool=x", "deny", "deny tool=x if", "deny tool=x if arg.a ~ 3", "escalate tool=x", "approvers 9 tool=x", "deny tool=x if risk > spicy", "deny colour=red", "deny tool=x if time in 25:00-26:00", "deny tool=x if calls > 5", "deny tool=x reason", "deny tool=x extra", "bad id!: deny tool=x", "deny tool=x if arg.q contains \"open"] {
            assert!(parse_rule(bad, "x").is_err(), "should reject: {bad:?}");
        }
    }

    #[test]
    fn deny_overrides_ties_and_priority_decides_otherwise() {
        let args = a(&[("path", "../etc")]);
        let c = ctx("pm", "export_kg", &args, Risk::High);
        assert!(!ev(&["deny tool=export_kg", "allow tool=export_kg"], &c).allow, "same priority: deny wins");
        assert!(ev(&["x@10: deny tool=export_kg", "y@20: allow tool=export_kg"], &c).allow, "higher priority allow beats lower deny");
        let v = ev(&["g@5: deny tool=* if arg.path contains \"..\" reason \"traversal\""], &c);
        assert!(!v.allow && v.reason.contains("traversal") && v.rule.as_deref() == Some("g"));
        assert!(ev(&["deny tool=other"], &c).allow, "no match: default allow");
    }

    #[test]
    fn argument_conditions_numeric_and_string() {
        let big = a(&[("max_weight", "0.30"), ("dataset", "EDHEC")]);
        let small = a(&[("max_weight", "0.10")]);
        let r = "deny tool=book_rebalance if arg.max_weight > 0.25";
        assert!(!ev(&[r], &ctx("pm", "book_rebalance", &big, Risk::High)).allow);
        assert!(ev(&[r], &ctx("pm", "book_rebalance", &small, Risk::High)).allow);
        assert!(ev(&[r], &ctx("pm", "book_rebalance", &Args::new(), Risk::High)).allow, "missing arg does not match");
        assert!(!ev(&["deny tool=* if arg.dataset in edhec,multi"], &ctx("q", "t", &big, Risk::Low)).allow);
        assert!(!ev(&["deny tool=* if arg.max_weight exists and arg.dataset like ed*"], &ctx("q", "t", &big, Risk::Low)).allow);
        assert!(!ev(&["deny tool=* if arg.nothing missing"], &ctx("q", "t", &big, Risk::Low)).allow);
    }

    #[test]
    fn obligations_stack_and_selectors_filter() {
        let args = Args::new();
        let c = ctx("pm", "book_rebalance", &args, Risk::Medium);
        let v = ev(&["escalate high tool=book_*", "approvers 2 agent=pm", "approvers 3 agent=quant", "escalate critical cap=export"], &c);
        assert!(v.allow);
        assert_eq!(v.risk_floor, Some(Risk::High));
        assert_eq!(v.min_approvers, 2);
        assert_eq!(v.matched.len(), 2);
    }

    #[test]
    fn context_conditions_trust_chain_time_clearance_and_calls() {
        let args = Args::new();
        let mut c = ctx("curator", "kg_assert", &args, Risk::Medium);
        c.trust = 0.2;
        assert_eq!(ev(&["escalate high tool=kg_assert if trust < 0.4"], &c).risk_floor, Some(Risk::High));
        c.trust = 0.9;
        assert_eq!(ev(&["escalate high tool=kg_assert if trust < 0.4"], &c).risk_floor, None);
        c.chain = "orchestrator>curator".into();
        assert!(!ev(&["deny tool=kg_assert if chain contains \">\""], &c).allow);
        assert!(!ev(&["deny chain=orchestrator>* if depth >= 0"], &c).allow);
        // c.now is Wednesday 2023-11-15 08:13 UTC (1.7e9 is Tue 22:13, plus 10h)
        assert!(!ev(&["deny tool=kg_assert if not time in 12:00-18:00"], &c).allow);
        assert!(ev(&["deny tool=kg_assert if not time in 08:00-12:00"], &c).allow);
        assert!(ev(&["deny tool=kg_assert if time in 22:00-06:00"], &c).allow, "windows may wrap midnight");
        assert!(!ev(&["deny tool=kg_assert if weekday in wed"], &c).allow);
        assert!(ev(&["deny tool=kg_assert if weekday in sat-sun"], &c).allow);
        assert!(!ev(&["deny tool=kg_assert if clearance < confidential"], &c).allow);
        let rs = vec![parse_rule("lim: deny tool=kg_assert if calls >= 3 per 1h", "x").unwrap()];
        assert!(evaluate_rules(&rs, &c, &|_| 2, true).allow);
        assert!(!evaluate_rules(&rs, &c, &|_| 3, true).allow);
    }

    #[test]
    fn globbing() {
        assert!(glob("book_*", "book_rebalance") && glob("*", "x") && glob("a*c", "abc") && glob("*nc", "async") && !glob("a*c", "abd") && glob("kg_*_x*", "kg_a_xy"));
        assert!(!glob("book", "book_x"));
    }

    #[test]
    fn default_rules_all_parse() {
        for (n, t) in DEFAULT_RULES.iter().enumerate() {
            parse_rule(t, &format!("d{n}")).unwrap_or_else(|e| panic!("{t}: {e}"));
        }
    }
}
