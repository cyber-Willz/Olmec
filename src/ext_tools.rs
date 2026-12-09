//! v0.3 tools: temporal reasoning, classification, policy administration, trust reports, grounded
//! answers and cluster jobs. Registered by [`crate::tools::builtin`].

use crate::classify::Level;
use crate::error::{invalid, Result};
use crate::hitl::{Args, Risk};
use crate::kernel::{Cap, Kernel};
use crate::kg::Fact;
use crate::temporal::{fmt_duration, parse_constraints, parse_interval, ts_to_iso, Interval};
use crate::tools::{done, req, Ctx, Outcome, Tool};
use crate::trust::Kind;

pub fn ext() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(KgTimeline),
        Box::new(KgAsOf),
        Box::new(KgHistory),
        Box::new(KgAssertTemporal),
        Box::new(KgSupersede),
        Box::new(KgTemporalCheck),
        Box::new(TimeParse),
        Box::new(TimeSolve),
        Box::new(KgClassify),
        Box::new(PolicyList),
        Box::new(PolicyExplain),
        Box::new(PolicySet),
        Box::new(PolicyRemove),
        Box::new(TrustReport),
        Box::new(KgAnswer),
        Box::new(ClusterRun),
        Box::new(ClusterStatus),
    ]
}

fn fmt_fact(f: &Fact) -> String {
    format!("({}) -[{}]-> ({}) conf {:.2}{}", f.subj_name, f.pred, f.obj_name, f.confidence, if f.valid.is_forever() { String::new() } else { format!(" valid {}", f.valid) })
}

fn entity(k: &Kernel, ctx: &Ctx, name: &str) -> Result<nexgraph::Id> {
    // Unknown and not-cleared look identical, so the answer is not an existence oracle.
    match k.kg.find_entity(name).filter(|e| k.kg.entity_level(*e) <= ctx.clearance) {
        Some(e) => Ok(e),
        None => invalid(format!("no entity named '{name}'")),
    }
}

fn now(k: &Kernel) -> i64 {
    k.env.clock.now() as i64
}

struct KgTimeline;
impl Tool for KgTimeline {
    fn name(&self) -> &'static str { "kg_timeline" }
    fn usage(&self) -> &'static str { "kg_timeline(entity)" }
    fn describe(&self) -> &'static str { "chronological start/end of every dated fact about an entity, plus undated facts" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let name = req(a, "entity")?;
        let e = entity(k, ctx, name)?;
        let tl = k.kg.timeline(e);
        let mut out = vec![format!("Timeline of {} (now is {}):", k.kg.entity_name(e), ts_to_iso(now(k)))];
        for ev in tl.events.iter().filter(|x| x.fact.level <= ctx.clearance) {
            out.push(format!("  {}  {:<6} {}", ts_to_iso(ev.at), if ev.begins { "begins" } else { "ends" }, fmt_fact(&ev.fact)));
        }
        let und: Vec<_> = tl.undated.iter().filter(|f| f.level <= ctx.clearance).collect();
        if !und.is_empty() {
            out.push("  undated:".into());
            out.extend(und.iter().take(10).map(|f| format!("    {}", fmt_fact(f))));
        }
        if out.len() == 1 {
            out.push("  (no facts)".into());
        }
        done(out.join("\n"))
    }
}

struct KgAsOf;
impl Tool for KgAsOf {
    fn name(&self) -> &'static str { "kg_as_of" }
    fn usage(&self) -> &'static str { "kg_as_of(entity, when)" }
    fn describe(&self) -> &'static str { "what was true about an entity at a point in time (when: 2020, march 2021, 2021-06-01, last year, now)" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let e = entity(k, ctx, req(a, "entity")?)?;
        let when = req(a, "when")?;
        let t = crate::temporal::parse_instant(when, now(k))?;
        let facts: Vec<_> = k.kg.facts_as_of(e, t).into_iter().filter(|f| f.level <= ctx.clearance).collect();
        let mut out = vec![format!("{} as of {} ({} facts):", k.kg.entity_name(e), ts_to_iso(t), facts.len())];
        out.extend(facts.iter().take(15).map(|f| format!("  {}", fmt_fact(f))));
        done(out.join("\n"))
    }
}

struct KgHistory;
impl Tool for KgHistory {
    fn name(&self) -> &'static str { "kg_history" }
    fn usage(&self) -> &'static str { "kg_history(subject, predicate)" }
    fn describe(&self) -> &'static str { "how the value of (subject, predicate) changed over time, including retracted facts" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let e = entity(k, ctx, req(a, "subject")?)?;
        let hist: Vec<_> = k.kg.history(e, req(a, "predicate")?).into_iter().filter(|f| f.level <= ctx.clearance).collect();
        if hist.is_empty() {
            return done("no such facts");
        }
        done(hist.iter().map(|f| format!("{} [{}]", fmt_fact(f), f.status)).collect::<Vec<_>>().join("\n"))
    }
}

struct KgAssertTemporal;
impl Tool for KgAssertTemporal {
    fn name(&self) -> &'static str { "kg_assert_temporal" }
    fn usage(&self) -> &'static str { "kg_assert_temporal(subject, predicate, object, confidence, valid)" }
    fn describe(&self) -> &'static str { "assert a fact that holds only during `valid` (2018..2021, since 2019, march 2020); disjoint periods do not conflict" }
    fn cap(&self) -> Cap { Cap::KgWrite }
    fn risk(&self, _: &Args) -> Risk { Risk::Medium }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let conf = a.get("confidence").and_then(|c| c.parse().ok()).unwrap_or(0.8);
        let valid = parse_interval(req(a, "valid")?, now(k))?;
        let o = k.kg.assert_fact_valid(req(a, "subject")?, req(a, "predicate")?, req(a, "object")?, conf, &format!("agent:{}", ctx.agent), valid)?;
        if o.status == crate::kg::QUARANTINED {
            let r = k.review_fact(o.edge, ctx.pid, &ctx.agent, if o.conflicts.is_empty() { "low confidence" } else { "contradicts an overlapping active fact" })?;
            return done(format!("fact quarantined pending human review #{}", r.id));
        }
        done(format!("fact {} (confidence {:.2}, valid {})", o.status, o.confidence, o.valid))
    }
}

struct KgSupersede;
impl Tool for KgSupersede {
    fn name(&self) -> &'static str { "kg_supersede" }
    fn usage(&self) -> &'static str { "kg_supersede(subject, predicate, object, at, confidence)" }
    fn describe(&self) -> &'static str { "record that a value changed at a time: closes the previous value there and starts the new one (history, not a conflict)" }
    fn cap(&self) -> Cap { Cap::KgWrite }
    fn risk(&self, _: &Args) -> Risk { Risk::Medium }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let at = crate::temporal::parse_instant(req(a, "at")?, now(k))?;
        let conf = a.get("confidence").and_then(|c| c.parse().ok()).unwrap_or(0.8);
        let (o, closed) = k.kg.supersede(req(a, "subject")?, req(a, "predicate")?, req(a, "object")?, at, conf, &format!("agent:{}", ctx.agent))?;
        done(format!("new fact {} valid {}; closed {} earlier fact(s) at {}", o.status, o.valid, closed.len(), ts_to_iso(at)))
    }
}

struct KgTemporalCheck;
impl Tool for KgTemporalCheck {
    fn name(&self) -> &'static str { "kg_temporal_check" }
    fn usage(&self) -> &'static str { "kg_temporal_check()" }
    fn describe(&self) -> &'static str { "report temporal inconsistencies: overlapping values of a functional predicate, inverted validity intervals" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, _: &Args) -> Result<Outcome> {
        let mut out = Vec::new();
        for (x, y) in k.kg.find_contradictions() {
            if let (Some(fx), Some(fy)) = (k.kg.fact(x), k.kg.fact(y)) {
                if fx.level <= ctx.clearance && fy.level <= ctx.clearance {
                    let how = fx.valid.allen(&fy.valid).name();
                    out.push(format!("overlap ({} {how} the other): {} vs {}", "first", fmt_fact(&fx), fmt_fact(&fy)));
                }
            }
        }
        for e in k.kg.invalid_intervals() {
            out.push(format!("inverted validity on fact #{e}"));
        }
        if out.is_empty() {
            out.push("no temporal inconsistencies".into());
        }
        done(out.join("\n"))
    }
}

struct TimeParse;
impl Tool for TimeParse {
    fn name(&self) -> &'static str { "time_parse" }
    fn usage(&self) -> &'static str { "time_parse(expr)" }
    fn describe(&self) -> &'static str { "resolve a time expression (last quarter, q2 2020, since 2019, between 2018 and 2021) to exact dates" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let iv = parse_interval(req(a, "expr")?, now(k))?;
        let dur = iv.duration().map(|d| format!(" ({})", fmt_duration(d))).unwrap_or_default();
        done(format!("{iv}{dur}  [half-open; now = {}]", ts_to_iso(now(k))))
    }
}

struct TimeSolve;
impl Tool for TimeSolve {
    fn name(&self) -> &'static str { "time_solve" }
    fn usage(&self) -> &'static str { "time_solve(constraints)" }
    fn describe(&self) -> &'static str { "check a schedule: `a -> b : 1d..3d; b -> c : 0..` (bounds on t(b)-t(a)); reports consistency and tightest implied bounds" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let net = parse_constraints(req(a, "constraints")?)?;
        let Some(sol) = net.solve() else { return done("INCONSISTENT: no schedule satisfies all constraints") };
        let pts = sol.points().to_vec();
        let mut out = vec![format!("consistent; {} events", pts.len())];
        for (i, x) in pts.iter().enumerate() {
            for y in pts.iter().skip(i + 1) {
                if let Some((lo, hi)) = sol.bounds(x, y) {
                    let f = |v: Option<i64>| v.map(fmt_duration).unwrap_or_else(|| "unbounded".into());
                    out.push(format!("  {y} - {x} in [{}, {}]", f(lo), f(hi)));
                }
            }
        }
        done(out.join("\n"))
    }
}

struct KgClassify;
impl Tool for KgClassify {
    fn name(&self) -> &'static str { "kg_classify" }
    fn usage(&self) -> &'static str { "kg_classify(entity, level)" }
    fn describe(&self) -> &'static str { "label an entity public|internal|confidential|restricted (facts touching it inherit at least that level)" }
    fn cap(&self) -> Cap { Cap::PolicyAdmin }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let e = entity(k, ctx, req(a, "entity")?)?;
        let l = Level::parse(req(a, "level")?).ok_or_else(|| crate::error::Error::Invalid("level must be public|internal|confidential|restricted".into()))?;
        k.kg.set_classification(e, l)?;
        done(format!("{} is now {l}", k.kg.entity_name(e)))
    }
}

struct PolicyList;
impl Tool for PolicyList {
    fn name(&self) -> &'static str { "policy_list" }
    fn usage(&self) -> &'static str { "policy_list()" }
    fn describe(&self) -> &'static str { "list access-policy rules in force" }
    fn cap(&self) -> Cap { Cap::PolicyRead }
    fn run(&self, k: &Kernel, _: &Ctx, _: &Args) -> Result<Outcome> {
        let mut out: Vec<String> = k.policy.rules().iter().map(|r| format!("{}{}", r.text, if r.enabled { "" } else { "   (disabled)" })).collect();
        out.extend(k.policy.skipped().into_iter().map(|e| format!("SKIPPED (does not parse): {e}")));
        if out.is_empty() {
            out.push("(no rules; default allow)".into());
        }
        done(out.join("\n"))
    }
}

struct PolicyExplain;
impl Tool for PolicyExplain {
    fn name(&self) -> &'static str { "policy_explain" }
    fn usage(&self) -> &'static str { "policy_explain(agent, tool, chain, arg.NAME=value ...)" }
    fn describe(&self) -> &'static str { "dry-run: would this agent's call be allowed, escalated or denied, and by which rules?" }
    fn cap(&self) -> Cap { Cap::PolicyRead }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let args: Args = a.iter().filter_map(|(key, v)| key.strip_prefix("arg.").map(|n| (n.to_string(), v.clone()))).collect();
        done(k.policy_explain(req(a, "agent")?, req(a, "tool")?, &args, a.get("chain").map(|x| x.as_str()))?)
    }
}

struct PolicySet;
impl Tool for PolicySet {
    fn name(&self) -> &'static str { "policy_set" }
    fn usage(&self) -> &'static str { "policy_set(rule)" }
    fn describe(&self) -> &'static str { "add or replace an access-policy rule (validated; requires human approval)" }
    fn cap(&self) -> Cap { Cap::PolicyAdmin }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let r = k.policy.set_rule(req(a, "rule")?, &ctx.agent)?;
        done(format!("rule '{}' stored (priority {})", r.id, r.priority))
    }
}

struct PolicyRemove;
impl Tool for PolicyRemove {
    fn name(&self) -> &'static str { "policy_remove" }
    fn usage(&self) -> &'static str { "policy_remove(id)" }
    fn describe(&self) -> &'static str { "delete an access-policy rule (requires human approval)" }
    fn cap(&self) -> Cap { Cap::PolicyAdmin }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let id = req(a, "id")?;
        done(if k.policy.remove_rule(id)? { format!("rule '{id}' removed") } else { format!("no rule '{id}'") })
    }
}

struct TrustReport;
impl Tool for TrustReport {
    fn name(&self) -> &'static str { "trust_report" }
    fn usage(&self) -> &'static str { "trust_report(kind)" }
    fn describe(&self) -> &'static str { "reputation scores for agent/tool pairs, fact sources or cluster workers (kind: agent_tool|source|node)" }
    fn cap(&self) -> Cap { Cap::PolicyRead }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let kind = a.get("kind").and_then(|x| Kind::parse(x));
        let rows = k.trust.report(kind);
        if rows.is_empty() {
            return done("no reputation recorded yet");
        }
        done(
            rows.iter()
                .map(|r| format!("{:<10} {:<32} score {:.2} (lower bound {:.2}); evidence +{:.1} / -{:.1} over {} outcomes", r.kind.as_str(), r.key, r.score.mean, r.score.lower, r.score.succ, r.score.fail, r.score.obs))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }
}

#[allow(dead_code)]
fn _unused(_: Interval) {}

struct KgAnswer;
impl Tool for KgAnswer {
    fn name(&self) -> &'static str { "kg_answer" }
    fn usage(&self) -> &'static str { "kg_answer(question)" }
    fn describe(&self) -> &'static str { "answer a question from the knowledge graph and memory with citations, a grounding check and a self-consistency score" }
    fn cap(&self) -> Cap { Cap::KgRead }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let ans = k.answer(req(a, "question")?, ctx.clearance, &Default::default())?;
        done(ans.render())
    }
}

struct ClusterRun;
impl Tool for ClusterRun {
    fn name(&self) -> &'static str { "cluster_run" }
    fn usage(&self) -> &'static str { "cluster_run(task, payload, quorum)" }
    fn describe(&self) -> &'static str { "run a pure registered task (echo, sum, embed_batch, ...) on the worker cluster; quorum>1 cross-checks distinct workers. The payload leaves this machine." }
    fn cap(&self) -> Cap { Cap::Cluster }
    fn risk(&self, _: &Args) -> Risk { Risk::Medium }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        use crate::dist::{ClusterClient, JobResult, JobSpec};
        let cl = ClusterClient::from_env().ok_or_else(|| crate::error::Error::Invalid("no cluster configured (set AIOS_CLUSTER_ADDR and AIOS_CLUSTER_KEY)".into()))?;
        let mut spec = JobSpec::new(req(a, "task")?, a.get("payload").map(|s| s.as_str()).unwrap_or(""));
        spec.quorum = a.get("quorum").and_then(|q| q.parse().ok()).unwrap_or(1);
        let ids = cl.submit(&[spec])?;
        match cl.wait(&ids, std::time::Duration::from_secs(60))?.remove(0) {
            JobResult::Done(o) => done(o),
            JobResult::Dead(e) => done(format!("cluster job failed: {e}")),
            JobResult::Unfinished => done("cluster job still running after 60s (not cancelled)"),
        }
    }
}

struct ClusterStatus;
impl Tool for ClusterStatus {
    fn name(&self) -> &'static str { "cluster_status" }
    fn usage(&self) -> &'static str { "cluster_status()" }
    fn describe(&self) -> &'static str { "job counts on the worker cluster" }
    fn cap(&self) -> Cap { Cap::Cluster }
    fn run(&self, _: &Kernel, _: &Ctx, _: &Args) -> Result<Outcome> {
        let cl = crate::dist::ClusterClient::from_env().ok_or_else(|| crate::error::Error::Invalid("no cluster configured".into()))?;
        let s = cl.stats()?;
        done(format!("pending {} | running {} | done {} | dead {}", s.pending, s.running, s.done, s.dead))
    }
}
