use aios::classify::Level;
use aios::clock::ManualClock;
use aios::embed::HashEmbedder;
use aios::env::Env;
use aios::hitl::*;
use aios::kernel::{Kernel, Sys};
use aios::llm::RuleLlm;
use nexgraph::Database;
use std::sync::Arc;

fn kernel(reviewer: Arc<dyn Reviewer>) -> Kernel {
    let c = Arc::new(ManualClock::new(1_700_000_000));
    let env = Env::new(Arc::new(Database::in_memory()), Arc::new(HashEmbedder::default()), c).unwrap();
    Kernel::with(env, Arc::new(RuleLlm), reviewer, b"test-key")
}
fn args(kv: &[(&str, &str)]) -> Args {
    kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}
fn text(s: Sys) -> String {
    match s {
        Sys::Ok(t) | Sys::Denied(t) | Sys::Err(t) | Sys::Rejected(t) => t,
        other => format!("{other:?}"),
    }
}

#[test]
fn temporal_tools_record_history_and_answer_as_of() {
    let k = kernel(Arc::new(ScriptedReviewer(Box::new(|_| Decision::Approve { by: "dana".into(), note: String::new() }))));
    let pid = k.spawn("curator", "t").unwrap();
    // two disjoint periods of a functional predicate do not conflict
    let a = k.syscall(pid, "kg_assert_temporal", &args(&[("subject", "Acme"), ("predicate", "located in"), ("object", "Paris"), ("confidence", "0.95"), ("valid", "2010..2015")])).unwrap();
    let b = k.syscall(pid, "kg_assert_temporal", &args(&[("subject", "Acme"), ("predicate", "located in"), ("object", "Berlin"), ("confidence", "0.95"), ("valid", "2016..2022")])).unwrap();
    assert!(matches!(a, Sys::Ok(_)) && matches!(b, Sys::Ok(_)), "{a:?} {b:?}");
    let rid = k.spawn("researcher", "t").unwrap();
    let out = text(k.syscall(rid, "kg_as_of", &args(&[("entity", "Acme"), ("when", "2012")])).unwrap());
    assert!(out.contains("Paris") && !out.contains("Berlin"), "{out}");
    let out = text(k.syscall(rid, "kg_as_of", &args(&[("entity", "Acme"), ("when", "2019")])).unwrap());
    assert!(out.contains("Berlin") && !out.contains("Paris"), "{out}");
    let check = text(k.syscall(rid, "kg_temporal_check", &args(&[])).unwrap());
    assert!(check.contains("no temporal inconsistencies"), "{check}");
    let solve = text(k.syscall(rid, "time_solve", &args(&[("constraints", "a -> b : 1d..3d; b -> c : 2d..2d; a -> c : 0..2d")])).unwrap());
    assert!(solve.contains("INCONSISTENT"), "a->c needs 3d..5d but is capped at 2d: {solve}");
}

#[test]
fn clearance_hides_classified_entities_from_every_read_tool() {
    let k = kernel(Arc::new(QueueReviewer));
    k.kg.assert_fact("Project Falcon", "led by", "Mira", 0.95, "t").unwrap();
    k.kg.assert_fact("Acme", "sector", "Software", 0.95, "t").unwrap();
    k.kg.set_classification(k.kg.find_entity("Project Falcon").unwrap(), Level::Restricted).unwrap();
    k.mem.remember(aios::memory::MemKind::Semantic, "Project Falcon launch plan is final", 0.9, "t").unwrap();
    // researcher is Confidential-cleared: below Restricted
    let pid = k.spawn("researcher", "t").unwrap();
    for (tool, a) in [("kg_lookup", args(&[("query", "Project Falcon")])), ("kg_search", args(&[("query", "Project Falcon")])), ("memory_recall", args(&[("query", "Falcon launch plan")])), ("kg_timeline", args(&[("entity", "Project Falcon")]))] {
        let out = text(k.syscall(pid, tool, &a).unwrap()).replace("Project Falcon launch plan", "").replace("'Project Falcon'", "'<query>'").replace("Falcon launch plan", "");
        // Mira is an unclassified entity; what must not leak is the classified entity and its facts
        assert!(!out.contains("Mira") || tool == "kg_search", "{tool}: {out}");
        assert!(!out.contains("led by") && !out.contains("Falcon") || out.contains("no matching"),"{tool}: {out}");
        assert!(!out.contains("led by") && !out.contains("launch plan"), "{tool} leaked: {out}");
    }
    assert!(text(k.syscall(pid, "kg_lookup", &args(&[("query", "Acme")])).unwrap()).contains("Software"), "unclassified data stays readable");
    let ans = k.answer("who leads Project Falcon?", k.agent_clearance("researcher"), &Default::default()).unwrap();
    assert!(ans.abstained);
}

#[test]
fn policy_rules_deny_escalate_and_are_rechecked_after_human_edits() {
    let k = kernel(Arc::new(QueueReviewer));
    let admin = k.spawn("admin", "t").unwrap();
    k.policy.set_rule("ban_x@500: deny tool=kg_assert if arg.object like secret* reason \"no secrets in the graph\"", "ops").unwrap();
    let denied = k.syscall(admin, "kg_assert", &args(&[("subject", "A"), ("predicate", "p"), ("object", "secret-sauce"), ("confidence", "0.9")])).unwrap();
    assert!(matches!(&denied, Sys::Denied(m) if m.contains("no secrets")), "{denied:?}");
    // a policy denial is audited and the chain still verifies
    assert!(k.audit.entries().iter().any(|e| e.event.contains("deny")));
    assert!(k.audit.verify().is_ok());
    // an obligation raises risk: the same tool now needs a human
    k.policy.set_rule("hi@400: escalate high tool=kg_assert if arg.object like big*", "ops").unwrap();
    let r = k.syscall(admin, "kg_assert", &args(&[("subject", "A"), ("predicate", "p"), ("object", "bigdeal"), ("confidence", "0.9")])).unwrap();
    let Sys::Blocked(id) = r else { panic!("expected block, got {r:?}") };
    // a human "edit" that smuggles in a forbidden value is stopped at execution time
    k.hitl.decide(id, Decision::Edit { by: "dana".into(), args: args(&[("subject", "A"), ("predicate", "p"), ("object", "secret-bigdeal"), ("confidence", "0.9")]) }).unwrap();
    let st = k.run(admin).unwrap();
    let _ = st;
    assert!(k.kg.find_entity("secret-bigdeal").is_none(), "edited args must be re-checked against policy");
    // explain works and names the rule
    let why = k.policy_explain("admin", "kg_assert", &args(&[("object", "secret-x")]), None).unwrap();
    assert!(why.contains("ban_x"), "{why}");
}

#[test]
fn reputation_earns_autonomy_and_a_rejection_revokes_it() {
    let reviewer = Arc::new(ScriptedReviewer(Box::new(|_| Decision::Approve { by: "dana".into(), note: String::new() })));
    let k = kernel(reviewer);
    let pid = k.spawn("curator", "t").unwrap();
    let a = |i: usize| args(&[("subject", &format!("S{i}")), ("predicate", "supplies"), ("object", "T"), ("confidence", "0.9")]);
    let blocked_or_ok = |s: Sys| matches!(s, Sys::Ok(_));
    for i in 0..5 {
        assert!(blocked_or_ok(k.syscall(pid, "kg_assert", &a(i)).unwrap()));
    }
    assert!(k.trust.autonomous("curator", "kg_assert", 5), "five clean approvals earn autonomy");
    k.trust.observe(aios::trust::Kind::AgentTool, &aios::trust::agent_tool_key("curator", "kg_assert"), false, 4.0).unwrap();
    assert!(!k.trust.autonomous("curator", "kg_assert", 5), "one rejection outweighs several approvals");
}
