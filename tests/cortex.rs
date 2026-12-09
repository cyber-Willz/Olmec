use aios::classify::Level;
use aios::clock::ManualClock;
use aios::cortex::{self, TriageRequest};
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

fn estate(k: &Kernel) {
    let zones: [(&str, &[&str]); 3] = [("web", &["web-01", "web-02", "web-03", "lb-01"]), ("app", &["app-01", "app-02", "app-03", "queue-01"]), ("data", &["db-01", "db-02", "vault-01", "backup-01"])];
    for (_, m) in zones {
        for (i, a) in m.iter().enumerate() {
            for b in &m[i + 1..] {
                k.kg.assert_fact(a, "connects to", b, 0.9, "t").unwrap();
            }
        }
    }
    for (a, b) in [("lb-01", "jump-01"), ("queue-01", "jump-01"), ("db-01", "jump-01"), ("app-01", "web-01"), ("app-02", "db-01")] {
        k.kg.assert_fact(a, "connects to", b, 0.8, "t").unwrap();
    }
}

fn req(ev: &str) -> TriageRequest {
    TriageRequest { question: "q".into(), events: cortex::parse_events(ev).unwrap(), hops: None, top_k: Some(3) }
}

#[test]
fn triage_ranks_excludes_evidence_and_stores_brief() {
    let k = kernel(Arc::new(QueueReviewer));
    estate(&k);
    let t0 = std::time::Instant::now();
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9:waf; app-02:0.7")).unwrap();
    eprintln!("triage took {:?}", t0.elapsed());
    assert_eq!(t.brief.candidates.len(), 3);
    assert!(t.brief.candidates.iter().all(|c| c.entity != "web-01" && c.entity != "app-02"));
    assert!(cortex::load_brief(&k, t.brief_id, Level::Confidential).is_ok());
    assert!(t.render().contains("Nothing has been done"));
}

#[test]
fn clearance_hides_entities_and_disconnected_evidence_is_refused() {
    let k = kernel(Arc::new(QueueReviewer));
    estate(&k);
    k.kg.set_classification(k.kg.find_entity("vault-01").unwrap(), Level::Restricted).unwrap();
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9")).unwrap();
    assert!(!t.brief.facts().contains("vault-01"));
    assert!(cortex::triage(&k, Level::Confidential, "triager", &req("vault-01:0.9")).is_err());
    k.kg.assert_fact("Acme", "supplies", "Globex", 0.9, "t").unwrap();
    let e = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; Acme:0.5")).unwrap_err().to_string();
    assert!(e.contains("not connected"), "{e}");
}

#[test]
fn decision_needs_human_edit_is_override_and_is_replayed() {
    // reviewer edits the proposed approval into an override by a named human
    let rev = ScriptedReviewer(Box::new(|r| {
        let mut a = r.args.clone();
        a.insert("kind".into(), "override".into());
        a.insert("entity".into(), "vault-01".into());
        Decision::Edit { by: "dana".into(), args: a }
    }));
    let k = kernel(Arc::new(rev));
    estate(&k);
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; app-02:0.7")).unwrap();
    let pid = k.spawn("triager", "t").unwrap();
    let a: Args = [("brief", t.brief_id.to_string()), ("kind", "approve".to_string()), ("entity", t.brief.candidates[0].entity.clone())].into_iter().map(|(x, y)| (x.to_string(), y)).collect();
    let r = k.syscall(pid, "cortex_decide", &a).unwrap();
    assert!(matches!(r, Sys::Ok(_)), "{r:?}");
    let h = cortex::history(&k, Level::Confidential, 5);
    assert_eq!(h.len(), 1);
    assert_eq!((h[0].kind.as_str(), h[0].operator.as_str(), h[0].chosen.as_deref()), ("override", "dana", Some("vault-01")));
    // one decision per brief
    assert!(cortex::decide(&k, Level::Confidential, 0, "x", "cli", t.brief_id, "defer", None, "").is_err());
    // replayed: vault-01 confirmed once, shown on the next brief
    let t2 = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; app-02:0.7")).unwrap();
    assert_eq!(t2.replayed, 1);
}

#[test]
fn agents_without_the_capability_are_denied_and_validation_writes_nothing() {
    let k = kernel(Arc::new(QueueReviewer));
    estate(&k);
    let pid = k.spawn("researcher", "t").unwrap();
    let a: Args = [("events".to_string(), "web-01:0.9".to_string())].into_iter().collect();
    assert!(matches!(k.syscall(pid, "cortex_triage", &a).unwrap(), Sys::Denied(_)));
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9")).unwrap();
    assert!(cortex::decide(&k, Level::Confidential, 0, "x", "cli", t.brief_id, "approve", Some("web-01"), "").is_err());
    assert!(cortex::decide(&k, Level::Confidential, 0, "x", "cli", t.brief_id, "override", Some("web-01"), "").is_err());
    assert!(cortex::history(&k, Level::Confidential, 5).is_empty());
}

#[test]
fn events_parse_and_validate() {
    assert!(cortex::parse_events("a:0.5:note; b:1").is_ok());
    assert!(cortex::parse_events("a:0").is_err() && cortex::parse_events("a").is_err() && cortex::parse_events("").is_err());
}

#[test]
fn triager_agent_runs_a_triage_goal_offline() {
    let k = kernel(Arc::new(QueueReviewer));
    estate(&k);
    let (_, st) = k.run_goal("triager", "triage: web-01:0.9:WAF alert; app-02:0.7:unusual outbound").unwrap();
    match st {
        aios::kernel::RunState::Done(r) => assert!(r.contains("BRIEF #") || r.contains("candidates") || r.contains("CANDIDATES"), "{r}"),
        o => panic!("{o:?}"),
    }
}

#[test]
fn demo_shaped_graph_with_hub_entities() {
    let k = kernel(Arc::new(QueueReviewer));
    estate(&k);
    for m in ["web-01", "web-02", "app-01", "db-01"] {
        k.kg.assert_fact(m, "is a", "server", 0.95, "t").unwrap();
    }
    for (m, z) in [("web-01", "web zone"), ("web-02", "web zone"), ("app-01", "app zone"), ("db-01", "data zone")] {
        k.kg.assert_fact(m, "member of", z, 0.9, "t").unwrap();
    }
    eprintln!("go");
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9:waf; app-02:0.7")).unwrap();
    eprintln!("{}", t.brief.facts());
}

#[test]
fn on_disk_system_clock() {
    let dir = std::env::temp_dir().join(format!("aios_cx_{}", std::process::id()));
    let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
    estate(&k);
    eprintln!("facts done");
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; app-02:0.7")).unwrap();
    eprintln!("ok {}", t.scope_size);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn full_demo_graph() {
    let k = kernel(Arc::new(QueueReviewer));
    let zones: [(&str, &[&str]); 3] = [("web", &["web-01", "web-02", "web-03", "lb-01"]), ("app", &["app-01", "app-02", "app-03", "queue-01"]), ("data", &["db-01", "db-02", "vault-01", "backup-01"])];
    for (z, members) in zones {
        for (i, a) in members.iter().enumerate() {
            k.kg.assert_fact(a, "is a", "server", 0.95, "demo").unwrap();
            k.kg.assert_fact(a, "member of", &format!("{z} zone"), 0.9, "demo").unwrap();
            for b in &members[i + 1..] {
                k.kg.assert_fact(a, "connects to", b, 0.9, "demo").unwrap();
            }
        }
    }
    for (a, b) in [("lb-01", "jump-01"), ("queue-01", "jump-01"), ("db-01", "jump-01"), ("app-01", "web-01"), ("app-02", "db-01")] {
        k.kg.assert_fact(a, "connects to", b, 0.8, "demo").unwrap();
    }
    eprintln!("built");
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; app-02:0.7")).unwrap();
    eprintln!("ok {}", t.scope_size);
}

#[test]
fn train_needs_decisions_then_stores_a_readout_and_marks_staleness() {
    let k = kernel(Arc::new(QueueReviewer));
    estate(&k);
    let e = cortex::train(&k, Level::Confidential, "web-01").unwrap_err().to_string();
    assert!(!e.is_empty(), "training without decisions must fail cleanly");
    let ev = ["web-01", "web-02", "web-03", "app-01", "app-02", "app-03", "db-01", "db-02", "queue-01", "lb-01", "backup-01", "vault-01"];
    for (i, a) in ev.iter().enumerate() {
        let b = ev[(i + 5) % ev.len()];
        let t = cortex::triage(&k, Level::Confidential, "triager", &req(&format!("{a}:0.9; {b}:0.6"))).unwrap();
        // the human consistently blames the jump host, which the machine does not always rank first
        let (kind, ent) = if t.brief.candidates.iter().any(|c| c.entity == "jump-01") { ("approve", "jump-01") } else { ("override", "jump-01") };
        cortex::decide(&k, Level::Confidential, 0, "dana", "cli", t.brief_id, kind, Some(ent), "").unwrap();
    }
    let out = cortex::train(&k, Level::Confidential, "web-01");
    eprintln!("{out:?}");
    assert!(out.unwrap().contains("stored and will be used"));
    // unchanged graph: the learned readout is attached and ranks the human's usual answer first
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; app-02:0.7")).unwrap();
    assert!(t.brief.candidates[0].learned.is_some(), "readout should be attached");
    assert_eq!(t.brief.candidates[0].entity, "jump-01");
    // changing the graph invalidates any stored readout, and triage says so instead of failing
    k.kg.assert_fact("web-01", "connects to", "db-02", 0.5, "t").unwrap();
    let t = cortex::triage(&k, Level::Confidential, "triager", &req("web-01:0.9; app-02:0.7")).unwrap();
    assert!(t.brief.candidates[0].learned.is_none());
    assert!(t.brief.flags.iter().any(|f| f.contains("changed since")), "{:?}", t.brief.flags);
}
