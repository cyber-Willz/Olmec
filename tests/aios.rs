use aios::clock::ManualClock;
use aios::embed::{cosine, Embedder, HashEmbedder};
use aios::env::Env;
use aios::hitl::*;
use aios::kernel::{Kernel, ProcState, RunState, Sys};
use aios::kg::{KnowledgeGraph, ACTIVE, QUARANTINED};
use aios::llm::RuleLlm;
use aios::memory::{LongTermMemory, MemKind};
use nexgraph::Database;
use std::path::PathBuf;
use std::sync::Arc;

fn env_with(clock: Arc<ManualClock>) -> Env {
    Env::new(Arc::new(Database::in_memory()), Arc::new(HashEmbedder::default()), clock).unwrap()
}
fn kernel(reviewer: Arc<dyn Reviewer>) -> (Kernel, Arc<ManualClock>) {
    let c = Arc::new(ManualClock::new(1_000_000));
    (Kernel::with(env_with(c.clone()), Arc::new(RuleLlm), reviewer, b"test-key"), c)
}
fn tmp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("aios_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}
fn args(kv: &[(&str, &str)]) -> Args {
    kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

#[test]
fn embedder_is_deterministic_and_ranks_overlap() {
    let e = HashEmbedder::default();
    assert_eq!(e.embed("solar panel installation"), e.embed("solar panel installation"));
    let q = e.embed("solar panels");
    assert!(cosine(&q, &e.embed("installing solar panel arrays")) > cosine(&q, &e.embed("quarterly tax filing deadline")));
}

#[test]
fn kg_upsert_noisy_or_and_extraction() {
    let c = Arc::new(ManualClock::new(0));
    let kg = KnowledgeGraph::new(env_with(c));
    let a = kg.upsert_entity("Acme Corp", "").unwrap();
    assert_eq!(a, kg.upsert_entity("  acme   corp ", "").unwrap(), "normalised names are one entity");
    let o1 = kg.assert_fact("Acme Corp", "supplies", "Globex", 0.6, "t").unwrap();
    let o2 = kg.assert_fact("Acme Corp", "supplies", "Globex", 0.6, "t2").unwrap();
    assert!(o1.created && !o2.created && o1.edge == o2.edge);
    assert!((o2.confidence - 0.84).abs() < 1e-9, "noisy-or of 0.6,0.6 = 0.84, got {}", o2.confidence);
    let t = kg.extract("Alice works for Acme Corp. Acme Corp is a company. Berlin is the capital of Germany.");
    let set: Vec<(String, String, String)> = t.into_iter().map(|(s, p, o, _)| (s, p, o)).collect();
    assert!(set.contains(&("Alice".into(), "works for".into(), "Acme Corp".into())), "{set:?}");
    assert!(set.contains(&("Acme Corp".into(), "is a".into(), "company".into())), "{set:?}");
    assert!(set.contains(&("Berlin".into(), "capital of".into(), "Germany".into())), "{set:?}");
    kg.ingest("Acme Corp is a company.", "t").unwrap();
    assert_eq!(kg.entity_kind(a), "company", "'is a' labels the entity kind");
}

#[test]
fn contradictions_and_low_confidence_are_quarantined_and_human_approval_supersedes() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    k.kg.assert_fact("Acme", "located in", "Paris", 0.9, "a").unwrap();
    let o = k.kg.assert_fact("Acme", "located in", "Berlin", 0.9, "b").unwrap();
    assert_eq!(o.status, QUARANTINED);
    assert_eq!(o.conflicts.len(), 1);
    let low = k.kg.assert_fact("Acme", "supplies", "Initech", 0.3, "c").unwrap();
    assert_eq!(low.status, QUARANTINED);
    let r = k.review_fact(o.edge, 0, "test", "conflict").unwrap();
    assert_eq!(r.status, PENDING);
    k.decide(r.id, Decision::Approve { by: "dana".into(), note: String::new() }).unwrap();
    assert_eq!(k.kg.fact(o.edge).unwrap().status, ACTIVE);
    assert_eq!(k.kg.fact(o.conflicts[0]).unwrap().status, "rejected", "approving the new fact retracts the old one");
    // retracted facts are not resurrected by fresh automated evidence
    let again = k.kg.assert_fact("Acme", "located in", "Paris", 0.99, "d").unwrap();
    assert_eq!(again.status, "rejected");
}

#[test]
fn memory_recall_reinforce_consolidate_forget() {
    let c = Arc::new(ManualClock::new(1_000_000));
    let env = env_with(c.clone());
    let kg = KnowledgeGraph::new(env.clone());
    let mem = LongTermMemory::new(env, kg.clone());
    kg.upsert_entity("Globex", "company").unwrap();
    mem.remember(MemKind::Episodic, "Globex shipped the solar inverter order late", 0.6, "t").unwrap();
    mem.remember(MemKind::Episodic, "The cafeteria menu changed on Tuesday", 0.3, "t").unwrap();
    let r = mem.recall("solar inverter shipment", 2).unwrap();
    assert!(r[0].text.contains("inverter"));
    let r2 = mem.recall("what happened with Globex", 2).unwrap();
    assert!(r2.iter().any(|m| m.text.contains("Globex")), "entity link retrieves the memory");
    // consolidation
    for t in ["solar inverter order delayed at Globex again", "Globex solar inverter shipment problem escalated", "solar inverter order from Globex arrived damaged"] {
        mem.remember(MemKind::Episodic, t, 0.5, "t").unwrap();
    }
    let sem = mem.consolidate(None).unwrap();
    assert!(!sem.is_empty());
    assert!(mem.stats().semantic >= 1);
    // forgetting: only consolidated, decayed, unimportant episodes go
    c.advance(400 * 86400);
    let n = mem.decay_and_forget().unwrap();
    assert!(n >= 3, "forgot {n}");
    let st = mem.stats();
    assert!(st.semantic >= 1, "semantic memories survive");
    assert!(st.episodic >= 1, "the unconsolidated cafeteria episode is kept");
}

#[test]
fn memory_persists_across_restart() {
    let dir = tmp("persist");
    {
        let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(AutoApproveAll)).unwrap();
        let (_, st) = k.run_goal("curator", "Learn: Alice works for Acme. Acme is a company.").unwrap();
        assert!(matches!(st, RunState::Done(_)), "{st:?}");
    }
    let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
    assert!(k.kg.find_entity("alice").is_some());
    assert_eq!(k.kg.entity_kind(k.kg.find_entity("acme").unwrap()), "company");
    assert!(k.mem.stats().episodic >= 1);
    assert_eq!(k.audit.verify().map(|_| ()), Ok(()));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn capability_denied_and_audited() {
    let (k, _) = kernel(Arc::new(AutoApproveAll));
    let pid = k.spawn("researcher", "x").unwrap();
    match k.syscall(pid, "kg_retract", &args(&[("subject", "a"), ("predicate", "b"), ("object", "c")])).unwrap() {
        Sys::Denied(m) => assert!(m.contains("KgRetract")),
        other => panic!("expected denial, got {other:?}"),
    }
    assert!(k.audit.entries().iter().any(|e| e.event == "deny"));
}

#[test]
fn high_risk_blocks_until_human_approves_then_resumes() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    k.kg.assert_fact("Acme", "supplies", "Globex", 0.9, "t").unwrap();
    let (pid, st) = k.run_goal("admin", "Retract: Acme | supplies | Globex").unwrap();
    let RunState::Blocked(id) = st else { panic!("expected block, got {st:?}") };
    assert_eq!(k.kg.facts_by_status(ACTIVE).len(), 1, "nothing happens before approval");
    assert_eq!(k.proc(pid).unwrap().state, ProcState::Blocked);
    assert_eq!(k.hitl.pending().len(), 1);
    // the same human may not be the only approver of a critical action, but High needs one
    k.decide(id, Decision::Approve { by: "dana".into(), note: "ok".into() }).unwrap();
    let st = k.run(pid).unwrap();
    assert!(matches!(st, RunState::Done(_)), "{st:?}");
    assert_eq!(k.kg.facts_by_status(ACTIVE).len(), 0);
    assert_eq!(k.kg.facts_by_status("rejected").len(), 1);
    assert_eq!(k.audit.verify().map(|_| ()), Ok(()));
}

#[test]
fn rejection_is_reported_and_learned() {
    let (k, _) = kernel(Arc::new(ScriptedReviewer(Box::new(|_| Decision::Reject { by: "dana".into(), reason: "too risky".into() }))));
    k.kg.assert_fact("Acme", "supplies", "Globex", 0.9, "t").unwrap();
    let (_, st) = k.run_goal("admin", "Retract: Acme | supplies | Globex").unwrap();
    let RunState::Done(r) = st else { panic!("{st:?}") };
    assert!(r.contains("could not finish") && r.contains("too risky"), "{r}");
    assert_eq!(k.kg.facts_by_status(ACTIVE).len(), 1);
    let lessons = k.mem.list(Some(MemKind::Procedural));
    assert!(lessons.iter().any(|m| m.text.contains("REJECTED") && m.text.contains("kg_retract")));
}

#[test]
fn edit_before_approve_changes_what_runs() {
    let (k, _) = kernel(Arc::new(ScriptedReviewer(Box::new(|r| {
        let mut a = r.args.clone();
        a.insert("object".into(), "Initech".into());
        Decision::Edit { by: "dana".into(), args: a }
    }))));
    k.kg.assert_fact("Acme", "supplies", "Globex", 0.9, "t").unwrap();
    k.kg.assert_fact("Acme", "supplies", "Initech", 0.9, "t").unwrap();
    k.run_goal("admin", "Retract: Acme | supplies | Globex").unwrap();
    let left: Vec<String> = k.kg.facts_by_status(ACTIVE).into_iter().map(|f| f.obj_name).collect();
    assert_eq!(left, vec!["Globex"], "human-edited args (Initech) were the ones executed");
}

#[test]
fn critical_needs_two_distinct_people() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    let r = k.hitl.file(ApprovalKind::ToolCall, "admin", 1, "export_kg", &args(&[("path", "/tmp/x")]), Risk::Critical, "t").unwrap();
    let r = k.hitl.decide(r.id, Decision::Approve { by: "a".into(), note: String::new() }).unwrap();
    assert_eq!(r.status, PENDING);
    assert!(k.hitl.decide(r.id, Decision::Approve { by: "a".into(), note: String::new() }).is_err());
    let r = k.hitl.decide(r.id, Decision::Approve { by: "b".into(), note: String::new() }).unwrap();
    assert_eq!(r.status, APPROVED);
}

#[test]
fn graduated_autonomy_after_repeated_approvals_but_never_for_high() {
    let (k, _) = kernel(Arc::new(AutoApproveAll));
    let pid = k.spawn("curator", "x").unwrap();
    let a = |i: usize| args(&[("subject", &format!("S{i}")), ("predicate", "supplies"), ("object", "T"), ("confidence", "0.9")]);
    for i in 0..5 {
        assert!(matches!(k.syscall(pid, "kg_assert", &a(i)).unwrap(), Sys::Ok(_)));
    }
    assert_eq!(k.hitl.trust("curator", "kg_assert"), (5, 0));
    k.hitl.set_reviewer(Arc::new(QueueReviewer));
    // trusted now: runs without asking even though the reviewer would defer
    assert!(matches!(k.syscall(pid, "kg_assert", &a(9)).unwrap(), Sys::Ok(_)));
    // a High-risk tool by an admin still blocks
    let apid = k.spawn("admin", "x").unwrap();
    assert!(matches!(k.syscall(apid, "kg_retract", &args(&[("subject", "S1"), ("predicate", "supplies"), ("object", "T")])).unwrap(), Sys::Blocked(_)));
}

#[test]
fn ask_human_blocks_and_answer_is_injected() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    let (pid, st) = k.run_goal("researcher", "Ask human: which quarter should the report cover?").unwrap();
    let RunState::Blocked(id) = st else { panic!("{st:?}") };
    k.decide(id, Decision::Answer { by: "dana".into(), text: "Q3".into() }).unwrap();
    let RunState::Done(r) = k.run(pid).unwrap() else { panic!() };
    assert!(r.contains("HUMAN ANSWER: Q3"), "{r}");
}

#[test]
fn orchestrator_delegates_and_blocked_child_resumes_through_parent() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    // curator's first ingest is Medium risk -> asks a human; the orchestrator waits on its child
    let (pid, st) = k.run_goal("orchestrator", "Learn: Alice works for Acme. Acme is a company.").unwrap();
    assert!(matches!(st, RunState::Blocked(_)), "{st:?}");
    let pend = k.hitl.pending();
    assert_eq!(pend.len(), 1);
    assert_eq!(pend[0].agent, "curator");
    k.decide(pend[0].id, Decision::Approve { by: "dana".into(), note: String::new() }).unwrap();
    let st = k.run(pid).unwrap();
    assert!(matches!(st, RunState::Done(_)), "{st:?}");
    assert!(k.kg.find_entity("alice").is_some());
    assert_eq!(k.ps().iter().filter(|p| p.state == ProcState::Done).count(), 2, "parent and child both finished");
}

#[test]
fn blocked_process_survives_restart() {
    let dir = tmp("restart");
    let (pid, id) = {
        let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
        k.kg.assert_fact("Acme", "supplies", "Globex", 0.9, "t").unwrap();
        let (pid, st) = k.run_goal("admin", "Retract: Acme | supplies | Globex").unwrap();
        let RunState::Blocked(id) = st else { panic!() };
        (pid, id)
    };
    let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
    assert_eq!(k.hitl.pending().len(), 1);
    k.decide(id, Decision::Approve { by: "dana".into(), note: String::new() }).unwrap();
    let all = k.run_all().unwrap();
    assert!(all.iter().any(|(p, s)| *p == pid && matches!(s, RunState::Done(_))));
    assert_eq!(k.kg.facts_by_status(ACTIVE).len(), 0);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn audit_chain_detects_tampering() {
    let (k, _) = kernel(Arc::new(AutoApproveAll));
    k.run_goal("curator", "Learn: Alice works for Acme.").unwrap();
    let n = k.audit.verify().unwrap();
    assert!(n >= 4);
    let node = k.audit.node_of(2).unwrap();
    let mut t = k.env.db.begin();
    t.set_prop(node, "detail", "forged").unwrap();
    t.commit().unwrap();
    assert_eq!(k.audit.verify(), Err(2));
}

// ---- GNN ----------------------------------------------------------------------------------------

/// Three communities (people/companies/cities structure) with role-bearing predicates.
fn build_world(k: &Kernel) {
    let cities = ["Berlin", "Paris", "Madrid", "Rome"];
    for c in &cities {
        k.kg.upsert_entity(c, "city").unwrap();
    }
    for ci in 0..8 {
        let co = format!("Company{ci}");
        k.kg.assert_fact(&co, "is a", "company", 0.9, "w").unwrap();
        k.kg.assert_fact(&co, "located in", cities[ci % 4], 0.9, "w").unwrap();
        for pi in 0..5 {
            let p = format!("Person{ci}x{pi}");
            k.kg.assert_fact(&p, "works for", &co, 0.9, "w").unwrap();
            if !(ci == 1 && pi == 2) && !(ci == 5 && pi == 3) {
                k.kg.assert_fact(&p, "is a", "person", 0.9, "w").unwrap();
            }
        }
    }
}

#[test]
fn gnn_learns_links_and_kinds_better_than_chance_and_survives_restart() {
    let dir = tmp("gnn");
    let (before, kind_before);
    {
        let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
        build_world(&k);
        let r = k.gnn.train_link().unwrap();
        assert!(r.last_loss < r.first_loss, "loss {} -> {}", r.first_loss, r.last_loss);
        let auc = r.holdout_auc.expect("enough facts to hold some out");
        eprintln!("link AUC {auc:.3} vs feature baseline {:.3}", r.baseline_auc.unwrap());
        assert!(auc > 0.6, "held-out AUC {auc}");
        let kr = k.gnn.train_kind().unwrap();
        eprintln!("kind accuracy {:?} vs majority {:?}", kr.holdout_accuracy, kr.majority_baseline);
        let preds = k.gnn.predict_kinds().unwrap();
        // two persons were left unlabelled; the role features should make them persons
        let p = preds.iter().find(|p| p.name == "Person1x2").expect("unlabelled person predicted");
        assert_eq!(p.kind, "person");
        let p2 = preds.iter().find(|p| p.name == "Person5x3").unwrap();
        assert_eq!(p2.kind, "person");
        // GNN output never writes `kind` itself
        assert_eq!(k.kg.entity_kind(k.kg.find_entity("person1x2").unwrap()), "");
        let e = k.kg.find_entity("person0x0").unwrap();
        before = k.gnn.related(e, 3).unwrap().iter().map(|c| (c.name.clone(), c.score)).collect::<Vec<_>>();
        kind_before = preds.iter().map(|p| (p.name.clone(), p.kind.clone())).collect::<Vec<_>>();
        assert!(!k.gnn.edge_scores().unwrap().is_empty());
    }
    let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
    assert!(k.gnn.is_trained() && k.gnn.kind_trained(), "models reload from the database");
    let e = k.kg.find_entity("person0x0").unwrap();
    let after = k.gnn.related(e, 3).unwrap().iter().map(|c| (c.name.clone(), c.score)).collect::<Vec<_>>();
    assert_eq!(before.len(), after.len());
    for (b, a) in before.iter().zip(&after) {
        assert_eq!(b.0, a.0, "same ranking after reload");
        assert!((b.1 - a.1).abs() < 1e-6, "score {} vs {}", b.1, a.1);
    }
    let kinds_after = k.gnn.predict_kinds().unwrap().iter().map(|p| (p.name.clone(), p.kind.clone())).collect::<Vec<_>>();
    assert_eq!(kind_before, kinds_after);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn gnn_proposals_need_a_human_and_only_then_change_the_graph() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    build_world(&k);
    let (_, st) = k.run_goal("analyst", "Train the GNN model on the graph").unwrap();
    assert!(matches!(st, RunState::Done(_)), "{st:?}");
    let props: Vec<_> = k.hitl.pending().into_iter().filter(|r| r.kind == ApprovalKind::Proposal).collect();
    assert!(!props.is_empty());
    assert_eq!(k.kg.entity_kind(k.kg.find_entity("person1x2").unwrap()), "");
    let p = props.iter().find(|r| r.args.get("entity").map(|e| e == "Person1x2").unwrap_or(false)).expect("proposal for the unlabelled person");
    k.decide(p.id, Decision::Approve { by: "dana".into(), note: String::new() }).unwrap();
    assert_eq!(k.kg.entity_kind(k.kg.find_entity("person1x2").unwrap()), "person");
}

#[test]
fn research_question_uses_graph_memory_and_gnn() {
    let (k, _) = kernel(Arc::new(AutoApproveAll));
    k.run_goal("curator", "Learn: Acme Corp supplies Globex. Acme Corp is located in Paris.").unwrap();
    let (_, st) = k.run_goal("researcher", "What does Acme Corp supply?").unwrap();
    let RunState::Done(r) = st else { panic!() };
    assert!(r.contains("supplies") && r.contains("Globex"), "{r}");
    assert!(r.contains("Task by curator"), "answer includes recalled long-term memory: {r}");
}

#[test]
fn consistency_tool_quarantines_and_queues_review() {
    let (k, _) = kernel(Arc::new(QueueReviewer));
    k.kg.assert_fact("Acme", "supplies", "Globex", 0.3, "x").unwrap(); // low confidence -> quarantined
    let pid = k.spawn("analyst", "x").unwrap();
    // analyst's kg_consistency is Low risk, so it runs directly
    let Sys::Ok(o) = k.syscall(pid, "kg_consistency", &Args::new()).unwrap() else { panic!() };
    assert!(o.contains("1 quarantined facts queued"), "{o}");
    assert_eq!(k.hitl.pending().iter().filter(|r| r.kind == ApprovalKind::FactReview).count(), 1);
    // running again does not duplicate the request
    k.syscall(pid, "kg_consistency", &Args::new()).unwrap();
    assert_eq!(k.hitl.pending().iter().filter(|r| r.kind == ApprovalKind::FactReview).count(), 1);
}
