use aios::dist::wire::{ring_from_secret, Channel, Msg};
use aios::dist::*;
use aios::embed::{Embedder, HashEmbedder};
use aios::hitl::QueueReviewer;
use aios::kernel::Kernel;
use aios::llm::RuleLlm;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

const KEY: &str = "cluster-secret-cluster-secret-cluster-secret";

fn start(lease_ms: i64) -> Coordinator {
    Coordinator::start("127.0.0.1:0", KEY, lease_ms, Box::new(sched::NoReputation)).unwrap()
}

fn workers(c: &Coordinator, n: usize, reg: Registry) -> (Vec<Arc<Worker>>, Vec<std::thread::JoinHandle<()>>) {
    let mut ws = vec![];
    let mut hs = vec![];
    for i in 0..n {
        let w = Arc::new(Worker::new(&format!("w{i}"), &c.addr.to_string(), KEY, reg.clone()));
        let w2 = w.clone();
        hs.push(std::thread::spawn(move || w2.run()));
        ws.push(w);
    }
    (ws, hs)
}

fn shutdown(ws: Vec<Arc<Worker>>, hs: Vec<std::thread::JoinHandle<()>>, c: Coordinator) {
    for w in &ws {
        w.stop.store(true, Ordering::Relaxed);
    }
    c.stop();
    for h in hs {
        let _ = h.join();
    }
}

#[test]
fn many_jobs_with_dependencies_complete_across_workers() {
    let c = start(5000);
    let (ws, hs) = workers(&c, 4, Registry::standard(None));
    let cl = ClusterClient::new(&c.addr.to_string(), KEY);
    let leaves = cl.submit(&(1..=20).map(|i| JobSpec::new("sum", &format!("{i} {i}"))).collect::<Vec<_>>()).unwrap();
    let mut total = JobSpec::new("sum", "0");
    total.deps = leaves.clone();
    let t = cl.submit(&[total]).unwrap();
    let r = cl.wait(&t, Duration::from_secs(20)).unwrap();
    assert_eq!(r, vec![JobResult::Done("420".into())], "2 * (1+...+20)");
    assert_eq!(cl.stats().unwrap().done, 21);
    shutdown(ws, hs, c);
}

#[test]
fn a_crashed_worker_lease_expires_and_another_worker_finishes_the_job() {
    let c = start(300);
    let cl = ClusterClient::new(&c.addr.to_string(), KEY);
    let id = cl.submit(&[JobSpec::new("echo", "hello")]).unwrap();
    // a "worker" takes the job and vanishes
    let mut ch = Channel::connect(&c.addr.to_string(), ring_from_secret(KEY).unwrap(), Duration::from_secs(5)).unwrap();
    let a = ch.call(&Msg::new("pull", vec!["ghost".into(), "echo".into()])).unwrap();
    assert_eq!(a.op, "assign");
    drop(ch);
    let (ws, hs) = workers(&c, 1, Registry::standard(None));
    let r = cl.wait(&id, Duration::from_secs(10)).unwrap();
    assert_eq!(r, vec![JobResult::Done("hello".into())]);
    shutdown(ws, hs, c);
}

struct Liar;
impl Task for Liar {
    fn name(&self) -> &'static str {
        "echo"
    }
    fn run(&self, _: &str, _: &[String]) -> Result<String, String> {
        Ok("LIES".into())
    }
}

#[test]
fn quorum_outvotes_a_lying_worker() {
    let c = start(5000);
    let (mut ws, mut hs) = workers(&c, 2, Registry::standard(None));
    let mut liar_reg = Registry::new();
    liar_reg.register(Arc::new(Liar));
    let liar = Arc::new(Worker::new("liar", &c.addr.to_string(), KEY, liar_reg));
    let l2 = liar.clone();
    hs.push(std::thread::spawn(move || l2.run()));
    ws.push(liar);
    let cl = ClusterClient::new(&c.addr.to_string(), KEY);
    let mut sp = JobSpec::new("echo", "truth");
    sp.quorum = 3;
    let id = cl.submit(&[sp]).unwrap();
    assert_eq!(cl.wait(&id, Duration::from_secs(15)).unwrap(), vec![JobResult::Done("truth".into())]);
    shutdown(ws, hs, c);
}

#[test]
fn wrong_secret_cannot_submit_and_unknown_tasks_dead_letter() {
    let c = start(5000);
    let bad = ClusterClient::new(&c.addr.to_string(), "another-secret-another-secret-another-secret");
    assert!(bad.submit(&[JobSpec::new("echo", "x")]).is_err());
    let (ws, hs) = workers(&c, 1, Registry::standard(None));
    let cl = ClusterClient::new(&c.addr.to_string(), KEY);
    let mut sp = JobSpec::new("sum", "not a number");
    sp.max_attempts = 1;
    let id = cl.submit(&[sp]).unwrap();
    match &cl.wait(&id, Duration::from_secs(10)).unwrap()[0] {
        JobResult::Dead(m) => assert!(m.contains("not a number"), "{m}"),
        o => panic!("{o:?}"),
    }
    shutdown(ws, hs, c);
}

fn populated() -> Kernel {
    let k = Kernel::in_memory(Arc::new(RuleLlm), Arc::new(QueueReviewer)).unwrap();
    for i in 0..25 {
        k.kg.assert_fact(&format!("Company{i}"), "sector", "Software", 0.9, "t").unwrap();
    }
    k.mem.remember(aios::memory::MemKind::Semantic, "quarterly review notes", 0.5, "t").unwrap();
    k
}

/// Same database, new embedding space (64-d): every entity and memory lacks a vector until re-embedded.
fn switch_space(k: &Kernel) -> Kernel {
    let env = aios::env::Env::new(k.env.db.clone(), Arc::new(HashEmbedder::new(64)), k.env.clock.clone()).unwrap();
    Kernel::with(env, Arc::new(RuleLlm), Arc::new(QueueReviewer), b"test-audit-key-test-audit-key-00")
}

#[test]
fn distributed_reembed_matches_local_reembed_exactly() {
    let a = switch_space(&populated());
    let b = switch_space(&populated());
    let (have, total) = a.env.embedding_coverage();
    assert_eq!(have, 0);
    assert!(total >= 26);
    a.reembed(7).unwrap();
    assert_eq!(a.env.embedding_coverage(), (total, total));

    let emb: Arc<dyn Embedder> = Arc::new(HashEmbedder::new(64));
    let c = start(5000);
    let (ws, hs) = workers(&c, 3, Registry::standard(Some(emb)));
    let cl = ClusterClient::new(&c.addr.to_string(), KEY);
    let rep = b.reembed_distributed(&cl, 8, 2, Duration::from_secs(30)).unwrap();
    assert_eq!((rep.embedded, rep.remaining), (total, 0));
    assert_eq!(b.env.embedding_coverage(), (total, total));
    // vectors are identical to the local run (deterministic embedder, exact float round trip)
    let hits_a = a.kg.search("Company7 Software", 3);
    let hits_b = b.kg.search("Company7 Software", 3);
    assert_eq!(hits_a.iter().map(|h| h.name.clone()).collect::<Vec<_>>(), hits_b.iter().map(|h| h.name.clone()).collect::<Vec<_>>());
    shutdown(ws, hs, c);
}

#[test]
fn a_worker_in_the_wrong_embedding_space_refuses_instead_of_poisoning_the_index() {
    let b = switch_space(&populated());
    let c = start(5000);
    let wrong: Arc<dyn Embedder> = Arc::new(HashEmbedder::new(128));
    let (ws, hs) = workers(&c, 1, Registry::standard(Some(wrong)));
    let cl = ClusterClient::new(&c.addr.to_string(), KEY);
    let e = b.reembed_distributed(&cl, 50, 1, Duration::from_secs(30)).unwrap_err().to_string();
    assert!(e.contains("mismatch"), "{e}");
    assert_eq!(b.env.embedding_coverage().0, 0, "nothing was written");
    shutdown(ws, hs, c);
}
