//! Coordinator, worker and client over [`super::wire::Channel`] (std TCP, thread per connection).
//! Sized for tens to low hundreds of workers and thousands of jobs; beyond that, shard coordinators.

use super::sched::{Assignment, JobId, JobSpec, JobState, Reputation, Scheduler, Stats};
use super::tasks::Registry;
use super::wire::{ring_from_secret, Channel, Msg};
use crate::error::{invalid, Error, Result};
use crate::trust::{Kind, TrustStore};
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const IO: Duration = Duration::from_secs(30);

/// Node reputation backed by the kernel's trust store.
pub struct TrustRep(pub TrustStore);
impl Reputation for TrustRep {
    fn usable(&self, node: &str) -> bool {
        let s = self.0.score(Kind::Node, node);
        !(s.obs >= 3 && s.mean < 0.3)
    }
    fn observe(&mut self, node: &str, ok: bool) {
        let _ = self.0.observe(Kind::Node, node, ok, if ok { 1.0 } else { 2.0 });
    }
}

struct Shared {
    sched: Mutex<Scheduler>,
    cv: Condvar,
    stop: AtomicBool,
    t0: Instant,
    secret: String,
}
impl Shared {
    fn now(&self) -> i64 {
        self.t0.elapsed().as_millis() as i64
    }
}

pub struct Coordinator {
    sh: Arc<Shared>,
    pub addr: SocketAddr,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Coordinator {
    pub fn start(bind: &str, secret: &str, lease_ms: i64, rep: Box<dyn Reputation>) -> Result<Coordinator> {
        ring_from_secret(secret)?; // validate length up front
        let l = TcpListener::bind(bind)?;
        l.set_nonblocking(true)?;
        let addr = l.local_addr()?;
        let sh = Arc::new(Shared { sched: Mutex::new(Scheduler::new(lease_ms, rep)), cv: Condvar::new(), stop: AtomicBool::new(false), t0: Instant::now(), secret: secret.to_string() });
        let mut threads = Vec::new();
        let s1 = sh.clone();
        threads.push(std::thread::spawn(move || {
            while !s1.stop.load(Ordering::Relaxed) {
                match l.accept() {
                    Ok((s, _)) => {
                        s.set_nonblocking(false).ok();
                        let s2 = s1.clone();
                        std::thread::spawn(move || {
                            let Ok(ring) = ring_from_secret(&s2.secret) else { return };
                            let Ok(ch) = Channel::accept(s, ring, IO) else { return };
                            serve(&s2, ch);
                        });
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(20)),
                }
            }
        }));
        let s3 = sh.clone();
        threads.push(std::thread::spawn(move || {
            while !s3.stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(100));
                let now = s3.now();
                if s3.sched.lock().unwrap().reap(now) > 0 {
                    s3.cv.notify_all();
                }
            }
        }));
        Ok(Coordinator { sh, addr, threads })
    }

    pub fn stats(&self) -> Stats {
        self.sh.sched.lock().unwrap().stats()
    }

    pub fn stop(mut self) {
        self.sh.stop.store(true, Ordering::Relaxed);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        self.sh.stop.store(true, Ordering::Relaxed);
    }
}

fn num<T: std::str::FromStr>(m: &Msg, i: usize) -> Option<T> {
    m.f.get(i).and_then(|x| x.parse().ok())
}

fn serve(sh: &Arc<Shared>, mut ch: Channel) {
    let mut node = String::from("?");
    while !sh.stop.load(Ordering::Relaxed) {
        let Ok(m) = ch.recv() else { return };
        let reply = match m.op.as_str() {
            "pull" => {
                node = m.f.first().cloned().unwrap_or_default();
                let tasks: Vec<String> = m.f.iter().skip(1).cloned().collect();
                let a = sh.sched.lock().unwrap().assign(&node, &tasks, sh.now());
                match a {
                    Some(a) => {
                        let mut f = vec![a.job.to_string(), a.lease.to_string(), a.lease_ms.to_string(), a.task, a.payload];
                        f.extend(a.inputs);
                        Msg::new("assign", f)
                    }
                    None => Msg::new("idle", vec![]),
                }
            }
            "beat" => {
                let ok = match (num::<u64>(&m, 0), num::<u64>(&m, 1), m.f.get(2)) {
                    (Some(j), Some(l), Some(n)) => sh.sched.lock().unwrap().heartbeat(j, l, n, sh.now()),
                    _ => false,
                };
                Msg::new(if ok { "ack" } else { "cancel" }, vec![])
            }
            "done" => {
                let (j, l) = (num::<u64>(&m, 0), num::<u64>(&m, 1));
                let ok = match (j, l, m.f.get(2), m.f.get(3), m.f.get(4)) {
                    (Some(j), Some(l), Some(n), Some(flag), Some(out)) => {
                        let r = if flag == "1" { Ok(out.clone()) } else { Err(out.clone()) };
                        let ok = sh.sched.lock().unwrap().complete(j, l, n, r, sh.now());
                        sh.cv.notify_all();
                        ok
                    }
                    _ => false,
                };
                Msg::new(if ok { "ack" } else { "stale" }, vec![])
            }
            "submit" => {
                // fields: groups of 6: task, payload, deps csv, quorum, priority, max_attempts
                let mut ids = Vec::new();
                let mut err = None;
                {
                    let mut s = sh.sched.lock().unwrap();
                    for g in m.f.chunks(6) {
                        if g.len() < 6 {
                            err = Some("malformed submit".to_string());
                            break;
                        }
                        let mut sp = JobSpec::new(&g[0], &g[1]);
                        sp.deps = g[2].split(',').filter(|x| !x.is_empty()).filter_map(|x| x.parse().ok()).collect();
                        sp.quorum = g[3].parse().unwrap_or(1);
                        sp.priority = g[4].parse().unwrap_or(0);
                        sp.max_attempts = g[5].parse().unwrap_or(3);
                        match s.submit(sp) {
                            Ok(id) => ids.push(id.to_string()),
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                }
                match err {
                    Some(e) => Msg::new("error", vec![e]),
                    None => Msg::new("ids", ids),
                }
            }
            "wait" => {
                let timeout = num::<u64>(&m, 0).unwrap_or(0);
                let ids: Vec<JobId> = m.f.iter().skip(1).filter_map(|x| x.parse().ok()).collect();
                let deadline = Instant::now() + Duration::from_millis(timeout);
                let mut g = sh.sched.lock().unwrap();
                loop {
                    let all = ids.iter().all(|i| g.state(*i).map(|s| s.is_terminal()).unwrap_or(true));
                    let left = deadline.saturating_duration_since(Instant::now());
                    if all || left.is_zero() || sh.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    g = sh.cv.wait_timeout(g, left.min(Duration::from_millis(200))).unwrap().0;
                }
                let mut f = Vec::new();
                for i in &ids {
                    match g.state(*i) {
                        Some(JobState::Done(o)) => f.extend(["done".to_string(), o]),
                        Some(JobState::Dead(e)) => f.extend(["dead".to_string(), e]),
                        Some(JobState::Pending) => f.extend(["pending".to_string(), String::new()]),
                        Some(JobState::Running) => f.extend(["running".to_string(), String::new()]),
                        None => f.extend(["unknown".to_string(), String::new()]),
                    }
                }
                Msg::new("results", f)
            }
            "stats" => {
                let s = sh.sched.lock().unwrap().stats();
                Msg::new("stats", vec![s.pending.to_string(), s.running.to_string(), s.done.to_string(), s.dead.to_string()])
            }
            _ => Msg::new("error", vec!["unknown op".into()]),
        };
        if ch.send(&reply).is_err() {
            return;
        }
    }
}

// ---- worker --------------------------------------------------------------------------------------

pub struct Worker {
    pub node: String,
    pub addr: String,
    pub secret: String,
    pub tasks: Registry,
    pub stop: Arc<AtomicBool>,
}

impl Worker {
    pub fn new(node: &str, addr: &str, secret: &str, tasks: Registry) -> Worker {
        Worker { node: node.into(), addr: addr.into(), secret: secret.into(), tasks, stop: Arc::new(AtomicBool::new(false)) }
    }

    /// Run until `stop` is set. Reconnects with backoff when the coordinator is unreachable.
    pub fn run(&self) {
        let mut backoff = 100u64;
        while !self.stop.load(Ordering::Relaxed) {
            let Ok(ring) = ring_from_secret(&self.secret) else { return };
            let mut ch = match Channel::connect(&self.addr, ring, IO) {
                Ok(c) => {
                    backoff = 100;
                    c
                }
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(backoff));
                    backoff = (backoff * 2).min(5000);
                    continue;
                }
            };
            while !self.stop.load(Ordering::Relaxed) {
                let mut f = vec![self.node.clone()];
                f.extend(self.tasks.names());
                match ch.call(&Msg::new("pull", f)) {
                    Ok(m) if m.op == "assign" && m.f.len() >= 5 => self.execute(&mut ch, &m),
                    Ok(_) => std::thread::sleep(Duration::from_millis(30)),
                    Err(_) => break,
                }
            }
        }
    }

    fn execute(&self, ch: &mut Channel, m: &Msg) {
        let (job, lease, lease_ms) = (m.f[0].clone(), m.f[1].clone(), m.f[2].parse::<u64>().unwrap_or(30_000));
        let (task, payload, inputs) = (m.f[3].clone(), m.f[4].clone(), m.f[5..].to_vec());
        let done = Arc::new(AtomicBool::new(false));
        let hb = {
            let (done, addr, secret, node, job, lease) = (done.clone(), self.addr.clone(), self.secret.clone(), self.node.clone(), job.clone(), lease.clone());
            std::thread::spawn(move || {
                let Ok(ring) = ring_from_secret(&secret) else { return };
                let Ok(mut c) = Channel::connect(&addr, ring, IO) else { return };
                let every = Duration::from_millis((lease_ms / 3).max(20));
                let mut waited = Duration::ZERO;
                while !done.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(10));
                    waited += Duration::from_millis(10);
                    if waited >= every {
                        waited = Duration::ZERO;
                        if c.call(&Msg::new("beat", vec![job.clone(), lease.clone(), node.clone()])).is_err() {
                            return;
                        }
                    }
                }
            })
        };
        let r = self.tasks.run(&task, &payload, &inputs);
        done.store(true, Ordering::Relaxed);
        let _ = hb.join();
        let (flag, out) = match r {
            Ok(o) => ("1", o),
            Err(e) => ("0", e),
        };
        let _ = ch.call(&Msg::new("done", vec![job, lease, self.node.clone(), flag.into(), out]));
    }
}

// ---- client --------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ClusterClient {
    pub addr: String,
    pub secret: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum JobResult {
    Done(String),
    Dead(String),
    /// Still pending/running when the wait timed out.
    Unfinished,
}

impl ClusterClient {
    pub fn new(addr: &str, secret: &str) -> ClusterClient {
        ClusterClient { addr: addr.into(), secret: secret.into() }
    }
    /// `AIOS_CLUSTER_ADDR` + `AIOS_CLUSTER_KEY`.
    pub fn from_env() -> Option<ClusterClient> {
        Some(ClusterClient::new(&std::env::var("AIOS_CLUSTER_ADDR").ok()?, &std::env::var("AIOS_CLUSTER_KEY").ok()?))
    }
    fn chan(&self, timeout: Duration) -> Result<Channel> {
        Channel::connect(&self.addr, ring_from_secret(&self.secret)?, timeout)
    }
    pub fn submit(&self, jobs: &[JobSpec]) -> Result<Vec<JobId>> {
        let mut f = Vec::new();
        for j in jobs {
            f.extend([j.task.clone(), j.payload.clone(), j.deps.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","), j.quorum.to_string(), j.priority.to_string(), j.max_attempts.to_string()]);
        }
        let r = self.chan(IO)?.call(&Msg::new("submit", f))?;
        match r.op.as_str() {
            "ids" => Ok(r.f.iter().filter_map(|x| x.parse().ok()).collect()),
            _ => invalid(format!("cluster refused submit: {}", r.f.first().cloned().unwrap_or_default())),
        }
    }
    pub fn wait(&self, ids: &[JobId], timeout: Duration) -> Result<Vec<JobResult>> {
        let mut f = vec![timeout.as_millis().to_string()];
        f.extend(ids.iter().map(|i| i.to_string()));
        let mut ch = self.chan(timeout + Duration::from_secs(10))?;
        let r = ch.call(&Msg::new("wait", f))?;
        if r.op != "results" || r.f.len() != ids.len() * 2 {
            return Err(Error::Invalid("malformed wait reply".into()));
        }
        Ok(r.f.chunks(2).map(|c| match c[0].as_str() {
            "done" => JobResult::Done(c[1].clone()),
            "dead" | "unknown" => JobResult::Dead(if c[0] == "unknown" { "unknown job".into() } else { c[1].clone() }),
            _ => JobResult::Unfinished,
        }).collect())
    }
    pub fn stats(&self) -> Result<Stats> {
        let r = self.chan(IO)?.call(&Msg::new("stats", vec![]))?;
        let n = |i: usize| r.f.get(i).and_then(|x| x.parse().ok()).unwrap_or(0);
        Ok(Stats { pending: n(0), running: n(1), done: n(2), dead: n(3) })
    }
}

#[allow(dead_code)]
fn _assert(_: Assignment) {}
