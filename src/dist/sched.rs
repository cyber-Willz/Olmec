//! The job scheduler: a pure, clock-injected state machine (no threads, no sockets) so every rule is unit-tested.
//!
//! * **Leases**: a worker holds a replica for `lease_ms`; heartbeats extend it; an expired lease frees the slot
//!   and counts a failure against the job and the node.
//! * **Retries / dead letters**: more than `max_attempts` failures kill the job (`Dead`) with the last error;
//!   jobs that depend on a dead job die too, with a reason.
//! * **Dependencies**: a job becomes runnable when all its dependencies are `Done`; their outputs are passed in.
//! * **Quorum**: `quorum = q` runs q replicas on q *distinct* nodes; the job succeeds when `q/2 + 1` outputs agree.
//!   Nodes in the minority are marked as failures in their reputation; disagreement with no majority retries.
//! * **Reputation**: nodes whose reputation has collapsed receive no work.
//!
//! State is in memory: a coordinator restart loses queued jobs (clients resubmit). Task execution must be
//! idempotent because a lease can expire while a slow worker is still running (its late result is rejected).

use std::collections::{BTreeMap, BTreeSet};

pub type JobId = u64;

#[derive(Clone, Debug)]
pub struct JobSpec {
    pub task: String,
    pub payload: String,
    pub deps: Vec<JobId>,
    pub quorum: usize,
    pub max_attempts: u32,
    pub priority: i32,
}

impl JobSpec {
    pub fn new(task: &str, payload: &str) -> JobSpec {
        JobSpec { task: task.into(), payload: payload.into(), deps: vec![], quorum: 1, max_attempts: 3, priority: 0 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum JobState {
    Pending,
    Running,
    Done(String),
    Dead(String),
}

impl JobState {
    pub fn is_terminal(&self) -> bool {
        matches!(self, JobState::Done(_) | JobState::Dead(_))
    }
}

/// Reputation hook (backed by `TrustStore` in the coordinator; a stub in tests).
pub trait Reputation: Send {
    fn usable(&self, node: &str) -> bool;
    fn observe(&mut self, node: &str, ok: bool);
}

pub struct NoReputation;
impl Reputation for NoReputation {
    fn usable(&self, _: &str) -> bool {
        true
    }
    fn observe(&mut self, _: &str, _: bool) {}
}

#[derive(Clone, Debug)]
enum Slot {
    Open,
    Leased { node: String, lease: u64, until: i64 },
    Finished { node: String, output: String },
}

struct Job {
    spec: JobSpec,
    slots: Vec<Slot>,
    failures: u32,
    last_error: String,
    state: JobState,
}

#[derive(Clone, Debug)]
pub struct Assignment {
    pub job: JobId,
    pub lease: u64,
    pub task: String,
    pub payload: String,
    pub inputs: Vec<String>,
    pub lease_ms: i64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub pending: usize,
    pub running: usize,
    pub done: usize,
    pub dead: usize,
}

pub struct Scheduler {
    jobs: BTreeMap<JobId, Job>,
    live: BTreeSet<JobId>,
    next_job: JobId,
    next_lease: u64,
    pub lease_ms: i64,
    rep: Box<dyn Reputation>,
}

impl Scheduler {
    pub fn new(lease_ms: i64, rep: Box<dyn Reputation>) -> Scheduler {
        Scheduler { jobs: BTreeMap::new(), live: BTreeSet::new(), next_job: 1, next_lease: 1, lease_ms, rep }
    }

    pub fn submit(&mut self, spec: JobSpec) -> Result<JobId, String> {
        if spec.quorum == 0 || spec.quorum > 15 {
            return Err("quorum must be 1..=15".into());
        }
        if let Some(d) = spec.deps.iter().find(|d| !self.jobs.contains_key(d)) {
            return Err(format!("unknown dependency {d}")); // ids are issued in order, so cycles are impossible
        }
        let id = self.next_job;
        self.next_job += 1;
        let q = spec.quorum;
        self.jobs.insert(id, Job { spec, slots: vec![Slot::Open; q], failures: 0, last_error: String::new(), state: JobState::Pending });
        self.live.insert(id);
        self.propagate();
        Ok(id)
    }

    pub fn state(&self, id: JobId) -> Option<JobState> {
        self.jobs.get(&id).map(|j| j.state.clone())
    }

    pub fn stats(&self) -> Stats {
        let mut s = Stats::default();
        for j in self.jobs.values() {
            match j.state {
                JobState::Pending => s.pending += 1,
                JobState::Running => s.running += 1,
                JobState::Done(_) => s.done += 1,
                JobState::Dead(_) => s.dead += 1,
            }
        }
        s
    }

    fn deps_done(&self, j: &Job) -> bool {
        j.spec.deps.iter().all(|d| matches!(self.jobs.get(d).map(|x| &x.state), Some(JobState::Done(_))))
    }

    pub fn assign(&mut self, node: &str, supported: &[String], now: i64) -> Option<Assignment> {
        if !self.rep.usable(node) {
            return None;
        }
        let mut best: Option<(i32, JobId)> = None;
        for id in &self.live {
            let j = &self.jobs[id];
            if j.state.is_terminal() || !supported.iter().any(|t| *t == j.spec.task) || !self.deps_done(j) {
                continue;
            }
            let has_open = j.slots.iter().any(|s| matches!(s, Slot::Open));
            let holds = j.slots.iter().any(|s| matches!(s, Slot::Leased { node: n, .. } | Slot::Finished { node: n, .. } if n == node));
            if !has_open || holds {
                continue;
            }
            if best.map(|(p, _)| j.spec.priority > p).unwrap_or(true) {
                best = Some((j.spec.priority, *id));
            }
        }
        let (_, id) = best?;
        let lease = self.next_lease;
        self.next_lease += 1;
        let inputs: Vec<String> = self.jobs[&id].spec.deps.iter().filter_map(|d| if let Some(JobState::Done(o)) = self.jobs.get(d).map(|x| x.state.clone()) { Some(o) } else { None }).collect();
        let j = self.jobs.get_mut(&id).unwrap();
        let slot = j.slots.iter_mut().find(|s| matches!(s, Slot::Open)).unwrap();
        *slot = Slot::Leased { node: node.to_string(), lease, until: now + self.lease_ms };
        j.state = JobState::Running;
        Some(Assignment { job: id, lease, task: j.spec.task.clone(), payload: j.spec.payload.clone(), inputs, lease_ms: self.lease_ms })
    }

    /// Extend a lease. `false` means the lease is gone (expired and reassigned): the worker should stop.
    pub fn heartbeat(&mut self, job: JobId, lease: u64, node: &str, now: i64) -> bool {
        let ms = self.lease_ms;
        let Some(j) = self.jobs.get_mut(&job) else { return false };
        for s in j.slots.iter_mut() {
            if let Slot::Leased { node: n, lease: l, until } = s {
                if *l == lease && n == node {
                    *until = now + ms;
                    return true;
                }
            }
        }
        false
    }

    /// Record a worker's result. Returns `false` (and ignores it) if the lease is no longer valid.
    pub fn complete(&mut self, job: JobId, lease: u64, node: &str, result: Result<String, String>, _now: i64) -> bool {
        let Some(j) = self.jobs.get_mut(&job) else { return false };
        let Some(idx) = j.slots.iter().position(|s| matches!(s, Slot::Leased { node: n, lease: l, .. } if *l == lease && n == node)) else { return false };
        match result {
            Ok(output) => {
                j.slots[idx] = Slot::Finished { node: node.to_string(), output };
                self.resolve(job);
            }
            Err(e) => {
                j.slots[idx] = Slot::Open;
                self.fail_one(job, node, e);
            }
        }
        self.propagate();
        true
    }

    fn fail_one(&mut self, job: JobId, node: &str, err: String) {
        self.rep.observe(node, false);
        let j = self.jobs.get_mut(&job).unwrap();
        j.failures += 1;
        j.last_error = err;
        if j.failures > j.spec.max_attempts {
            j.state = JobState::Dead(format!("failed {} times; last error: {}", j.failures, j.last_error));
            self.live.remove(&job);
        } else if j.slots.iter().all(|s| matches!(s, Slot::Open)) {
            j.state = JobState::Pending;
        }
    }

    fn resolve(&mut self, job: JobId) {
        let j = self.jobs.get_mut(&job).unwrap();
        if !j.slots.iter().all(|s| matches!(s, Slot::Finished { .. })) {
            return;
        }
        let outs: Vec<(String, String)> = j.slots.iter().filter_map(|s| if let Slot::Finished { node, output } = s { Some((node.clone(), output.clone())) } else { None }).collect();
        let need = j.spec.quorum / 2 + 1;
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, o) in &outs {
            *counts.entry(o.as_str()).or_default() += 1;
        }
        let winner = counts.iter().find(|(_, c)| **c >= need).map(|(o, _)| o.to_string());
        match winner {
            Some(w) => {
                if j.spec.quorum > 1 {
                    for (n, o) in &outs {
                        self.rep.observe(n, *o == w);
                    }
                } else {
                    self.rep.observe(&outs[0].0, true);
                }
                let j = self.jobs.get_mut(&job).unwrap();
                j.state = JobState::Done(w);
                self.live.remove(&job);
            }
            None => {
                // no majority: nobody can be blamed yet; retry with fresh replicas
                let j = self.jobs.get_mut(&job).unwrap();
                j.failures += 1;
                j.last_error = "replicas disagreed with no majority".into();
                if j.failures > j.spec.max_attempts {
                    j.state = JobState::Dead(format!("no quorum after {} rounds", j.failures));
                    self.live.remove(&job);
                } else {
                    j.slots = vec![Slot::Open; j.spec.quorum];
                    j.state = JobState::Pending;
                }
            }
        }
    }

    /// Free expired leases. Call periodically.
    pub fn reap(&mut self, now: i64) -> usize {
        let mut expired: Vec<(JobId, usize, String)> = Vec::new();
        for id in &self.live {
            for (i, s) in self.jobs[id].slots.iter().enumerate() {
                if let Slot::Leased { node, until, .. } = s {
                    if *until <= now {
                        expired.push((*id, i, node.clone()));
                    }
                }
            }
        }
        for (id, i, node) in &expired {
            self.jobs.get_mut(id).unwrap().slots[*i] = Slot::Open;
            self.fail_one(*id, node, format!("lease expired on {node}"));
        }
        self.propagate();
        expired.len()
    }

    /// Kill jobs whose dependencies are dead (repeat to a fixed point).
    fn propagate(&mut self) {
        loop {
            let doomed: Vec<(JobId, JobId)> = self
                .live
                .iter()
                .filter_map(|id| self.jobs[id].spec.deps.iter().find(|d| matches!(self.jobs.get(d).map(|x| &x.state), Some(JobState::Dead(_)))).map(|d| (*id, *d)))
                .collect();
            if doomed.is_empty() {
                return;
            }
            for (id, dep) in doomed {
                self.jobs.get_mut(&id).unwrap().state = JobState::Dead(format!("dependency job {dep} failed"));
                self.live.remove(&id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn t(x: &[&str]) -> Vec<String> {
        x.iter().map(|s| s.to_string()).collect()
    }
    fn sch() -> Scheduler {
        Scheduler::new(1000, Box::new(NoReputation))
    }

    #[test]
    fn runs_in_priority_order_and_respects_supported_tasks() {
        let mut s = sch();
        let lo = s.submit(JobSpec::new("a", "lo")).unwrap();
        let mut hi = JobSpec::new("a", "hi");
        hi.priority = 5;
        let hi = s.submit(hi).unwrap();
        let other = s.submit(JobSpec::new("b", "x")).unwrap();
        assert_eq!(s.assign("n1", &t(&["a"]), 0).unwrap().job, hi);
        assert_eq!(s.assign("n1", &t(&["a"]), 0).unwrap().job, lo);
        assert!(s.assign("n1", &t(&["a"]), 0).is_none());
        assert_eq!(s.assign("n2", &t(&["b"]), 0).unwrap().job, other);
    }

    #[test]
    fn dependencies_gate_and_pass_inputs() {
        let mut s = sch();
        let a = s.submit(JobSpec::new("t", "1")).unwrap();
        let mut b = JobSpec::new("t", "2");
        b.deps = vec![a];
        let b = s.submit(b).unwrap();
        let x = s.assign("n", &t(&["t"]), 0).unwrap();
        assert_eq!(x.job, a);
        assert!(s.assign("m", &t(&["t"]), 0).is_none(), "b waits for a");
        assert!(s.complete(a, x.lease, "n", Ok("out-a".into()), 1));
        let y = s.assign("m", &t(&["t"]), 2).unwrap();
        assert_eq!((y.job, y.inputs), (b, vec!["out-a".to_string()]));
    }

    #[test]
    fn expired_lease_is_retried_late_result_is_rejected_and_dead_letters_cascade() {
        let mut s = sch();
        let mut sp = JobSpec::new("t", "x");
        sp.max_attempts = 1;
        let a = s.submit(sp).unwrap();
        let mut d = JobSpec::new("t", "child");
        d.deps = vec![a];
        let child = s.submit(d).unwrap();
        let first = s.assign("n1", &t(&["t"]), 0).unwrap();
        assert_eq!(s.reap(999), 0);
        assert_eq!(s.reap(1000), 1);
        let second = s.assign("n2", &t(&["t"]), 1001).unwrap();
        assert!(!s.complete(a, first.lease, "n1", Ok("late".into()), 1002), "stale lease");
        assert!(s.heartbeat(a, second.lease, "n2", 1500));
        assert_eq!(s.reap(2400), 0, "heartbeat extended it");
        assert_eq!(s.reap(2600), 1);
        assert!(matches!(s.state(a), Some(JobState::Dead(m)) if m.contains("lease expired")));
        assert!(matches!(s.state(child), Some(JobState::Dead(m)) if m.contains("dependency")));
    }

    #[test]
    fn task_errors_retry_then_dead_letter() {
        let mut s = sch();
        let mut sp = JobSpec::new("t", "x");
        sp.max_attempts = 2;
        let a = s.submit(sp).unwrap();
        for i in 0..3 {
            let x = s.assign("n", &t(&["t"]), i).unwrap();
            assert!(s.complete(a, x.lease, "n", Err(format!("boom{i}")), i));
        }
        assert!(matches!(s.state(a), Some(JobState::Dead(m)) if m.contains("boom2")));
    }

    struct Log(Arc<Mutex<Vec<(String, bool)>>>, Vec<String>);
    impl Reputation for Log {
        fn usable(&self, n: &str) -> bool {
            !self.1.iter().any(|b| b == n)
        }
        fn observe(&mut self, n: &str, ok: bool) {
            self.0.lock().unwrap().push((n.to_string(), ok));
        }
    }

    #[test]
    fn quorum_needs_distinct_nodes_majority_wins_and_liars_are_marked() {
        let log = Arc::new(Mutex::new(vec![]));
        let mut s = Scheduler::new(1000, Box::new(Log(log.clone(), vec![])));
        let mut sp = JobSpec::new("t", "x");
        sp.quorum = 3;
        let a = s.submit(sp).unwrap();
        let x1 = s.assign("n1", &t(&["t"]), 0).unwrap();
        assert!(s.assign("n1", &t(&["t"]), 0).is_none(), "same node cannot hold two replicas");
        let x2 = s.assign("n2", &t(&["t"]), 0).unwrap();
        let x3 = s.assign("n3", &t(&["t"]), 0).unwrap();
        s.complete(a, x1.lease, "n1", Ok("42".into()), 1);
        s.complete(a, x2.lease, "n2", Ok("42".into()), 1);
        assert_eq!(s.state(a), Some(JobState::Running));
        s.complete(a, x3.lease, "n3", Ok("43".into()), 1);
        assert_eq!(s.state(a), Some(JobState::Done("42".into())));
        let l = log.lock().unwrap();
        assert!(l.contains(&("n3".into(), false)) && l.contains(&("n1".into(), true)));
    }

    #[test]
    fn no_majority_retries_then_gives_up() {
        let mut s = sch();
        let mut sp = JobSpec::new("t", "x");
        sp.quorum = 3;
        sp.max_attempts = 0;
        let a = s.submit(sp).unwrap();
        for (n, o) in [("a", "1"), ("b", "2"), ("c", "3")] {
            let x = s.assign(n, &t(&["t"]), 0).unwrap();
            s.complete(a, x.lease, n, Ok(o.into()), 0);
        }
        assert!(matches!(s.state(a), Some(JobState::Dead(m)) if m.contains("no quorum")));
    }

    #[test]
    fn distrusted_nodes_get_no_work_and_bad_specs_are_rejected() {
        let mut s = Scheduler::new(1000, Box::new(Log(Arc::new(Mutex::new(vec![])), vec!["bad".into()])));
        s.submit(JobSpec::new("t", "x")).unwrap();
        assert!(s.assign("bad", &t(&["t"]), 0).is_none());
        assert!(s.assign("good", &t(&["t"]), 0).is_some());
        let mut sp = JobSpec::new("t", "x");
        sp.deps = vec![99];
        assert!(s.submit(sp).is_err());
        let mut sp = JobSpec::new("t", "x");
        sp.quorum = 0;
        assert!(s.submit(sp).is_err());
    }
}
