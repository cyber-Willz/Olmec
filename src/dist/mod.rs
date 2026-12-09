//! Distributed execution: a coordinator with a lease/retry/quorum scheduler, workers that run pure tasks,
//! and a client. See `sched` for the semantics, `wire` for the security model and `tasks` for what runs remotely.

pub mod net;
pub mod sched;
pub mod tasks;
pub mod wire;

pub use net::{ClusterClient, Coordinator, JobResult, TrustRep, Worker};
pub use sched::{JobSpec, JobState, Scheduler};
pub use tasks::{Registry, Task};

use crate::error::{invalid, Result};
use crate::kernel::Kernel;
use std::time::Duration;

impl Kernel {
    /// [`Kernel::reembed`] spread over a worker pool: texts go out in `chunk`-sized `embed_batch` jobs
    /// (each run by `quorum` distinct workers, whose vectors must agree exactly), results are validated and
    /// written here. Workers must hold the same embedding space, or the job fails loudly.
    pub fn reembed_distributed(&self, cl: &ClusterClient, chunk: usize, quorum: usize, timeout: Duration) -> Result<crate::kernel::ReembedReport> {
        let todo = self.reembed_todo();
        let space = self.env.emb.id();
        let dim = self.env.emb.dim();
        let chunks: Vec<&[(nexgraph::Id, String)]> = todo.chunks(chunk.max(1)).collect();
        let specs: Vec<JobSpec> = chunks
            .iter()
            .map(|c| {
                let mut s = JobSpec::new("embed_batch", &tasks::embed_payload(&space, &c.iter().map(|x| x.1.clone()).collect::<Vec<_>>()));
                s.quorum = quorum.max(1);
                s
            })
            .collect();
        let ids = cl.submit(&specs)?;
        let results = cl.wait(&ids, timeout)?;
        let mut rep = crate::kernel::ReembedReport { embedded: 0, remaining: todo.len(), space };
        for (c, r) in chunks.iter().zip(results) {
            match r {
                JobResult::Done(out) => {
                    let vs = tasks::parse_vectors(&out, c.len(), dim).or_else(|e| invalid(e))?;
                    self.write_vectors(c.iter().map(|x| x.0).zip(vs).collect())?;
                    rep.embedded += c.len();
                    rep.remaining -= c.len();
                }
                JobResult::Dead(e) => return invalid(format!("cluster job failed after {} of {} texts: {e}", rep.embedded, todo.len())),
                JobResult::Unfinished => return invalid(format!("cluster timed out after {} of {} texts; rerun to resume", rep.embedded, todo.len())),
            }
        }
        Ok(rep)
    }
}
