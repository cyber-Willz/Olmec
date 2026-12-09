//! Tasks a worker can run. They are pure functions of `(payload, inputs)`: no database, no agents, no
//! tools. A remote worker therefore cannot bypass capability checks, policy or the approval gate; it only
//! computes what it is handed. Register your own with [`Registry::register`].

use crate::embed::Embedder;
use std::collections::BTreeMap;
use std::sync::Arc;

pub trait Task: Send + Sync {
    fn name(&self) -> &'static str;
    fn run(&self, payload: &str, inputs: &[String]) -> Result<String, String>;
}

#[derive(Clone, Default)]
pub struct Registry {
    tasks: BTreeMap<&'static str, Arc<dyn Task>>,
}

impl Registry {
    pub fn new() -> Registry {
        Registry::default()
    }
    /// `echo`, `sum`, and (given an embedder) `embed_batch`.
    pub fn standard(emb: Option<Arc<dyn Embedder>>) -> Registry {
        let mut r = Registry::new();
        r.register(Arc::new(Echo));
        r.register(Arc::new(Sum));
        if let Some(e) = emb {
            r.register(Arc::new(EmbedBatch(e)));
        }
        r
    }
    pub fn register(&mut self, t: Arc<dyn Task>) {
        self.tasks.insert(t.name(), t);
    }
    pub fn names(&self) -> Vec<String> {
        self.tasks.keys().map(|s| s.to_string()).collect()
    }
    pub fn run(&self, name: &str, payload: &str, inputs: &[String]) -> Result<String, String> {
        let t = self.tasks.get(name).ok_or_else(|| format!("worker has no task '{name}'"))?;
        // a panicking task must fail the job, not kill the worker
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.run(payload, inputs))).unwrap_or_else(|_| Err("task panicked".into()))
    }
}

struct Echo;
impl Task for Echo {
    fn name(&self) -> &'static str {
        "echo"
    }
    fn run(&self, p: &str, inputs: &[String]) -> Result<String, String> {
        Ok(if inputs.is_empty() { p.to_string() } else { format!("{p}{}", inputs.join("|")) })
    }
}

/// Sums every number in the payload and in the inputs (whitespace/comma separated).
struct Sum;
impl Task for Sum {
    fn name(&self) -> &'static str {
        "sum"
    }
    fn run(&self, p: &str, inputs: &[String]) -> Result<String, String> {
        let mut t = 0f64;
        for s in std::iter::once(p).chain(inputs.iter().map(|s| s.as_str())) {
            for w in s.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()) {
                t += w.parse::<f64>().map_err(|_| format!("not a number: {w}"))?;
            }
        }
        Ok(format!("{t}"))
    }
}

/// Payload: first line = embedder id the coordinator expects; each further line = one text.
/// Output: one line of space-separated floats per text. Refuses to run against a different embedding
/// space, because vectors from different models are not comparable.
pub struct EmbedBatch(pub Arc<dyn Embedder>);
impl Task for EmbedBatch {
    fn name(&self) -> &'static str {
        "embed_batch"
    }
    fn run(&self, p: &str, _: &[String]) -> Result<String, String> {
        let mut lines = p.split('\n');
        let want = lines.next().unwrap_or("");
        if want != self.0.id() {
            return Err(format!("embedding space mismatch: coordinator wants '{want}', worker has '{}'", self.0.id()));
        }
        let texts: Vec<String> = lines.map(|s| s.to_string()).collect();
        let vs = self.0.embed_batch(&texts).map_err(|e| e.to_string())?;
        Ok(vs.iter().map(|v| v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n"))
    }
}

pub fn embed_payload(space_id: &str, texts: &[String]) -> String {
    let mut s = space_id.replace('\n', " ");
    for t in texts {
        s.push('\n');
        s.push_str(&t.replace(['\n', '\r'], " "));
    }
    s
}

pub fn parse_vectors(out: &str, n: usize, dim: usize) -> Result<Vec<Vec<f32>>, String> {
    let rows: Vec<Vec<f32>> = out.split('\n').map(|l| l.split(' ').filter(|x| !x.is_empty()).map(|x| x.parse::<f32>().map_err(|_| format!("bad float {x}"))).collect::<Result<Vec<_>, _>>()).collect::<Result<_, _>>()?;
    if rows.len() != n || rows.iter().any(|r| r.len() != dim) {
        return Err(format!("expected {n} vectors of {dim} dims"));
    }
    Ok(rows)
}
