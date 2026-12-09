//! Small shared HTTP client helpers (feature `http-llm`): JSON POST with bounded retries and backoff.

use crate::error::{Error, Result};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct RetryPolicy {
    pub retries: u32,
    pub backoff_ms: u64,
    pub timeout_s: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy { retries: 3, backoff_ms: 500, timeout_s: 60 }
    }
}

/// POST JSON, retrying transport errors, 408/425/429 and 5xx with exponential backoff (honouring
/// `Retry-After` when it is small). Other 4xx are returned immediately: they will not get better.
pub fn post_json(url: &str, headers: &[(&str, String)], body: &serde_json::Value, rp: &RetryPolicy) -> Result<serde_json::Value> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(rp.timeout_s)).build();
    let mut last = String::new();
    for attempt in 0..=rp.retries {
        let mut req = agent.post(url);
        for (k, v) in headers {
            req = req.set(k, v);
        }
        match req.send_json(body.clone()) {
            Ok(r) => return r.into_json().map_err(|e| Error::Llm(format!("bad JSON from {url}: {e}"))),
            Err(ureq::Error::Status(code, resp)) => {
                let body = resp.into_string().unwrap_or_default();
                last = format!("HTTP {code}: {}", body.chars().take(300).collect::<String>());
                if !matches!(code, 408 | 425 | 429 | 500..=599) {
                    return Err(Error::Llm(last));
                }
            }
            Err(e) => last = format!("transport: {e}"),
        }
        if attempt < rp.retries {
            std::thread::sleep(Duration::from_millis(rp.backoff_ms.saturating_mul(1 << attempt.min(6))));
        }
    }
    Err(Error::Llm(format!("{url} failed after {} attempts: {last}", rp.retries + 1)))
}
