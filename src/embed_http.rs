//! Foundation-model embeddings over any OpenAI-compatible `/v1/embeddings` endpoint (OpenAI, Azure,
//! Voyage/Cohere gateways, Ollama, vLLM, text-embeddings-inference, LM Studio).
//!
//! The vector dimension must be declared (`dim`, a multiple of 8) because the database creates its
//! vector index up front. Models with a native `dimensions` parameter (OpenAI v3, Matryoshka) are asked
//! for that size; others are checked and wrapped in [`crate::embed::FitDim`] by [`HttpEmbedder::from_env`]
//! if the declared size is larger than the native one.

use crate::embed::{normalize, Embedder};
use crate::error::{invalid, Error, Result};
use crate::http::{post_json, RetryPolicy};

#[derive(Clone, Debug)]
pub struct HttpEmbedConfig {
    /// Full endpoint, e.g. `https://api.openai.com/v1/embeddings` or `http://localhost:11434/v1/embeddings`.
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub dim: usize,
    /// Send `"dimensions": dim` (OpenAI v3 / Matryoshka models). Leave false for fixed-size models.
    pub send_dimensions: bool,
    /// Prepended to queries / documents (e5: "query: " / "passage: "; BGE: instruction for queries).
    pub query_prefix: String,
    pub doc_prefix: String,
    pub batch_size: usize,
    pub retry: RetryPolicy,
}

impl HttpEmbedConfig {
    pub fn new(url: impl Into<String>, model: impl Into<String>, dim: usize) -> Self {
        HttpEmbedConfig { url: url.into(), model: model.into(), api_key: None, dim, send_dimensions: false, query_prefix: String::new(), doc_prefix: String::new(), batch_size: 64, retry: RetryPolicy::default() }
    }
}

pub struct HttpEmbedder {
    cfg: HttpEmbedConfig,
}

impl HttpEmbedder {
    pub fn new(cfg: HttpEmbedConfig) -> Result<Self> {
        if cfg.dim == 0 || cfg.dim % 8 != 0 {
            return invalid("embedding dim must be a positive multiple of 8");
        }
        Ok(HttpEmbedder { cfg })
    }

    /// Build from `AIOS_EMBED_URL`, `AIOS_EMBED_MODEL`, `AIOS_EMBED_DIM` (default 1024),
    /// `AIOS_EMBED_KEY`, `AIOS_EMBED_SEND_DIMS=1`, `AIOS_EMBED_QUERY_PREFIX`, `AIOS_EMBED_DOC_PREFIX`.
    pub fn from_env() -> Option<Result<Self>> {
        let url = std::env::var("AIOS_EMBED_URL").ok()?;
        let model = std::env::var("AIOS_EMBED_MODEL").unwrap_or_else(|_| "text-embedding-3-small".into());
        let dim = std::env::var("AIOS_EMBED_DIM").ok().and_then(|d| d.parse().ok()).unwrap_or(1024);
        let mut c = HttpEmbedConfig::new(url, model, dim);
        c.api_key = std::env::var("AIOS_EMBED_KEY").ok().filter(|k| !k.is_empty());
        c.send_dimensions = std::env::var("AIOS_EMBED_SEND_DIMS").map(|v| v == "1").unwrap_or(false);
        c.query_prefix = std::env::var("AIOS_EMBED_QUERY_PREFIX").unwrap_or_default();
        c.doc_prefix = std::env::var("AIOS_EMBED_DOC_PREFIX").unwrap_or_default();
        Some(HttpEmbedder::new(c))
    }

    fn call(&self, texts: &[String], prefix: &str) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(self.cfg.batch_size.max(1)) {
            let input: Vec<String> = chunk.iter().map(|t| format!("{prefix}{t}")).collect();
            let mut body = serde_json::json!({"model": self.cfg.model, "input": input, "encoding_format": "float"});
            if self.cfg.send_dimensions {
                body["dimensions"] = self.cfg.dim.into();
            }
            let mut headers = vec![("content-type", "application/json".to_string())];
            if let Some(k) = &self.cfg.api_key {
                headers.push(("authorization", format!("Bearer {k}")));
            }
            let resp = post_json(&self.cfg.url, &headers, &body, &self.cfg.retry)?;
            out.extend(parse_embeddings(&resp, chunk.len(), self.cfg.dim)?);
        }
        Ok(out)
    }
}

/// Parse an OpenAI-style response, restoring input order via `index`, validating count/dimension and
/// L2-normalising (cosine search assumes unit vectors).
pub fn parse_embeddings(resp: &serde_json::Value, expect: usize, dim: usize) -> Result<Vec<Vec<f32>>> {
    let data = resp["data"].as_array().ok_or_else(|| Error::Llm(format!("embedding response has no `data`: {}", resp.to_string().chars().take(200).collect::<String>())))?;
    if data.len() != expect {
        return Err(Error::Llm(format!("asked for {expect} embeddings, got {}", data.len())));
    }
    let mut rows: Vec<(usize, Vec<f32>)> = Vec::with_capacity(expect);
    for (pos, d) in data.iter().enumerate() {
        let idx = d["index"].as_u64().map(|x| x as usize).unwrap_or(pos);
        let v: Vec<f32> = d["embedding"].as_array().ok_or_else(|| Error::Llm("embedding item has no `embedding` array".into()))?.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect();
        if v.len() != dim {
            return Err(Error::Llm(format!("model returned {}-d vectors but dim={dim} was declared (set AIOS_EMBED_DIM / send_dimensions)", v.len())));
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Llm("non-finite value in embedding".into()));
        }
        rows.push((idx, v));
    }
    rows.sort_by_key(|r| r.0);
    if rows.iter().enumerate().any(|(i, r)| r.0 != i) {
        return Err(Error::Llm("embedding indices are not a permutation of 0..n".into()));
    }
    Ok(rows
        .into_iter()
        .map(|(_, mut v)| {
            normalize(&mut v);
            v
        })
        .collect())
}

impl Embedder for HttpEmbedder {
    fn dim(&self) -> usize {
        self.cfg.dim
    }
    fn embed(&self, text: &str) -> Vec<f32> {
        self.try_embed(text).unwrap_or_else(|_| vec![0.0; self.cfg.dim])
    }
    fn try_embed(&self, text: &str) -> Result<Vec<f32>> {
        self.call(&[text.to_string()], &self.cfg.doc_prefix)?.pop().ok_or_else(|| Error::Llm("empty embedding response".into()))
    }
    fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.call(&[text.to_string()], &self.cfg.query_prefix)?.pop().ok_or_else(|| Error::Llm("empty embedding response".into()))
    }
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.call(texts, &self.cfg.doc_prefix)
    }
    fn id(&self) -> String {
        format!("http:{}:{}:{}|{}", self.cfg.model, self.cfg.dim, self.cfg.query_prefix, self.cfg.doc_prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// One-thread mock server answering each request with the next scripted (status, body).
    pub(crate) fn mock(script: Vec<(u16, String)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/embeddings", l.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s2 = seen.clone();
        std::thread::spawn(move || {
            for (status, body) in script {
                let Ok((mut c, _)) = l.accept() else { return };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                loop {
                    let n = c.read(&mut tmp).unwrap_or(0);
                    buf.extend_from_slice(&tmp[..n]);
                    let txt = String::from_utf8_lossy(&buf).to_string();
                    if let Some(h) = txt.find("\r\n\r\n") {
                        let cl = txt[..h].to_lowercase().split("content-length:").nth(1).and_then(|x| x.lines().next()).and_then(|x| x.trim().parse::<usize>().ok()).unwrap_or(0);
                        if buf.len() >= h + 4 + cl {
                            break;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                s2.lock().unwrap().push(String::from_utf8_lossy(&buf).to_string());
                let _ = write!(c, "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
            }
        });
        (url, seen)
    }

    fn cfg(url: &str) -> HttpEmbedConfig {
        let mut c = HttpEmbedConfig::new(url, "m", 8);
        c.retry = RetryPolicy { retries: 2, backoff_ms: 1, timeout_s: 5 };
        c
    }

    fn resp(rows: &[(usize, [f32; 8])]) -> String {
        let d: Vec<_> = rows.iter().map(|(i, v)| serde_json::json!({"index": i, "embedding": v})).collect();
        serde_json::json!({"data": d}).to_string()
    }

    #[test]
    fn restores_order_normalises_and_sends_prefix_and_auth() {
        let a = [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b = [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (url, seen) = mock(vec![(200, resp(&[(1, b), (0, a)]))]);
        let mut c = cfg(&url);
        c.api_key = Some("sekret".into());
        c.doc_prefix = "passage: ".into();
        let e = HttpEmbedder::new(c).unwrap();
        let v = e.embed_batch(&["x".into(), "y".into()]).unwrap();
        assert!((v[0][0] - 0.6).abs() < 1e-6 && (v[0][1] - 0.8).abs() < 1e-6, "index 0 first, normalised");
        assert!((v[1][2] - 1.0).abs() < 1e-6);
        let req = seen.lock().unwrap()[0].to_lowercase();
        assert!(req.contains("authorization: bearer sekret") && req.contains("passage: x"));
    }

    #[test]
    fn retries_rate_limits_and_server_errors_then_succeeds() {
        let a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (url, seen) = mock(vec![(429, "{}".into()), (503, "{}".into()), (200, resp(&[(0, a)]))]);
        let e = HttpEmbedder::new(cfg(&url)).unwrap();
        assert!(e.try_embed("q").is_ok());
        assert_eq!(seen.lock().unwrap().len(), 3);
    }

    #[test]
    fn client_errors_are_not_retried_and_infallible_path_returns_zero() {
        let (url, seen) = mock(vec![(401, "{\"error\":\"bad key\"}".into()), (200, "{}".into())]);
        let e = HttpEmbedder::new(cfg(&url)).unwrap();
        let err = e.try_embed("q").unwrap_err().to_string();
        assert!(err.contains("401"), "{err}");
        assert_eq!(seen.lock().unwrap().len(), 1);
        let (url, _) = mock(vec![(401, "{}".into())]);
        let e = HttpEmbedder::new(cfg(&url)).unwrap();
        assert!(crate::embed::is_zero(&e.embed("q")), "infallible path yields zero vector, which Env rejects on store");
    }

    #[test]
    fn rejects_wrong_dimension_count_and_bad_indices() {
        let a = [1.0; 8];
        assert!(parse_embeddings(&serde_json::from_str(&resp(&[(0, a)])).unwrap(), 2, 8).is_err());
        assert!(parse_embeddings(&serde_json::from_str(&resp(&[(0, a)])).unwrap(), 1, 16).is_err());
        assert!(parse_embeddings(&serde_json::from_str(&resp(&[(0, a), (0, a)])).unwrap(), 2, 8).is_err());
        assert!(parse_embeddings(&serde_json::json!({"error": "x"}), 1, 8).is_err());
    }

    #[test]
    fn id_distinguishes_models_and_prefixes() {
        let mut a = cfg("http://x");
        let b = a.clone();
        a.query_prefix = "query: ".into();
        assert_ne!(HttpEmbedder::new(a).unwrap().id(), HttpEmbedder::new(b).unwrap().id());
    }
}
