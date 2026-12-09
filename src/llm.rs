//! LLM backends.
//!
//! The agent loop speaks a tiny text protocol (see [`crate::kernel`]): the model answers with either
//! `ACTION: tool | key=value | ...` or `FINAL: answer`. [`LlmBackend`] is the seam.
//!
//! * [`RuleLlm`] is an **offline, deterministic stand-in policy**, not a language model. It maps goal
//!   keywords to tool sequences so the whole OS (tools, memory, GNN, approvals) runs and tests without
//!   network access. It cannot reason about open-ended goals.
//! * `AnthropicLlm` (feature `http-llm`) calls the Anthropic Messages API for real reasoning. It needs
//!   `ANTHROPIC_API_KEY`; it was compiled but not exercised against the live API in the build sandbox.

use crate::error::Result;

pub trait LlmBackend: Send + Sync {
    fn complete(&self, system: &str, prompt: &str) -> Result<String>;
    fn name(&self) -> String;
    /// `false` for offline stand-ins that route goals to tools but cannot write prose (so callers that
    /// need real language, e.g. explanations, use their deterministic fallback instead).
    fn is_language_model(&self) -> bool {
        true
    }
}

pub struct RuleLlm;

struct Parsed {
    agent: String,
    goal: String,
    tools: Vec<String>,
    done: Vec<(String, String)>,
}

fn parse_prompt(prompt: &str) -> Parsed {
    let mut p = Parsed { agent: String::new(), goal: String::new(), tools: vec![], done: vec![] };
    let mut in_hist = false;
    let mut cur: Option<(String, String)> = None;
    let mut pending_tool: Option<String> = None;
    for line in prompt.lines() {
        if let Some(a) = line.strip_prefix("AGENT: ") {
            p.agent = a.trim().to_string();
        } else if let Some(g) = line.strip_prefix("GOAL: ") {
            p.goal = g.trim().to_string();
        } else if line.starts_with("- ") && !in_hist {
            if let Some((name, _)) = line[2..].split_once('(') {
                if !name.contains(' ') && !name.is_empty() {
                    p.tools.push(name.to_string());
                }
            }
        } else if line.starts_with("HISTORY:") {
            in_hist = true;
        } else if in_hist && line.starts_with("STEP ") {
            if let Some(c) = cur.take() {
                p.done.push(c);
            }
            if let Some((_, rest)) = line.split_once(" ACTION: ") {
                pending_tool = Some(rest.split('|').next().unwrap_or("").trim().to_string());
            } else if let Some((_, rest)) = line.split_once(" OBSERVATION: ") {
                cur = Some((pending_tool.take().unwrap_or_default(), rest.to_string()));
            }
        } else if in_hist && line.starts_with("  ") {
            if let Some(c) = cur.as_mut() {
                c.1.push('\n');
                c.1.push_str(line.trim_start());
            }
        }
    }
    if let Some(c) = cur.take() {
        p.done.push(c);
    }
    p
}

fn clip(s: &str, n: usize) -> String {
    let s = s.replace('|', "/");
    if s.chars().count() > n { format!("{}...", s.chars().take(n).collect::<String>()) } else { s }
}


// ---- hedge-fund intents (offline policy) ---------------------------------------------------------

const EDHEC: [&str; 13] = ["Convertible Arbitrage", "CTA Global", "Distressed Securities", "Emerging Markets", "Equity Market Neutral", "Event Driven", "Fixed Income Arbitrage", "Global Macro", "Long/Short Equity", "Merger Arbitrage", "Relative Value", "Short Selling", "Funds Of Funds"];

/// Which fund tool (if any) a goal asks for. Order matters: most specific first.
fn fund_intent(l: &str) -> Option<&'static str> {
    let any = |ks: &[&str]| ks.iter().any(|k| l.contains(k));
    if l.contains("13f") && any(&["import", "load into", "graph"]) {
        Some("fund_kg_import_13f")
    } else if any(&["open the book", "open a book", "open book", "open paper"]) {
        Some("book_open")
    } else if any(&["rebalance", "re-balance"]) {
        Some("book_rebalance")
    } else if l.contains("backtest") {
        Some("fund_backtest")
    } else if any(&["factor", "alpha of", "attribution", "fama"]) {
        Some("fund_factor")
    } else if any(&["information coefficient", "signal test", "rank ic", "hold ratio"]) {
        Some("fund_signal_ic")
    } else if any(&["ideas", "stock picks", "what to buy"]) {
        Some("fund_ideas")
    } else if any(&["optimi", "allocation", "target weights"]) {
        Some("fund_optimize")
    } else if any(&["var ", "value at risk", "drawdown", "book risk", "portfolio risk", "risk of the"]) && any(&["book", "portfolio"]) {
        Some("book_risk")
    } else if any(&["book status", "positions", "nav", "portfolio status", "show the book", "show the portfolio"]) {
        Some("book_status")
    } else {
        None
    }
}

fn is_triage(l: &str) -> bool {
    l.starts_with("triage")
}

fn fund_route(l: &str) -> Option<&'static str> {
    match fund_intent(l)? {
        "book_open" | "book_rebalance" => Some("pm"),
        "book_status" | "book_risk" => Some("risk_officer"),
        "fund_kg_import_13f" => Some("curator"),
        _ => Some("quant"),
    }
}

fn money(l: &str) -> Option<f64> {
    for tok in l.split_whitespace() {
        let t = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '.').to_lowercase();
        let (n, mult) = if let Some(x) = t.strip_suffix('m') { (x, 1e6) } else if let Some(x) = t.strip_suffix('k') { (x, 1e3) } else { (t.as_str(), 1.0) };
        let clean: String = n.chars().filter(|c| *c != ',').collect();
        if let Ok(v) = clean.parse::<f64>() {
            if v * mult >= 1000.0 {
                return Some(v * mult);
            }
        }
    }
    None
}

fn fund_args(tool: &str, goal: &str) -> String {
    let l = goal.to_lowercase();
    let method = if l.contains("risk parity") || l.contains("erc") { Some("riskparity") } else if l.contains("hrp") || l.contains("hierarchical") { Some("hrp") } else if l.contains("min") && l.contains("var") { Some("minvar") } else if l.contains("sharpe") { Some("maxsharpe") } else if l.contains("inverse") { Some("invvol") } else if l.contains("equal") { Some("equal") } else { None };
    let dataset = if l.contains("edhec") || l.contains("hedge fund index") || l.contains("hedge-fund") { Some("edhec") } else if l.contains("multi") || l.contains("asset class") { Some("multi") } else if l.contains("equit") || l.contains("stock") || l.contains("faang") { Some("equities") } else { None };
    let maxw = l.find("max").or_else(|| l.find("cap ")).and_then(|i| {
        let rest = &l[i..];
        let j = rest.find('%')?;
        rest[..j].rsplit(|c: char| !(c.is_ascii_digit() || c == '.')).next().and_then(|x| x.parse::<f64>().ok()).map(|v| v / 100.0)
    });
    let mut out = String::new();
    let mut add = |k: &str, v: String| out.push_str(&format!(" | {k}={v}"));
    match tool {
        "book_open" => {
            if let Some(c) = money(&l) {
                add("cash", format!("{c}"));
            }
        }
        "book_rebalance" => {
            let targets: Vec<String> = goal.split_whitespace().map(|t| t.trim_matches(|c| c == ',' || c == ';')).filter(|t| t.contains('=') && t.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false)).map(String::from).collect();
            if !targets.is_empty() {
                add("targets", targets.join(","));
            } else {
                add("dataset", dataset.unwrap_or("equities").into());
                add("method", method.unwrap_or("riskparity").into());
            }
            if let Some(m) = maxw {
                add("max_weight", format!("{m}"));
            }
            if l.contains("liquidate") {
                add("liquidate_rest", "true".into());
            }
        }
        "fund_backtest" => {
            add("dataset", dataset.unwrap_or("edhec").into());
            add("method", method.unwrap_or("all").into());
            if let Some(m) = maxw {
                add("max_weight", format!("{m}"));
            }
        }
        "fund_optimize" => {
            add("dataset", dataset.unwrap_or("edhec").into());
            add("method", method.unwrap_or("riskparity").into());
            if let Some(m) = maxw {
                add("max_weight", format!("{m}"));
            }
        }
        "fund_factor" => add("asset", EDHEC.iter().find(|n| l.contains(&n.to_lowercase())).unwrap_or(&"Equity Market Neutral").to_string()),
        "book_status" => add("mark", "true".into()),
        _ => {}
    }
    out
}

impl LlmBackend for RuleLlm {
    fn name(&self) -> String {
        "rule-based offline policy (not a language model)".into()
    }

    fn is_language_model(&self) -> bool {
        false
    }

    fn complete(&self, _system: &str, prompt: &str) -> Result<String> {
        let p = parse_prompt(prompt);
        let lower = p.goal.to_lowercase();
        let has = |t: &str| p.tools.iter().any(|x| x == t);
        let done_tools: Vec<&str> = p.done.iter().map(|(t, _)| t.as_str()).collect();
        let finished = |t: &str| done_tools.contains(&t);
        // a blocked/denied step ends the plan with an honest report
        if let Some((t, o)) = p.done.iter().find(|(_, o)| o.starts_with("DENIED") || o.starts_with("REJECTED") || o.starts_with("ERROR")) {
            return Ok(format!("FINAL: I could not finish: step '{t}' failed: {}", clip(o, 300)));
        }
        let after_colon = p.goal.split_once(':').map(|(_, r)| r.trim().to_string()).unwrap_or_else(|| p.goal.clone());
        let next: Option<String> = if p.agent == "orchestrator" {
            let target = if let Some(r) = fund_route(&lower) {
                r
            } else if is_triage(&lower) {
                "triager"
            } else if ["learn", "ingest", "remember that", "note that", "teach"].iter().any(|k| lower.starts_with(k)) {
                "curator"
            } else if ["consisten", "contradict", "audit", "train"].iter().any(|k| lower.contains(k)) {
                "analyst"
            } else {
                "researcher"
            };
            if !finished("delegate") && has("delegate") { Some(format!("ACTION: delegate | agent={target} | goal={}", clip(&p.goal, 400))) } else { None }
        } else if is_triage(&lower) && has("cortex_triage") {
            // "triage: web-01:0.9:WAF alert; db-03:0.7" -> evidence after the first colon, earliest first
            if !finished("cortex_triage") {
                Some(format!("ACTION: cortex_triage | events={} | question={}", clip(&after_colon, 600), clip(&p.goal, 200)))
            } else {
                None
            }
        } else if let Some(tool) = fund_intent(&lower).filter(|_| p.agent != "researcher") {
            if !finished(tool) && has(tool) { Some(format!("ACTION: {tool}{}", fund_args(tool, &p.goal))) } else { None }
        } else if ["learn", "ingest", "remember that", "note that", "teach", "read:"].iter().any(|k| lower.starts_with(k)) {
            if !finished("kg_ingest") && has("kg_ingest") {
                Some(format!("ACTION: kg_ingest | text={}", clip(&after_colon, 1500)))
            } else if !finished("memory_store") && has("memory_store") {
                Some(format!("ACTION: memory_store | importance=0.6 | text={}", clip(&after_colon, 500)))
            } else {
                None
            }
        } else if ["retract", "forget fact", "delete fact"].iter().any(|k| lower.starts_with(k)) {
            let parts: Vec<&str> = after_colon.split('|').map(|x| x.trim()).collect();
            if parts.len() == 3 && !finished("kg_retract") && has("kg_retract") {
                Some(format!("ACTION: kg_retract | subject={} | predicate={} | object={}", parts[0], parts[1], parts[2]))
            } else {
                None
            }
        } else if ["consisten", "contradict", "audit the", "verify facts"].iter().any(|k| lower.contains(k)) {
            if !finished("kg_consistency") && has("kg_consistency") { Some("ACTION: kg_consistency".into()) } else { None }
        } else if lower.contains("train") && (lower.contains("gnn") || lower.contains("model") || lower.contains("graph")) {
            if !finished("gnn_train") && has("gnn_train") { Some("ACTION: gnn_train".into()) } else { None }
        } else if lower.starts_with("ask human") || lower.starts_with("ask me") {
            if !finished("ask_human") && has("ask_human") { Some(format!("ACTION: ask_human | question={}", clip(&after_colon, 300))) } else { None }
        } else {
            let seq = [("kg_lookup", format!("query={}", clip(&p.goal, 300))), ("memory_recall", format!("query={}", clip(&p.goal, 300))), ("gnn_related", format!("query={}", clip(&p.goal, 300)))];
            seq.iter().find(|(t, _)| !finished(t) && has(t)).map(|(t, a)| format!("ACTION: {t} | {a}"))
        };
        if let Some(a) = next {
            return Ok(format!("THOUGHT: following the {} plan for this goal.\n{a}", if p.agent.is_empty() { "default" } else { &p.agent }));
        }
        let body: Vec<String> = p.done.iter().filter(|(_, o)| !o.trim().is_empty()).map(|(t, o)| format!("- [{t}] {}", clip(o, 2500).replace('\n', "\n    "))).collect();
        Ok(format!("FINAL: {}", if body.is_empty() { "Nothing relevant was found.".to_string() } else { format!("Findings:\n{}", body.join("\n")) }))
    }
}

#[cfg(feature = "http-llm")]
pub struct AnthropicLlm {
    pub api_key: String,
    pub model: String,
    pub max_tokens: u32,
    pub base_url: String,
    pub retry: crate::http::RetryPolicy,
}

#[cfg(feature = "http-llm")]
impl AnthropicLlm {
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("ANTHROPIC_API_KEY").ok()?;
        Some(AnthropicLlm {
            api_key,
            model: std::env::var("AIOS_MODEL").unwrap_or_else(|_| "claude-sonnet-5-5".into()),
            max_tokens: 1024,
            base_url: std::env::var("ANTHROPIC_BASE_URL").unwrap_or_else(|_| "https://api.anthropic.com".into()),
            retry: Default::default(),
        })
    }
}

#[cfg(feature = "http-llm")]
impl LlmBackend for AnthropicLlm {
    fn name(&self) -> String {
        format!("anthropic:{}", self.model)
    }
    fn complete(&self, system: &str, prompt: &str) -> Result<String> {
        use crate::error::Error;
        let body = serde_json::json!({"model": self.model, "max_tokens": self.max_tokens, "system": system, "messages": [{"role": "user", "content": prompt}]});
        let h = [("x-api-key", self.api_key.clone()), ("anthropic-version", "2023-06-01".to_string())];
        let resp = crate::http::post_json(&format!("{}/v1/messages", self.base_url.trim_end_matches('/')), &h, &body, &self.retry)?;
        let text: String = resp["content"].as_array().map(|a| a.iter().filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("")).unwrap_or_default();
        if text.is_empty() {
            return Err(Error::Llm(format!("unexpected response: {}", resp.to_string().chars().take(300).collect::<String>())));
        }
        Ok(text)
    }
}

/// Any OpenAI-compatible `/v1/chat/completions` server (OpenAI, vLLM, Ollama, LM Studio, gateways).
/// Configure with `AIOS_LLM_URL` (full endpoint), `AIOS_LLM_MODEL`, optional `AIOS_LLM_KEY`.
#[cfg(feature = "http-llm")]
pub struct OpenAiLlm {
    pub url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub max_tokens: u32,
    pub temperature: f64,
    pub retry: crate::http::RetryPolicy,
}

#[cfg(feature = "http-llm")]
impl OpenAiLlm {
    pub fn from_env() -> Option<Self> {
        let url = std::env::var("AIOS_LLM_URL").ok()?;
        Some(OpenAiLlm {
            url,
            model: std::env::var("AIOS_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into()),
            api_key: std::env::var("AIOS_LLM_KEY").ok().filter(|k| !k.is_empty()),
            max_tokens: 1024,
            temperature: 0.0,
            retry: Default::default(),
        })
    }
}

#[cfg(feature = "http-llm")]
impl LlmBackend for OpenAiLlm {
    fn name(&self) -> String {
        format!("openai-compat:{}", self.model)
    }
    fn complete(&self, system: &str, prompt: &str) -> Result<String> {
        use crate::error::Error;
        let body = serde_json::json!({"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]});
        let mut h = vec![("content-type", "application/json".to_string())];
        if let Some(k) = &self.api_key {
            h.push(("authorization", format!("Bearer {k}")));
        }
        let resp = crate::http::post_json(&self.url, &h, &body, &self.retry)?;
        resp["choices"][0]["message"]["content"].as_str().map(|s| s.to_string()).ok_or_else(|| Error::Llm(format!("unexpected response: {}", resp.to_string().chars().take(300).collect::<String>())))
    }
}
