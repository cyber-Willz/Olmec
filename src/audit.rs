//! Tamper-evident audit log: every kernel decision is an `:Audit` node chained to the previous one
//! with HMAC-SHA256 (`mac_n = HMAC(key, mac_{n-1} | seq | ts | pid | agent | event | detail)`).
//! Editing, deleting or reordering any entry breaks verification from that point on. The MAC key is
//! `AIOS_AUDIT_KEY` (or the value passed to [`Audit::new`]); with the built-in default the chain still
//! detects accidental corruption but not a deliberate attacker who can read this source.

use crate::env::{i, s, Env};
use crate::error::Result;
use nexgraph::crypto::{hex, hmac_sha256};
use nexgraph::{props, Id, Value};
use std::sync::{Arc, Mutex};

pub const DEFAULT_KEY: &[u8] = b"aios-default-audit-key-change-me";

#[derive(Clone)]
pub struct Audit {
    env: Env,
    key: Arc<Vec<u8>>,
    last: Arc<Mutex<(i64, String)>>,
}

#[derive(Clone, Debug)]
pub struct AuditEntry {
    pub seq: i64,
    pub ts: i64,
    pub pid: i64,
    pub agent: String,
    pub event: String,
    pub detail: String,
}

impl Audit {
    pub fn new(env: Env, key: &[u8]) -> Audit {
        let last = env.db.read(|v| {
            v.nodes_with_label("Audit")
                .into_iter()
                .filter_map(|id| v.node(id).map(|b| (i(b, "seq"), s(b, "mac"))))
                .max_by_key(|(seq, _)| *seq)
                .unwrap_or((0, String::new()))
        });
        Audit { env, key: Arc::new(key.to_vec()), last: Arc::new(Mutex::new(last)) }
    }

    fn mac(&self, prev: &str, seq: i64, ts: i64, pid: i64, agent: &str, event: &str, detail: &str) -> String {
        let msg = format!("{prev}|{seq}|{ts}|{pid}|{agent}|{event}|{detail}");
        hex(&hmac_sha256(&self.key, msg.as_bytes()))
    }

    pub fn log(&self, pid: u64, agent: &str, event: &str, detail: &str) -> Result<i64> {
        let mut last = self.last.lock().unwrap();
        let seq = last.0 + 1;
        let ts = self.env.clock.now() as i64;
        let detail: String = detail.chars().take(2000).collect();
        let mac = self.mac(&last.1, seq, ts, pid as i64, agent, event, &detail);
        let mut t = self.env.db.begin();
        t.create_node(
            &["Audit"],
            props([
                ("seq", Value::Int(seq)),
                ("ts", Value::Int(ts)),
                ("pid", Value::Int(pid as i64)),
                ("agent", Value::from(agent)),
                ("event", Value::from(event)),
                ("detail", Value::from(detail.as_str())),
                ("prev", Value::from(last.1.as_str())),
                ("mac", Value::from(mac.as_str())),
            ]),
        )?;
        t.commit()?;
        *last = (seq, mac);
        Ok(seq)
    }

    pub fn entries(&self) -> Vec<AuditEntry> {
        self.env.db.read(|v| {
            let mut e: Vec<AuditEntry> = v
                .nodes_with_label("Audit")
                .into_iter()
                .filter_map(|id| v.node(id))
                .map(|b| AuditEntry { seq: i(b, "seq"), ts: i(b, "ts"), pid: i(b, "pid"), agent: s(b, "agent"), event: s(b, "event"), detail: s(b, "detail") })
                .collect();
            e.sort_by_key(|x| x.seq);
            e
        })
    }

    /// Verify the whole chain. `Ok(n)` = n entries valid; `Err(seq)` = first bad / missing sequence number.
    pub fn verify(&self) -> std::result::Result<usize, i64> {
        let rows: Vec<(i64, i64, i64, String, String, String, String, String)> = self.env.db.read(|v| {
            let mut r: Vec<_> = v
                .nodes_with_label("Audit")
                .into_iter()
                .filter_map(|id| v.node(id))
                .map(|b| (i(b, "seq"), i(b, "ts"), i(b, "pid"), s(b, "agent"), s(b, "event"), s(b, "detail"), s(b, "prev"), s(b, "mac")))
                .collect();
            r.sort_by_key(|x| x.0);
            r
        });
        let mut prev = String::new();
        for (n, (seq, ts, pid, agent, event, detail, p, mac)) in rows.iter().enumerate() {
            if *seq != n as i64 + 1 || *p != prev || *mac != self.mac(&prev, *seq, *ts, *pid, agent, event, detail) {
                return Err(n as i64 + 1);
            }
            prev = mac.clone();
        }
        Ok(rows.len())
    }

    /// Test helper: node id of entry `seq`.
    pub fn node_of(&self, seq: i64) -> Option<Id> {
        self.env.db.read(|v| v.nodes_with_label("Audit").into_iter().find(|&id| v.node(id).map(|b| i(b, "seq") == seq).unwrap_or(false)))
    }
}
