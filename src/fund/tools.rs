//! Hedge-fund tools for the AI-OS kernel. Every call goes through the kernel pipeline
//! (capability -> risk -> human gate -> execute -> audit). Analytics are `Low` risk; anything that
//! changes the paper book is tiered by the fraction of NAV it trades.

use super::backtest::{self, BtConfig};
use super::book::{Book, Limits, Order, Prices};
use super::data::{self, Panel};
use super::factor;
use super::optimize::{self, Constraints, Method};
use super::signals::{self, Idea};
use super::stats;
use crate::error::{invalid, Error, Result};
use crate::hitl::{Args, Risk};
use crate::kernel::{Cap, Kernel};
use crate::memory::MemKind;
use crate::tools::{Ctx, Outcome, Tool};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Where the datasets live (`<root>/archive_1/...`) plus manual price overrides.
pub struct FundData {
    pub root: PathBuf,
    overrides: Mutex<Prices>,
    limits: Limits,
}

impl FundData {
    pub fn new(root: impl Into<PathBuf>) -> Arc<FundData> {
        Arc::new(FundData { root: root.into(), overrides: Mutex::new(Prices::new()), limits: Limits::default() })
    }
    fn p(&self, rel: &str) -> String {
        self.root.join(rel).display().to_string()
    }
    pub fn panel(&self, name: &str) -> Result<Panel> {
        match name {
            "edhec" => data::load_edhec(&self.p("archive_1/edhec-hedgefundindices.csv")),
            "multi" | "multi_asset" => data::load_multi_asset(&self.p("archive_1/Data_Oct2018_v2.csv")),
            "equities" => Ok(self.equities()?.0),
            o => invalid(format!("unknown dataset '{o}' (edhec | multi | equities)")),
        }
    }
    fn equities(&self) -> Result<(Panel, BTreeMap<String, f64>)> {
        let files: Vec<(String, String)> = ["AAPL", "MSFT", "GOOGL"].iter().map(|t| (t.to_string(), self.p(&format!("archive_7/{t}.csv")))).collect();
        data::load_equities(Some(&self.p("archive_6/faang_stocks.csv")), &files)
    }
    /// Last known prices: dataset closes overlaid with manual overrides.
    pub fn prices(&self) -> Prices {
        let mut p = self.equities().map(|e| e.1).unwrap_or_default();
        p.extend(self.overrides.lock().unwrap().clone());
        p
    }
    pub fn set_price(&self, t: &str, px: f64) {
        self.overrides.lock().unwrap().insert(t.to_string(), px);
    }
}

fn req<'a>(a: &'a Args, key: &str) -> Result<&'a str> {
    match a.get(key) {
        Some(v) if !v.trim().is_empty() => Ok(v.trim()),
        _ => invalid(format!("missing argument '{key}'")),
    }
}
fn num_or(a: &Args, key: &str, d: f64) -> Result<f64> {
    match a.get(key) {
        Some(v) if !v.trim().is_empty() => v.trim().parse().map_err(|_| Error::Invalid(format!("'{key}' must be a number"))),
        _ => Ok(d),
    }
}
fn done(s: impl Into<String>) -> Result<Outcome> {
    Ok(Outcome::Done(s.into()))
}
fn parse_map(s: &str) -> Result<BTreeMap<String, f64>> {
    let mut m = BTreeMap::new();
    for part in s.split([',', ';']).map(str::trim).filter(|p| !p.is_empty()) {
        let (k, v) = part.split_once('=').ok_or_else(|| Error::Invalid(format!("expected TICKER=value, got '{part}'")))?;
        m.insert(k.trim().to_uppercase(), v.trim().parse().map_err(|_| Error::Invalid(format!("bad number in '{part}'")))?);
    }
    Ok(m)
}
fn method(a: &Args, d: Method) -> Result<Method> {
    match a.get("method") {
        Some(m) => Method::parse(m).ok_or_else(|| Error::Invalid(format!("unknown method '{m}'"))),
        None => Ok(d),
    }
}
fn cons(a: &Args, n: usize) -> Result<Constraints> {
    let hi = num_or(a, "max_weight", 1.0)?.max(1.0 / n as f64);
    Ok(Constraints::long_only(hi))
}
fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

/// Register all fund tools. Call during setup, before sharing the kernel.
pub fn install(k: &mut Kernel, data: Arc<FundData>) -> Result<()> {
    let book = Book::new(k.env.clone())?;
    let tools: Vec<Box<dyn Tool>> = vec![
        Box::new(Optimize(data.clone())),
        Box::new(Backtest(data.clone())),
        Box::new(Factor(data.clone())),
        Box::new(SignalIc(data.clone())),
        Box::new(Ideas(data.clone())),
        Box::new(KgImport13f(data.clone())),
        Box::new(BookOpen(book.clone())),
        Box::new(BookStatus(book.clone(), data.clone())),
        Box::new(BookRisk(book.clone(), data.clone())),
        Box::new(Rebalance(book, data)),
    ];
    tools.into_iter().for_each(|t| k.add_tool(t));
    Ok(())
}

// ---- analytics (Low risk) ---------------------------------------------------------------------

struct Optimize(Arc<FundData>);
impl Tool for Optimize {
    fn name(&self) -> &'static str { "fund_optimize" }
    fn usage(&self) -> &'static str { "fund_optimize(dataset, method, max_weight, lookback)" }
    fn describe(&self) -> &'static str { "constrained long-only weights (equal|invvol|minvar|maxsharpe|riskparity|hrp) from the last `lookback` periods of edhec|multi|equities" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let p = self.0.panel(req(a, "dataset")?)?;
        let lb = (num_or(a, "lookback", p.ppy * 3.0)? as usize).min(p.t());
        let cfg = {
            let mut c = BtConfig::new(method(a, Method::RiskParity)?);
            c.cons = cons(a, p.n())?;
            c
        };
        let (w, cov) = backtest::target_weights(p.rows(p.t() - lb, p.t()), &cfg)?;
        let rc = optimize::risk_contrib(&w, &cov);
        let mut rows: Vec<_> = p.assets.iter().zip(w.iter().zip(&rc)).filter(|(_, (w, _))| **w > 1e-4).collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(a.1 .0));
        let mut out = format!("{} on {} ({} periods to {})\n", cfg.method.name(), a["dataset"], lb, p.dates.last().unwrap());
        for (n, (w, r)) in rows {
            out += &format!("  {:<28} weight {:>6}  risk share {:>6}\n", n, pct(*w), pct(*r));
        }
        done(out)
    }
}

struct Backtest(Arc<FundData>);
impl Tool for Backtest {
    fn name(&self) -> &'static str { "fund_backtest" }
    fn usage(&self) -> &'static str { "fund_backtest(dataset, method|all, lookback, rebalance, cost_bps, max_weight, vol_target, dd_stop)" }
    fn describe(&self) -> &'static str { "walk-forward backtest (no lookahead, drifting weights, costs); method=all compares every optimiser" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let p = self.0.panel(req(a, "dataset")?)?;
        let mut cfg = BtConfig::new(Method::EqualWeight);
        cfg.lookback = num_or(a, "lookback", if p.ppy > 100.0 { 252.0 } else { 36.0 })? as usize;
        cfg.rebalance = num_or(a, "rebalance", if p.ppy > 100.0 { 21.0 } else { 1.0 })? as usize;
        cfg.cost_bps = num_or(a, "cost_bps", 10.0)?;
        cfg.cons = cons(a, p.n())?;
        cfg.vol_target = a.get("vol_target").and_then(|v| v.parse().ok());
        cfg.dd_stop = a.get("dd_stop").and_then(|v| v.parse().ok());
        let ms: Vec<Method> = if a.get("method").map(|m| m == "all").unwrap_or(true) { Method::ALL.to_vec() } else { vec![method(a, Method::RiskParity)?] };
        let rs = backtest::compare(&p, &ms, &cfg)?;
        let mut out = format!("walk-forward backtest, {} assets, lookback {}, rebalance {}, {} bps costs\n", p.n(), cfg.lookback, cfg.rebalance, cfg.cost_bps);
        for r in rs {
            out += &format!("  {:<16} {}  turnover {:.1}%/reb\n", r.method.name(), r.metrics, r.avg_turnover * 100.0);
        }
        out += "(past performance on this sample; in-sample dataset choice is not out-of-sample evidence)";
        done(out)
    }
}

struct Factor(Arc<FundData>);
impl Tool for Factor {
    fn name(&self) -> &'static str { "fund_factor" }
    fn usage(&self) -> &'static str { "fund_factor(asset)" }
    fn describe(&self) -> &'static str { "Fama-French 3-factor attribution of an EDHEC strategy index (alpha, betas, t-stats, R2)" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let name = req(a, "asset")?;
        let e = self.0.panel("edhec")?;
        let ff = data::load_ff_monthly(&self.0.p("archive_1/F-F_Research_Data_Factors_m.csv"))?;
        let (ea, fa) = Panel::align(&e, &ff, 7);
        let j = ea.idx(name).ok_or_else(|| Error::Invalid(format!("unknown index '{name}'; choose from: {}", ea.assets.join(", "))))?;
        let r = factor::ff3(&ea.col(j), &fa)?;
        let mut out = format!("{name}: n={} months, alpha {:.2}%/yr (t {:.2}), R2 {:.2}\n", r.n, r.alpha_annual * 100.0, r.alpha_t, r.r2);
        for (n, b, t) in r.betas {
            out += &format!("  {n:<7} beta {b:>6.3} (t {t:>5.2})\n");
        }
        done(out)
    }
}

struct SignalIc(Arc<FundData>);
impl Tool for SignalIc {
    fn name(&self) -> &'static str { "fund_signal_ic" }
    fn usage(&self) -> &'static str { "fund_signal_ic()" }
    fn describe(&self) -> &'static str { "rank-IC test of the 13F super-investor hold-ratio signals against next-quarter returns" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, _: &Args) -> Result<Outcome> {
        let rows = signals::load_consensus(&self.0.p("archive_4/75_Super_Investors_13F_Aggregated_Holdings_2013_2023.csv"))?;
        let a = signals::evaluate(&rows, "hold_ratio", &|r| r.hold_ratio);
        let b = signals::evaluate(&rows, "d_hold_ratio", &|r| r.d_hold_ratio);
        done(format!("{a}\n{b}\nIC is Spearman rank correlation of the signal with the return over the quarter after disclosure."))
    }
}

fn gather_ideas(d: &FundData, top: usize, min_grade: char) -> Result<Vec<Idea>> {
    let h = signals::load_13f_recent(&d.p("archive_3/13f-holdings.csv"))?;
    let ins = signals::load_insiders(&d.p("archive_3/insider-trades.csv"))?;
    let asof = ins.iter().map(|t| t.trade_date.clone()).max().unwrap_or_default();
    let q = signals::load_quality(&d.p("archive_3/filing-quality.csv")).ok();
    Ok(signals::combine(&[signals::conviction_ideas(&h), signals::insider_ideas(&ins, &asof, 90, 100_000.0)], q.as_ref(), min_grade, top))
}

struct Ideas(Arc<FundData>);
impl Tool for Ideas {
    fn name(&self) -> &'static str { "fund_ideas" }
    fn usage(&self) -> &'static str { "fund_ideas(top, min_grade)" }
    fn describe(&self) -> &'static str { "ranked ideas from 13F conviction + insider buying, filtered by filing quality (heuristic, NOT backtested)" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let top = num_or(a, "top", 10.0)? as usize;
        let g = a.get("min_grade").and_then(|x| x.trim().chars().next()).unwrap_or('C').to_ascii_uppercase();
        let ideas = gather_ideas(&self.0, top, g)?;
        let mut out = String::from("ideas (heuristic scores; no price history in the supplied filings, so NOT backtested)\n");
        for i in ideas {
            out += &format!("  {:<6} score {:>5.2}  {}\n", i.ticker, i.score, i.reasons.join(" | "));
        }
        done(out)
    }
}

// ---- knowledge graph import --------------------------------------------------------------------

struct KgImport13f(Arc<FundData>);
impl Tool for KgImport13f {
    fn name(&self) -> &'static str { "fund_kg_import_13f" }
    fn usage(&self) -> &'static str { "fund_kg_import_13f(limit)" }
    fn describe(&self) -> &'static str { "load latest-quarter 13F holdings into the knowledge graph as (fund, holds, ticker) facts" }
    fn cap(&self) -> Cap { Cap::KgWrite }
    fn risk(&self, _: &Args) -> Risk { Risk::Medium }
    fn run(&self, k: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let limit = num_or(a, "limit", 2000.0)? as usize;
        let h = signals::load_13f_recent(&self.0.p("archive_3/13f-holdings.csv"))?;
        let latest = h.iter().map(|x| x.quarter_end.clone()).max().unwrap_or_default();
        let mut n = 0;
        for x in h.iter().filter(|x| x.quarter_end == latest).take(limit) {
            k.kg.upsert_entity(&x.fund, "fund")?;
            k.kg.upsert_entity(&x.ticker, "stock")?;
            k.kg.assert_fact(&x.fund, "holds", &x.ticker, 0.9, &format!("13F {latest}"))?;
            n += 1;
        }
        done(format!("imported {n} holdings facts for quarter {latest}"))
    }
}

// ---- the book ------------------------------------------------------------------------------------

struct BookOpen(Book);
impl Tool for BookOpen {
    fn name(&self) -> &'static str { "book_open" }
    fn usage(&self) -> &'static str { "book_open(cash)" }
    fn describe(&self) -> &'static str { "create the paper-trading book with starting cash" }
    fn cap(&self) -> Cap { Cap::Trade }
    fn risk(&self, _: &Args) -> Risk { Risk::High }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        let c = num_or(a, "cash", 1_000_000.0)?;
        self.0.open(c)?;
        done(format!("paper book opened with {c:.2} cash"))
    }
}

fn describe_book(b: &Book) -> String {
    match b.snapshot() {
        None => "no book yet".into(),
        Some(s) => {
            let mut out = format!("NAV {:.2}  cash {:.2}  return {}  drawdown {}  fills {}\n", s.nav(), s.cash, pct(s.nav() / s.initial - 1.0), pct(s.drawdown()), b.fill_count());
            for (tk, w) in s.weights() {
                let p = s.positions.iter().find(|p| p.ticker == tk).unwrap();
                out += &format!("  {:<6} {:>8} sh @ {:>8.2} (mark {:>8.2})  weight {:>6}  pnl {:+.2}\n", tk, p.qty, p.cost, p.mark, pct(w), (p.mark - p.cost) * p.qty);
            }
            out
        }
    }
}

struct BookStatus(Book, Arc<FundData>);
impl Tool for BookStatus {
    fn name(&self) -> &'static str { "book_status" }
    fn usage(&self) -> &'static str { "book_status(mark)" }
    fn describe(&self) -> &'static str { "positions, NAV, drawdown, recent fills; mark=true re-marks at the latest dataset prices" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, a: &Args) -> Result<Outcome> {
        if a.get("mark").map(|m| m == "true").unwrap_or(false) {
            self.0.mark(&self.1.prices())?;
        }
        let mut out = describe_book(&self.0);
        let f = self.0.fills(5);
        if !f.is_empty() {
            out += &format!("recent fills:\n  {}\n", f.join("\n  "));
        }
        done(out)
    }
}

struct BookRisk(Book, Arc<FundData>);
impl Tool for BookRisk {
    fn name(&self) -> &'static str { "book_risk" }
    fn usage(&self) -> &'static str { "book_risk()" }
    fn describe(&self) -> &'static str { "historical VaR/CVaR/vol/drawdown of the current weights and per-name risk contribution, plus limit headroom" }
    fn cap(&self) -> Cap { Cap::Portfolio }
    fn run(&self, _: &Kernel, _: &Ctx, _: &Args) -> Result<Outcome> {
        let s = self.0.snapshot().ok_or_else(|| Error::Invalid("no book".into()))?;
        let w = s.weights();
        if w.is_empty() {
            return done("book is all cash: no market risk");
        }
        let (panel, _) = self.1.equities()?;
        let names: Vec<&str> = w.keys().filter(|t| panel.idx(t).is_some()).map(|t| t.as_str()).collect();
        let missing: Vec<&String> = w.keys().filter(|t| panel.idx(t).is_none()).collect();
        if names.is_empty() {
            return invalid("no held ticker has price history in the dataset");
        }
        let sub = panel.select(&names)?;
        let invested: f64 = names.iter().map(|t| w[*t]).sum();
        let wv: Vec<f64> = names.iter().map(|t| w[*t]).collect();
        let r = stats::portfolio_returns(&sub.r, &wv);
        let m = stats::metrics(&r, 0.0, sub.ppy);
        let cov = stats::ledoit_wolf(&sub.r).0;
        let rc = optimize::risk_contrib(&wv.iter().map(|x| x / invested).collect::<Vec<_>>(), &cov);
        let lim = Limits::default();
        let mut out = format!("invested {} of NAV (cash {}), history {} days\n{}\n", pct(invested), pct(s.cash / s.nav()), sub.t(), m);
        for (t, c) in names.iter().zip(rc) {
            out += &format!("  {t:<6} weight {:>6}  risk share {:>6}\n", pct(w[*t]), pct(c));
        }
        out += &format!("limits: max weight {} (largest {}), min cash {}", pct(lim.max_weight), pct(w.values().cloned().fold(0.0, f64::max)), pct(lim.min_cash));
        if !missing.is_empty() {
            out += &format!("\nnot covered (no price history): {}", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "));
        }
        done(out)
    }
}

struct Rebalance(Book, Arc<FundData>);
impl Rebalance {
    /// Resolve targets (explicit or from an optimiser) and turn them into orders.
    fn prepare(&self, a: &Args) -> Result<(Vec<Order>, f64)> {
        let lim = &self.1.limits;
        if let Some(p) = a.get("prices") {
            for (t, px) in parse_map(p)? {
                self.1.set_price(&t, px);
            }
        }
        let prices = self.1.prices();
        let targets: BTreeMap<String, f64> = if let Some(t) = a.get("targets") {
            parse_map(t)?
        } else {
            let ds = a.get("dataset").map(String::as_str).unwrap_or("equities");
            let p = self.1.panel(ds)?;
            let mut cfg = BtConfig::new(method(a, Method::RiskParity)?);
            let hi = num_or(a, "max_weight", lim.max_weight)?;
            // size 2% inside the cap so fees (which lower NAV) cannot push a name over the hard limit
            let net = 1.0 - lim.min_cash - 0.01;
            cfg.cons = Constraints { lo: 0.0, hi: (hi * 0.98).max(net / p.n() as f64 + 1e-6), net };
            let lb = (num_or(a, "lookback", 252.0)? as usize).min(p.t());
            let (w, _) = backtest::target_weights(p.rows(p.t() - lb, p.t()), &cfg)?;
            p.assets.iter().cloned().zip(w).filter(|(_, w)| *w > 1e-4).collect()
        };
        let orders = self.0.plan(&targets, &prices, a.get("liquidate_rest").map(|x| x == "true").unwrap_or(false))?;
        let nav = self.0.snapshot().ok_or_else(|| Error::Invalid("no book: open one first".into()))?.nav();
        let turnover = orders.iter().map(Order::notional).sum::<f64>() / nav;
        Ok((orders, turnover))
    }
}
impl Tool for Rebalance {
    fn name(&self) -> &'static str { "book_rebalance" }
    fn usage(&self) -> &'static str { "book_rebalance(targets='AAPL=0.08,MSFT=0.08' | dataset, method, max_weight, lookback; prices, liquidate_rest)" }
    fn describe(&self) -> &'static str { "rebalance the paper book to target weights (explicit or optimiser-derived) atomically within hard limits; risk is tiered by turnover" }
    fn cap(&self) -> Cap { Cap::Trade }
    fn risk(&self, a: &Args) -> Risk {
        match self.prepare(a) {
            Ok((_, t)) if t <= 0.05 => Risk::Medium,
            Ok((_, t)) if t <= 0.25 => Risk::High,
            _ => Risk::Critical,
        }
    }
    fn run(&self, k: &Kernel, ctx: &Ctx, a: &Args) -> Result<Outcome> {
        let (orders, turnover) = self.prepare(a)?;
        if orders.is_empty() {
            return done("book already at target: no orders");
        }
        let lines = self.0.execute(&orders, &self.1.limits, &ctx.agent)?;
        let snap = self.0.snapshot().ok_or_else(|| Error::Invalid("no book".into()))?;
        let summary = format!("rebalance executed by {}: {} orders, turnover {}, NAV {:.2}", ctx.agent, orders.len(), pct(turnover), snap.nav());
        k.mem.remember(MemKind::Episodic, &summary, 0.7, &ctx.agent)?;
        done(format!("{summary}\n  {}", lines.join("\n  ")))
    }
}
