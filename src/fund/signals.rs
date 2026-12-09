//! Idea generation from filings, plus an evaluation harness.
//!
//! What is and is not validated:
//! * The 13F **hold-ratio** (share of tracked super-investors owning a stock) has a forward-return
//!   field in the 2013-2023 dataset, so [`evaluate`] measures its rank information coefficient (IC) by quarter.
//! * The recent 13F conviction list, the insider-buying score and the filing-quality filter have **no
//!   price history in the supplied data**, so they are heuristics that are *not* backtested here.

use super::csv::{num, Table};
use super::stats;
use crate::error::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

// ---- 13F consensus with forward returns -----------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ConsensusRow {
    pub quarter: String,
    pub ticker: String,
    pub hold_ratio: f64,
    pub d_hold_ratio: f64,
    /// Return over the quarter *after* the disclosure date: the prediction target.
    pub fwd: f64,
}

pub fn load_consensus(path: &str) -> Result<Vec<ConsensusRow>> {
    let t = Table::load(path)?;
    let (q, tk, hr, dh, fr) = (t.col("Holdings Quarter")?, t.col("Ticker")?, t.col("Investor Hold Ratio")?, t.col("Change in Investor Hold Ratio")?, t.col("Future Return")?);
    Ok(t.rows
        .iter()
        .filter_map(|r| Some(ConsensusRow { quarter: r.get(q)?.clone(), ticker: r.get(tk)?.clone(), hold_ratio: num(r.get(hr)?)?, d_hold_ratio: num(r.get(dh)?).unwrap_or(0.0), fwd: num(r.get(fr)?)? }))
        .collect())
}

fn ranks(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut r = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        (i..=j).for_each(|k| r[idx[k]] = avg);
        i = j + 1;
    }
    r
}

pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let (ra, rb) = (ranks(a), ranks(b));
    let (ma, mb) = (stats::mean(&ra), stats::mean(&rb));
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for i in 0..ra.len() {
        c += (ra[i] - ma) * (rb[i] - mb);
        va += (ra[i] - ma).powi(2);
        vb += (rb[i] - mb).powi(2);
    }
    if va <= 0.0 || vb <= 0.0 { 0.0 } else { c / (va * vb).sqrt() }
}

#[derive(Clone, Debug)]
pub struct IcReport {
    pub name: String,
    pub quarters: usize,
    pub mean_ic: f64,
    pub ic_t: f64,
    pub ic_hit_rate: f64,
    /// Mean quarterly forward return of the top decile (by signal) minus the cross-section average.
    pub top_decile_excess: f64,
    pub top_decile_t: f64,
    pub observations: usize,
}

impl std::fmt::Display for IcReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:<22} quarters {:>2}  mean IC {:>7.4}  t {:>5.2}  IC>0 {:>4.0}%  top-decile excess {:>6.2}%/qtr (t {:>5.2})  n={}", self.name, self.quarters, self.mean_ic, self.ic_t, self.ic_hit_rate * 100.0, self.top_decile_excess * 100.0, self.top_decile_t, self.observations)
    }
}

/// Cross-sectional evaluation of `signal` against next-quarter returns, quarter by quarter.
/// Forward returns are winsorised at the 1st/99th cross-sectional percentile (the file has data glitches).
pub fn evaluate(rows: &[ConsensusRow], name: &str, signal: &dyn Fn(&ConsensusRow) -> f64) -> IcReport {
    let mut by_q: BTreeMap<&str, Vec<&ConsensusRow>> = BTreeMap::new();
    rows.iter().for_each(|r| by_q.entry(r.quarter.as_str()).or_default().push(r));
    let (mut ics, mut spreads, mut obs) = (vec![], vec![], 0);
    for (_, g) in by_q {
        if g.len() < 50 {
            continue;
        }
        let f: Vec<f64> = g.iter().map(|r| r.fwd).collect();
        let (lo, hi) = (stats::quantile(&f, 0.01), stats::quantile(&f, 0.99));
        let fw: Vec<f64> = f.iter().map(|v| v.clamp(lo, hi)).collect();
        let sg: Vec<f64> = g.iter().map(|r| signal(r)).collect();
        ics.push(spearman(&sg, &fw));
        let cut = stats::quantile(&sg, 0.9);
        let top: Vec<f64> = sg.iter().zip(&fw).filter(|(s, _)| **s >= cut && **s > stats::quantile(&sg, 0.5)).map(|(_, f)| *f).collect();
        if !top.is_empty() {
            spreads.push(stats::mean(&top) - stats::mean(&fw));
        }
        obs += g.len();
    }
    let tstat = |x: &[f64]| if x.len() > 2 && stats::std(x) > 0.0 { stats::mean(x) / (stats::std(x) / (x.len() as f64).sqrt()) } else { 0.0 };
    IcReport {
        name: name.into(),
        quarters: ics.len(),
        mean_ic: stats::mean(&ics),
        ic_t: tstat(&ics),
        ic_hit_rate: ics.iter().filter(|x| **x > 0.0).count() as f64 / ics.len().max(1) as f64,
        top_decile_excess: stats::mean(&spreads),
        top_decile_t: tstat(&spreads),
        observations: obs,
    }
}

// ---- recent 13F, insiders, quality ------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Holding {
    pub fund: String,
    pub quarter_end: String,
    pub ticker: String,
    pub value_usd: f64,
    pub pct: f64,
    pub change: String,
}

pub fn load_13f_recent(path: &str) -> Result<Vec<Holding>> {
    let t = Table::load(path)?;
    let (f, q, tk, v, p, c) = (t.col("fund")?, t.col("quarter_end")?, t.col("ticker")?, t.col("value_usd")?, t.col("pct_of_portfolio")?, t.col("change")?);
    Ok(t.rows
        .iter()
        .filter_map(|r| {
            let ticker = r.get(tk)?.trim().to_string();
            (!ticker.is_empty()).then_some(())?;
            Some(Holding { fund: r.get(f)?.clone(), quarter_end: r.get(q)?.clone(), ticker, value_usd: num(r.get(v)?).unwrap_or(0.0), pct: num(r.get(p)?).unwrap_or(0.0), change: r.get(c).cloned().unwrap_or_default() })
        })
        .collect())
}

#[derive(Clone, Debug)]
pub struct Idea {
    pub ticker: String,
    pub score: f64,
    pub reasons: Vec<String>,
}

/// Latest-quarter conviction: how many tracked funds hold it, how big, and are they adding or cutting.
/// Heuristic score `ln(1+funds) + 0.5 * net_adds/funds + 0.05 * avg_pct`. Not backtested.
pub fn conviction_ideas(h: &[Holding]) -> Vec<Idea> {
    let Some(latest) = h.iter().map(|x| x.quarter_end.as_str()).max() else { return vec![] };
    let mut g: BTreeMap<&str, Vec<&Holding>> = BTreeMap::new();
    h.iter().filter(|x| x.quarter_end == latest).for_each(|x| g.entry(x.ticker.as_str()).or_default().push(x));
    let mut out: Vec<Idea> = g
        .into_iter()
        .map(|(t, v)| {
            let n = v.len() as f64;
            let adds = v.iter().filter(|x| x.change == "new" || x.change == "added").count() as f64;
            let cuts = v.iter().filter(|x| x.change == "trimmed" || x.change == "sold").count() as f64;
            let avg = stats::mean(&v.iter().map(|x| x.pct).collect::<Vec<_>>());
            Idea { ticker: t.to_string(), score: (1.0 + n).ln() + 0.5 * (adds - cuts) / n + 0.05 * avg, reasons: vec![format!("13F {latest}: held by {} funds (avg {:.1}% of portfolio), {} adding / {} cutting", v.len(), avg, adds, cuts)] }
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.ticker.cmp(&b.ticker)));
    out
}

#[derive(Clone, Debug)]
pub struct InsiderTrade {
    pub trade_date: String,
    pub ticker: String,
    pub insider: String,
    pub role: String,
    pub is_buy: bool,
    pub value: f64,
    pub planned_10b5_1: bool,
    pub mistyped: bool,
}

pub fn load_insiders(path: &str) -> Result<Vec<InsiderTrade>> {
    let t = Table::load(path)?;
    let (d, tk, who, role, ty, val, plan, note) = (t.col("trade_date")?, t.col("ticker")?, t.col("insider")?, t.col("role")?, t.col("type")?, t.col("value_usd")?, t.col("plan_10b5_1")?, t.col("data_note")?);
    Ok(t.rows
        .iter()
        .filter_map(|r| {
            Some(InsiderTrade {
                trade_date: r.get(d)?.clone(),
                ticker: r.get(tk)?.trim().to_string(),
                insider: r.get(who)?.clone(),
                role: r.get(role).cloned().unwrap_or_default(),
                is_buy: r.get(ty)? == "buy",
                value: num(r.get(val)?).unwrap_or(0.0),
                planned_10b5_1: r.get(plan).map(|x| x == "yes").unwrap_or(false),
                mistyped: r.get(note).map(|x| x.contains("mistyped")).unwrap_or(false),
            })
        })
        .collect())
}

/// Days since 1970-01-01 for an ISO date (civil-from-days inverse).
pub fn day_number(iso: &str) -> Option<i64> {
    let p: Vec<&str> = iso.get(..10)?.split('-').collect();
    let (y, m, d): (i64, i64, i64) = (p.first()?.parse().ok()?, p.get(1)?.parse().ok()?, p.get(2)?.parse().ok()?);
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    Some(era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468)
}

/// Open-market insider *buys* in the `window` days up to `asof`. Sells are ignored (mostly liquidity and
/// compensation), as are pre-planned 10b5-1 trades and rows flagged as mistyped.
/// Score = `ln(1 + $value/100k) + 0.75 * (extra distinct buyers) + 0.5 if an officer bought`. Not backtested.
pub fn insider_ideas(trades: &[InsiderTrade], asof: &str, window: i64, min_value: f64) -> Vec<Idea> {
    let Some(end) = day_number(asof) else { return vec![] };
    let mut g: BTreeMap<&str, Vec<&InsiderTrade>> = BTreeMap::new();
    for t in trades.iter().filter(|t| t.is_buy && !t.planned_10b5_1 && !t.mistyped && t.value >= min_value) {
        if let Some(d) = day_number(&t.trade_date) {
            if d <= end && d > end - window {
                g.entry(t.ticker.as_str()).or_default().push(t);
            }
        }
    }
    let mut out: Vec<Idea> = g
        .into_iter()
        .map(|(tk, v)| {
            let total: f64 = v.iter().map(|t| t.value).sum();
            let buyers: BTreeSet<&str> = v.iter().map(|t| t.insider.as_str()).collect();
            let officer = v.iter().any(|t| ["CEO", "CFO", "Chief", "President", "COO"].iter().any(|k| t.role.contains(k)));
            Idea { ticker: tk.to_string(), score: (1.0 + total / 1e5).ln() + 0.75 * (buyers.len() as f64 - 1.0) + if officer { 0.5 } else { 0.0 }, reasons: vec![format!("insider buying last {window}d: ${:.0}k by {} insiders{}", total / 1e3, buyers.len(), if officer { " (incl. officer)" } else { "" })] }
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.ticker.cmp(&b.ticker)));
    out
}

pub fn load_quality(path: &str) -> Result<BTreeMap<String, char>> {
    let t = Table::load(path)?;
    let (tk, g) = (t.col("ticker")?, t.col("grade")?);
    Ok(t.rows.iter().filter_map(|r| Some((r.get(tk)?.trim().to_string(), r.get(g)?.trim().chars().next()?))).collect())
}

/// Merge idea lists: z-score each list, add scores, require the filing-quality grade to be at least
/// `min_grade` (A best) when known. Tickers in more than one list get a confluence bonus.
pub fn combine(lists: &[Vec<Idea>], quality: Option<&BTreeMap<String, char>>, min_grade: char, top: usize) -> Vec<Idea> {
    let mut acc: BTreeMap<String, Idea> = BTreeMap::new();
    let mut hits: BTreeMap<String, usize> = BTreeMap::new();
    for l in lists.iter().filter(|l| l.len() > 1) {
        let s: Vec<f64> = l.iter().map(|i| i.score).collect();
        let (m, sd) = (stats::mean(&s), stats::std(&s).max(1e-9));
        for i in l {
            let e = acc.entry(i.ticker.clone()).or_insert(Idea { ticker: i.ticker.clone(), score: 0.0, reasons: vec![] });
            e.score += (i.score - m) / sd;
            e.reasons.extend(i.reasons.iter().cloned());
            *hits.entry(i.ticker.clone()).or_default() += 1;
        }
    }
    let mut out: Vec<Idea> = acc
        .into_values()
        .filter_map(|mut i| {
            if let Some(q) = quality {
                if let Some(g) = q.get(&i.ticker) {
                    if *g > min_grade {
                        return None;
                    }
                    i.reasons.push(format!("filing quality {g}"));
                }
            }
            let n = hits[&i.ticker];
            if n > 1 {
                i.score += 1.0 * (n - 1) as f64;
                i.reasons.push("confluence across sources".into());
            }
            Some(i)
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.ticker.cmp(&b.ticker)));
    out.truncate(top);
    out
}

// ---- ETF screen ------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Etf {
    pub isin: String,
    pub name: String,
    pub ter: f64,
    pub vol5: f64,
    pub ret_per_risk5: f64,
    pub size_m: f64,
}

/// Low-cost, liquid ETFs ranked by 5-year return per unit of risk.
pub fn etf_screen(path: &str, max_ter: f64, min_size_m: f64, top: usize) -> Result<Vec<Etf>> {
    let t = Table::load(path)?;
    let (i, n, ter, v, rr, sz) = (t.col("isin")?, t.col("name")?, t.col("ter")?, t.col("fiveYearVolatilityCUR")?, t.col("fiveYearReturnPerRiskCUR")?, t.col("fundSizeMillions")?);
    let mut out: Vec<Etf> = t
        .rows
        .iter()
        .filter_map(|r| {
            let e = Etf { isin: r.get(i)?.clone(), name: r.get(n)?.clone(), ter: num(r.get(ter)?)?, vol5: num(r.get(v)?)?, ret_per_risk5: num(r.get(rr)?)?, size_m: num(r.get(sz)?).unwrap_or(0.0) };
            (e.ter <= max_ter && e.size_m >= min_size_m).then_some(e)
        })
        .collect();
    out.sort_by(|a, b| b.ret_per_risk5.total_cmp(&a.ret_per_risk5).then(a.isin.cmp(&b.isin)));
    out.truncate(top);
    if out.is_empty() {
        return Err(Error::Invalid("no ETFs pass the screen".into()));
    }
    Ok(out)
}
