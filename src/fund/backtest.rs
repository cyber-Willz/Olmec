//! Walk-forward backtester. At each rebalance the optimiser sees only returns strictly *before* the
//! date it trades; between rebalances weights drift with returns. Net returns charge `cost_bps` on
//! turnover and credit/charge the risk-free rate on the cash/borrowed balance.

use super::data::Panel;
use super::optimize::{self, Constraints, Method};
use super::stats::{self, Metrics};
use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct BtConfig {
    pub method: Method,
    pub lookback: usize,
    /// Rebalance every this many periods.
    pub rebalance: usize,
    pub cost_bps: f64,
    pub cons: Constraints,
    /// Shrink the sample covariance (Ledoit-Wolf).
    pub shrink: bool,
    /// Shrink estimated mean returns toward the cross-sectional mean by this fraction (0 = raw, 1 = all equal).
    pub mu_shrink: f64,
    /// Risk-free rate per period (cash yield, financing cost).
    pub rf: f64,
    /// Scale exposure toward this annualised volatility (capped by `max_leverage`).
    pub vol_target: Option<f64>,
    pub max_leverage: f64,
    /// Go to cash when drawdown from peak exceeds this (e.g. 0.15) until the next rebalance after the cooldown.
    pub dd_stop: Option<f64>,
    pub dd_cooldown: usize,
}

impl BtConfig {
    pub fn new(method: Method) -> BtConfig {
        BtConfig { method, lookback: 36, rebalance: 1, cost_bps: 10.0, cons: Constraints::long_only(1.0), shrink: true, mu_shrink: 0.5, rf: 0.0, vol_target: None, max_leverage: 1.0, dd_stop: None, dd_cooldown: 3 }
    }
}

#[derive(Clone, Debug)]
pub struct BtResult {
    pub method: Method,
    pub dates: Vec<String>,
    pub net: Vec<f64>,
    pub gross: Vec<f64>,
    pub turnover: Vec<f64>,
    /// (date index in the panel, weights) at each rebalance
    pub weights: Vec<(usize, Vec<f64>)>,
    pub metrics: Metrics,
    pub avg_turnover: f64,
    pub cost_drag_annual: f64,
    pub dd_stops: usize,
}

/// Estimate inputs from `rows` and return target weights (before any vol-target overlay).
pub fn target_weights(rows: &[Vec<f64>], cfg: &BtConfig) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = rows[0].len();
    let cov = if cfg.shrink { stats::ledoit_wolf(rows).0 } else { stats::cov_matrix(rows) };
    let mut mu: Vec<f64> = (0..n).map(|j| rows.iter().map(|r| r[j] - cfg.rf).sum::<f64>() / rows.len() as f64).collect();
    let g = mu.iter().sum::<f64>() / n as f64;
    mu.iter_mut().for_each(|m| *m = (1.0 - cfg.mu_shrink) * *m + cfg.mu_shrink * g);
    Ok((optimize::solve(cfg.method, &mu, &cov, &cfg.cons)?, cov))
}

pub fn run(p: &Panel, cfg: &BtConfig) -> Result<BtResult> {
    let (t_all, n) = (p.t(), p.n());
    if cfg.lookback < n + 2 || t_all <= cfg.lookback + 1 {
        return Err(Error::Invalid(format!("not enough history: {} periods for lookback {} and {} assets", t_all, cfg.lookback, n)));
    }
    let mut w = vec![0.0; n];
    let (mut net, mut gross, mut turn, mut dates, mut weights) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut wealth, mut peak) = (1.0f64, 1.0f64);
    let (mut since, mut cooldown, mut stops) = (usize::MAX, 0usize, 0usize);
    let mut first = true;
    for t in cfg.lookback..t_all {
        let due = first || since >= cfg.rebalance;
        let mut cost = 0.0;
        let mut tov = 0.0;
        if cooldown > 0 {
            cooldown -= 1;
        }
        if due && cooldown == 0 {
            let (target, cov) = target_weights(&p.r[t - cfg.lookback..t], cfg)?;
            let mut target = target;
            if let Some(vt) = cfg.vol_target {
                let v = optimize::quad(&target, &cov).sqrt() * p.ppy.sqrt();
                let scale = if v > 1e-12 { (vt / v).min(cfg.max_leverage / target.iter().map(|x| x.abs()).sum::<f64>().max(1e-12)) } else { 1.0 };
                target.iter_mut().for_each(|x| *x *= scale);
            }
            tov = target.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum();
            cost = tov * cfg.cost_bps / 1e4;
            w = target;
            weights.push((t, w.clone()));
            since = 0;
            first = false;
        }
        since = since.saturating_add(1);
        let cash = 1.0 - w.iter().sum::<f64>();
        let pr: f64 = p.r[t].iter().zip(&w).map(|(r, x)| r * x).sum::<f64>() + cash * cfg.rf;
        let nr = pr - cost;
        gross.push(pr);
        net.push(nr);
        turn.push(tov);
        dates.push(p.dates[t].clone());
        wealth *= 1.0 + nr;
        peak = peak.max(wealth);
        // drift weights with realised returns (weights are fractions of NAV)
        let denom = 1.0 + pr;
        if denom > 1e-9 {
            w.iter_mut().zip(&p.r[t]).for_each(|(x, r)| *x *= (1.0 + r) / denom);
        }
        if let Some(stop) = cfg.dd_stop {
            if wealth / peak - 1.0 < -stop && w.iter().any(|x| x.abs() > 1e-12) {
                let sold: f64 = w.iter().map(|x| x.abs()).sum();
                w = vec![0.0; n];
                // exit cost lands on the next period
                if let Some(l) = net.last_mut() {
                    *l -= sold * cfg.cost_bps / 1e4;
                    wealth *= 1.0 - sold * cfg.cost_bps / 1e4;
                }
                cooldown = cfg.dd_cooldown;
                stops += 1;
                peak = wealth; // re-arm from the new level
            }
        }
    }
    let m = stats::metrics(&net, cfg.rf, p.ppy);
    let avg_turn = turn.iter().sum::<f64>() / turn.len() as f64;
    let cost_drag = stats::ann_return(&gross, p.ppy) - stats::ann_return(&net, p.ppy);
    Ok(BtResult { method: cfg.method, dates, net, gross, turnover: turn, weights, metrics: m, avg_turnover: avg_turn, cost_drag_annual: cost_drag, dd_stops: stops })
}

/// Run several methods with the same settings.
pub fn compare(p: &Panel, methods: &[Method], base: &BtConfig) -> Result<Vec<BtResult>> {
    methods.iter().map(|m| run(p, &BtConfig { method: *m, ..base.clone() })).collect()
}
