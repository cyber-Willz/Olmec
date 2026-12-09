//! Portfolio construction. All solvers take a flat row-major covariance `n x n` and box bounds
//! `lo <= w <= hi` with a budget `sum(w) = target` (1 for long-only, the net exposure for long/short).
//!
//! The convex programs (min-variance, mean-variance, style analysis) use accelerated projected
//! gradient (FISTA) with an exact projection onto the box-and-budget set, so constraints are always
//! satisfied. Max-Sharpe is a sweep of the risk-aversion parameter, taking the best in-sample Sharpe.

use crate::error::{Error, Result};

pub fn matvec(a: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..n).map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum()).collect()
}

pub fn quad(w: &[f64], cov: &[f64]) -> f64 {
    matvec(cov, w).iter().zip(w).map(|(a, b)| a * b).sum()
}

/// Euclidean projection of `v` onto `{w : lo <= w <= hi, sum w = target}` (bisection on the multiplier).
pub fn project(v: &[f64], lo: &[f64], hi: &[f64], target: f64) -> Vec<f64> {
    let (slo, shi): (f64, f64) = (lo.iter().sum(), hi.iter().sum());
    let target = target.clamp(slo, shi);
    let f = |l: f64| -> f64 { v.iter().zip(lo.iter().zip(hi)).map(|(x, (a, b))| (x - l).clamp(*a, *b)).sum::<f64>() - target };
    let (mut a, mut b) = (-1e6, 1e6);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if f(m) > 0.0 { a = m } else { b = m }
    }
    let l = 0.5 * (a + b);
    v.iter().zip(lo.iter().zip(hi)).map(|(x, (a, b))| (x - l).clamp(*a, *b)).collect()
}

/// min `0.5 w'Hw - c'w` over the box/budget set.
pub fn qp(h: &[f64], c: &[f64], lo: &[f64], hi: &[f64], target: f64) -> Vec<f64> {
    let n = c.len();
    let lip = (0..n).map(|i| (0..n).map(|j| h[i * n + j].abs()).sum::<f64>()).fold(1e-12, f64::max);
    let step = 1.0 / lip;
    let mut w = project(&vec![target / n as f64; n], lo, hi, target);
    let (mut y, mut t) = (w.clone(), 1.0f64);
    for _ in 0..5000 {
        let g = matvec(h, &y);
        let z: Vec<f64> = (0..n).map(|i| y[i] - step * (g[i] - c[i])).collect();
        let wn = project(&z, lo, hi, target);
        let tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let yn: Vec<f64> = (0..n).map(|i| wn[i] + (t - 1.0) / tn * (wn[i] - w[i])).collect();
        let diff: f64 = wn.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        w = wn;
        y = yn;
        t = tn;
        if diff < 1e-13 {
            break;
        }
    }
    w
}

pub fn min_variance(cov: &[f64], lo: &[f64], hi: &[f64], target: f64) -> Vec<f64> {
    qp(cov, &vec![0.0; lo.len()], lo, hi, target)
}

/// Mean-variance utility `mu'w - gamma/2 w'Sigma w`.
pub fn mean_variance(mu: &[f64], cov: &[f64], gamma: f64, lo: &[f64], hi: &[f64], target: f64) -> Vec<f64> {
    let h: Vec<f64> = cov.iter().map(|v| v * gamma).collect();
    qp(&h, mu, lo, hi, target)
}

/// Best in-sample Sharpe over a log grid of risk aversions. `mu` must be excess returns.
pub fn max_sharpe(mu: &[f64], cov: &[f64], lo: &[f64], hi: &[f64], target: f64) -> Vec<f64> {
    let n = mu.len();
    let g0 = (mu.iter().map(|m| m.abs()).sum::<f64>() / n as f64).max(1e-12) / ((0..n).map(|i| cov[i * n + i]).sum::<f64>() / n as f64).max(1e-18);
    let mut best: Option<(f64, Vec<f64>)> = None;
    for k in 0..28 {
        let gamma = g0 * 10f64.powf(-2.0 + 5.0 * k as f64 / 27.0);
        let w = mean_variance(mu, cov, gamma, lo, hi, target);
        let (m, v) = (w.iter().zip(mu).map(|(a, b)| a * b).sum::<f64>(), quad(&w, cov));
        let s = if v > 1e-24 { m / v.sqrt() } else { f64::NEG_INFINITY };
        if best.as_ref().map(|b| s > b.0).unwrap_or(true) {
            best = Some((s, w));
        }
    }
    best.unwrap().1
}

/// Risk contributions as fractions of portfolio variance (sum to 1).
pub fn risk_contrib(w: &[f64], cov: &[f64]) -> Vec<f64> {
    let m = matvec(cov, w);
    let v: f64 = w.iter().zip(&m).map(|(a, b)| a * b).sum();
    if v.abs() < 1e-30 { vec![0.0; w.len()] } else { w.iter().zip(&m).map(|(a, b)| a * b / v).collect() }
}

/// Equal-risk-contribution (long-only) weights: minimise `0.5 w'Σw - (1/n) Σ ln w_i` by cyclical
/// coordinate descent (each coordinate has a closed-form positive root), then normalise to sum 1.
/// The ERC solution is the minimiser's direction because the objective's scale only rescales `w`.
pub fn risk_parity(cov: &[f64]) -> Vec<f64> {
    let n = (cov.len() as f64).sqrt() as usize;
    let b = 1.0 / n as f64;
    let mut w: Vec<f64> = (0..n).map(|i| 1.0 / (n as f64 * cov[i * n + i].max(1e-24).sqrt())).collect();
    for _ in 0..10_000 {
        let mut diff = 0.0f64;
        for i in 0..n {
            let sii = cov[i * n + i].max(1e-24);
            // c = sum_{j != i} cov_ij w_j ;  solve sii*x^2 + c*x - b = 0 for x > 0
            let c: f64 = (0..n).filter(|&j| j != i).map(|j| cov[i * n + j] * w[j]).sum();
            let x = (-c + (c * c + 4.0 * sii * b).sqrt()) / (2.0 * sii);
            diff = diff.max((x - w[i]).abs() / x.max(1e-300));
            w[i] = x;
        }
        if diff < 1e-13 {
            break;
        }
    }
    let s: f64 = w.iter().sum();
    w.iter().map(|x| x / s).collect()
}

/// Hierarchical risk parity (Lopez de Prado): single-linkage clustering on correlation distance,
/// leaf ordering, then recursive bisection by inverse-variance cluster risk.
pub fn hrp(cov: &[f64]) -> Vec<f64> {
    let n = (cov.len() as f64).sqrt() as usize;
    if n == 1 {
        return vec![1.0];
    }
    let corr = super::stats::corr_from_cov(cov, n);
    let dist = |i: usize, j: usize| (0.5 * (1.0 - corr[i * n + j]).max(0.0)).sqrt();
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > 1 {
        let (mut bi, mut bj, mut bd) = (0, 1, f64::INFINITY);
        for a in 0..clusters.len() {
            for b in a + 1..clusters.len() {
                let d = clusters[a].iter().flat_map(|&i| clusters[b].iter().map(move |&j| (i, j))).map(|(i, j)| dist(i, j)).fold(f64::INFINITY, f64::min);
                if d < bd {
                    (bi, bj, bd) = (a, b, d);
                }
            }
        }
        let b = clusters.remove(bj);
        clusters[bi].extend(b);
    }
    let order = clusters.pop().unwrap();
    let cluster_var = |items: &[usize]| -> f64 {
        let iv: Vec<f64> = items.iter().map(|&i| 1.0 / cov[i * n + i].max(1e-24)).collect();
        let s: f64 = iv.iter().sum();
        let w: Vec<f64> = iv.iter().map(|x| x / s).collect();
        let mut v = 0.0;
        for (a, &i) in items.iter().enumerate() {
            for (b, &j) in items.iter().enumerate() {
                v += w[a] * w[b] * cov[i * n + j];
            }
        }
        v
    };
    let mut w = vec![1.0; n];
    let mut stack = vec![order];
    while let Some(c) = stack.pop() {
        if c.len() < 2 {
            continue;
        }
        let (l, r) = c.split_at(c.len() / 2);
        let (vl, vr) = (cluster_var(l), cluster_var(r));
        let alpha = 1.0 - vl / (vl + vr);
        l.iter().for_each(|&i| w[i] *= alpha);
        r.iter().for_each(|&i| w[i] *= 1.0 - alpha);
        stack.push(l.to_vec());
        stack.push(r.to_vec());
    }
    w
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    EqualWeight,
    InverseVol,
    MinVariance,
    MaxSharpe,
    RiskParity,
    Hrp,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        match s.trim().to_lowercase().replace(['-', '_', ' '], "").as_str() {
            "equal" | "equalweight" | "ew" | "1/n" => Some(Method::EqualWeight),
            "invvol" | "inversevol" | "inversevolatility" | "iv" => Some(Method::InverseVol),
            "minvar" | "minvariance" | "gmv" | "minimumvariance" => Some(Method::MinVariance),
            "maxsharpe" | "sharpe" | "tangency" | "ms" => Some(Method::MaxSharpe),
            "riskparity" | "erc" | "rp" => Some(Method::RiskParity),
            "hrp" => Some(Method::Hrp),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Method::EqualWeight => "equal-weight",
            Method::InverseVol => "inverse-vol",
            Method::MinVariance => "min-variance",
            Method::MaxSharpe => "max-sharpe",
            Method::RiskParity => "risk-parity",
            Method::Hrp => "hrp",
        }
    }
    pub const ALL: [Method; 6] = [Method::EqualWeight, Method::InverseVol, Method::MinVariance, Method::MaxSharpe, Method::RiskParity, Method::Hrp];
}

#[derive(Clone, Debug)]
pub struct Constraints {
    pub lo: f64,
    pub hi: f64,
    /// Budget `sum(w)`: 1.0 long-only fully invested; lower for a cash buffer; any value for long/short net exposure.
    pub net: f64,
}

impl Constraints {
    pub fn long_only(hi: f64) -> Constraints {
        Constraints { lo: 0.0, hi, net: 1.0 }
    }
}

/// Weights for `method`. `mu` are expected excess returns per period (used only by max-Sharpe).
pub fn solve(method: Method, mu: &[f64], cov: &[f64], c: &Constraints) -> Result<Vec<f64>> {
    let n = mu.len();
    if n == 0 || cov.len() != n * n {
        return Err(Error::Invalid("optimiser: dimension mismatch".into()));
    }
    let (lo, hi) = (vec![c.lo; n], vec![c.hi; n]);
    if c.lo * n as f64 > c.net + 1e-9 || c.hi * (n as f64) < c.net - 1e-9 {
        return Err(Error::Invalid(format!("infeasible: {n} assets cannot satisfy bounds [{}, {}] with budget {}", c.lo, c.hi, c.net)));
    }
    let long_only = c.lo >= 0.0;
    let raw = match method {
        Method::EqualWeight => vec![c.net / n as f64; n],
        Method::InverseVol => {
            let iv: Vec<f64> = (0..n).map(|i| 1.0 / cov[i * n + i].max(1e-24).sqrt()).collect();
            let s: f64 = iv.iter().sum();
            iv.iter().map(|x| x / s * c.net).collect()
        }
        Method::MinVariance => min_variance(cov, &lo, &hi, c.net),
        Method::MaxSharpe => max_sharpe(mu, cov, &lo, &hi, c.net),
        Method::RiskParity | Method::Hrp => {
            if !long_only {
                return Err(Error::Invalid(format!("{} is long-only", method.name())));
            }
            let w = if method == Method::Hrp { hrp(cov) } else { risk_parity(cov) };
            w.iter().map(|x| x * c.net).collect()
        }
    };
    // Bounds can bind for the heuristic methods: project back (exact for the convex ones).
    Ok(project(&raw, &lo, &hi, c.net))
}
