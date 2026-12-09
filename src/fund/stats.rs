//! Return statistics and risk measures.

pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() { 0.0 } else { x.iter().sum::<f64>() / x.len() as f64 }
}

pub fn std(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let m = mean(x);
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
}

pub fn skew(x: &[f64]) -> f64 {
    let (m, s) = (mean(x), std(x));
    if s == 0.0 { 0.0 } else { x.iter().map(|v| ((v - m) / s).powi(3)).sum::<f64>() / x.len() as f64 }
}

/// Excess kurtosis.
pub fn kurt(x: &[f64]) -> f64 {
    let (m, s) = (mean(x), std(x));
    if s == 0.0 { 0.0 } else { x.iter().map(|v| ((v - m) / s).powi(4)).sum::<f64>() / x.len() as f64 - 3.0 }
}

pub fn ann_return(x: &[f64], ppy: f64) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let g: f64 = x.iter().map(|r| 1.0 + r).product();
    g.powf(ppy / x.len() as f64) - 1.0
}

pub fn ann_vol(x: &[f64], ppy: f64) -> f64 {
    std(x) * ppy.sqrt()
}

/// Annualised Sharpe on excess returns over a per-period risk-free rate.
pub fn sharpe(x: &[f64], rf: f64, ppy: f64) -> f64 {
    let ex: Vec<f64> = x.iter().map(|r| r - rf).collect();
    let s = std(&ex);
    if s < 1e-12 { 0.0 } else { mean(&ex) / s * ppy.sqrt() }
}

pub fn sortino(x: &[f64], rf: f64, ppy: f64) -> f64 {
    let dd = (x.iter().map(|r| (r - rf).min(0.0).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    if dd < 1e-12 { 0.0 } else { (mean(x) - rf) / dd * ppy.sqrt() }
}

/// Drawdown series (<= 0) of the compounded wealth curve.
pub fn drawdowns(x: &[f64]) -> Vec<f64> {
    let (mut w, mut peak) = (1.0, 1.0f64);
    x.iter()
        .map(|r| {
            w *= 1.0 + r;
            peak = peak.max(w);
            w / peak - 1.0
        })
        .collect()
}

pub fn max_drawdown(x: &[f64]) -> f64 {
    drawdowns(x).into_iter().fold(0.0, f64::min)
}

fn quantile_sorted(s: &[f64], q: f64) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let pos = q * (s.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

pub fn quantile(x: &[f64], q: f64) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    quantile_sorted(&s, q)
}

/// Historical VaR at confidence `c` (e.g. 0.95), reported as a positive loss.
pub fn var_hist(x: &[f64], c: f64) -> f64 {
    -quantile(x, 1.0 - c)
}

/// Historical expected shortfall (mean loss beyond VaR), positive.
pub fn cvar_hist(x: &[f64], c: f64) -> f64 {
    let q = quantile(x, 1.0 - c);
    let tail: Vec<f64> = x.iter().copied().filter(|v| *v <= q).collect();
    -mean(&tail)
}

fn norm_ppf(p: f64) -> f64 {
    // Acklam's rational approximation
    let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    let pl = 0.02425;
    if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        -norm_ppf(1.0 - p)
    }
}

/// Cornish-Fisher (skew/kurtosis adjusted) VaR, positive loss.
pub fn var_cornish_fisher(x: &[f64], c: f64) -> f64 {
    let z = norm_ppf(1.0 - c);
    let (s, k) = (skew(x), kurt(x));
    let zcf = z + (z * z - 1.0) * s / 6.0 + (z.powi(3) - 3.0 * z) * k / 24.0 - (2.0 * z.powi(3) - 5.0 * z) * s * s / 36.0;
    -(mean(x) + zcf * std(x))
}

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub n: usize,
    pub ann_return: f64,
    pub ann_vol: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub max_dd: f64,
    pub calmar: f64,
    pub var95: f64,
    pub cvar95: f64,
    pub skew: f64,
    pub kurt: f64,
    pub worst: f64,
    pub hit_rate: f64,
}

pub fn metrics(x: &[f64], rf: f64, ppy: f64) -> Metrics {
    let dd = max_drawdown(x);
    let ar = ann_return(x, ppy);
    Metrics {
        n: x.len(),
        ann_return: ar,
        ann_vol: ann_vol(x, ppy),
        sharpe: sharpe(x, rf, ppy),
        sortino: sortino(x, rf, ppy),
        max_dd: dd,
        calmar: if dd < -1e-12 { ar / -dd } else { 0.0 },
        var95: var_hist(x, 0.95),
        cvar95: cvar_hist(x, 0.95),
        skew: skew(x),
        kurt: kurt(x),
        worst: x.iter().cloned().fold(f64::INFINITY, f64::min),
        hit_rate: x.iter().filter(|r| **r > 0.0).count() as f64 / x.len().max(1) as f64,
    }
}

impl std::fmt::Display for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ret {:>6.2}%  vol {:>5.2}%  sharpe {:>5.2}  sortino {:>5.2}  maxDD {:>6.2}%  VaR95 {:>5.2}%  CVaR95 {:>5.2}%  (n={})", self.ann_return * 100.0, self.ann_vol * 100.0, self.sharpe, self.sortino, self.max_dd * 100.0, self.var95 * 100.0, self.cvar95 * 100.0, self.n)
    }
}

/// Sample covariance (T x N rows) as a flat row-major `N x N`.
pub fn cov_matrix(rows: &[Vec<f64>]) -> Vec<f64> {
    let (t, n) = (rows.len(), rows[0].len());
    let mu: Vec<f64> = (0..n).map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / t as f64).collect();
    let mut c = vec![0.0; n * n];
    for r in rows {
        for i in 0..n {
            let di = r[i] - mu[i];
            for j in i..n {
                c[i * n + j] += di * (r[j] - mu[j]);
            }
        }
    }
    let d = (t.max(2) - 1) as f64;
    for i in 0..n {
        for j in i..n {
            c[i * n + j] /= d;
            c[j * n + i] = c[i * n + j];
        }
    }
    c
}

/// Ledoit-Wolf (2004) shrinkage of the sample covariance toward `mu * I` (`mu` = average variance).
/// Returns `(shrunk, delta)` with `delta` in `[0, 1]` the shrinkage intensity.
pub fn ledoit_wolf(rows: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let (t, n) = (rows.len(), rows[0].len());
    let s = cov_matrix(rows);
    // use the ML (1/T) covariance for the shrinkage constants, as in the paper
    let scale = (t - 1) as f64 / t as f64;
    let sm: Vec<f64> = s.iter().map(|v| v * scale).collect();
    let mu = (0..n).map(|i| sm[i * n + i]).sum::<f64>() / n as f64;
    let d2: f64 = (0..n * n).map(|k| { let (i, j) = (k / n, k % n); (sm[k] - if i == j { mu } else { 0.0 }).powi(2) }).sum();
    let m: Vec<f64> = (0..n).map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / t as f64).collect();
    let mut b2 = 0.0;
    for r in rows {
        for i in 0..n {
            for j in 0..n {
                let x = (r[i] - m[i]) * (r[j] - m[j]) - sm[i * n + j];
                b2 += x * x;
            }
        }
    }
    b2 /= (t * t) as f64;
    let delta = if d2 <= 1e-300 { 1.0 } else { (b2 / d2).min(1.0) };
    let out = (0..n * n).map(|k| { let (i, j) = (k / n, k % n); delta * if i == j { mu } else { 0.0 } + (1.0 - delta) * s[k] }).collect();
    (out, delta)
}

pub fn corr_from_cov(c: &[f64], n: usize) -> Vec<f64> {
    let sd: Vec<f64> = (0..n).map(|i| c[i * n + i].max(1e-24).sqrt()).collect();
    (0..n * n).map(|k| c[k] / (sd[k / n] * sd[k % n])).collect()
}

pub fn portfolio_returns(rows: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    rows.iter().map(|r| r.iter().zip(w).map(|(a, b)| a * b).sum()).collect()
}
