//! Regression-based attribution: OLS, Fama-French 3-factor, and constrained style analysis.

use super::optimize;
use crate::error::{Error, Result};

/// Solve `A x = b` (A is `k x k`, row-major) by Gaussian elimination with partial pivoting.
pub fn solve_linear(a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    let k = b.len();
    let mut m: Vec<Vec<f64>> = (0..k).map(|i| { let mut r = a[i * k..(i + 1) * k].to_vec(); r.push(b[i]); r }).collect();
    for c in 0..k {
        let p = (c..k).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs())).unwrap();
        if m[p][c].abs() < 1e-14 {
            return Err(Error::Invalid("singular system (collinear regressors?)".into()));
        }
        m.swap(c, p);
        for r in 0..k {
            if r != c {
                let f = m[r][c] / m[c][c];
                for j in c..=k {
                    m[r][j] -= f * m[c][j];
                }
            }
        }
    }
    Ok((0..k).map(|i| m[i][k] / m[i][i]).collect())
}

#[derive(Clone, Debug)]
pub struct OlsFit {
    /// `[intercept, b1, b2, ...]`
    pub coef: Vec<f64>,
    pub t: Vec<f64>,
    pub r2: f64,
    pub resid_std: f64,
}

/// OLS with intercept. `x` is `T x k`.
pub fn ols(y: &[f64], x: &[Vec<f64>]) -> Result<OlsFit> {
    let (t, k) = (y.len(), x[0].len() + 1);
    if t <= k {
        return Err(Error::Invalid("too few observations for the regression".into()));
    }
    let row = |i: usize| -> Vec<f64> { std::iter::once(1.0).chain(x[i].iter().copied()).collect() };
    let mut xtx = vec![0.0; k * k];
    let mut xty = vec![0.0; k];
    for i in 0..t {
        let r = row(i);
        for a in 0..k {
            xty[a] += r[a] * y[i];
            for b in 0..k {
                xtx[a * k + b] += r[a] * r[b];
            }
        }
    }
    let coef = solve_linear(&xtx, &xty)?;
    let resid: Vec<f64> = (0..t).map(|i| y[i] - row(i).iter().zip(&coef).map(|(a, b)| a * b).sum::<f64>()).collect();
    let sse: f64 = resid.iter().map(|e| e * e).sum();
    let ybar = y.iter().sum::<f64>() / t as f64;
    let sst: f64 = y.iter().map(|v| (v - ybar).powi(2)).sum();
    let s2 = sse / (t - k) as f64;
    let mut tstat = vec![0.0; k];
    for a in 0..k {
        let mut e = vec![0.0; k];
        e[a] = 1.0;
        let inv_col = solve_linear(&xtx, &e)?;
        let se = (s2 * inv_col[a]).sqrt();
        tstat[a] = if se > 0.0 { coef[a] / se } else { 0.0 };
    }
    Ok(OlsFit { coef, t: tstat, r2: if sst > 0.0 { 1.0 - sse / sst } else { 0.0 }, resid_std: s2.sqrt() })
}

#[derive(Clone, Debug)]
pub struct FactorAttribution {
    pub alpha_annual: f64,
    pub alpha_t: f64,
    pub betas: Vec<(String, f64, f64)>,
    pub r2: f64,
    pub n: usize,
}

/// Regress excess returns `y - RF` on `Mkt-RF, SMB, HML`. `ff` must be aligned to `y` (same months).
pub fn ff3(y: &[f64], ff: &super::data::Panel) -> Result<FactorAttribution> {
    if y.len() != ff.t() {
        return Err(Error::Invalid("series and factors are not aligned".into()));
    }
    let rf = ff.idx("RF").ok_or_else(|| Error::Invalid("no RF column".into()))?;
    let names = ["Mkt-RF", "SMB", "HML"];
    let ix: Vec<usize> = names.iter().map(|n| ff.idx(n).ok_or_else(|| Error::Invalid(format!("no {n} column")))).collect::<Result<_>>()?;
    let ye: Vec<f64> = y.iter().zip(&ff.r).map(|(a, r)| a - r[rf]).collect();
    let x: Vec<Vec<f64>> = ff.r.iter().map(|r| ix.iter().map(|&i| r[i]).collect()).collect();
    let f = ols(&ye, &x)?;
    Ok(FactorAttribution { alpha_annual: f.coef[0] * ff.ppy, alpha_t: f.t[0], betas: names.iter().enumerate().map(|(i, n)| (n.to_string(), f.coef[i + 1], f.t[i + 1])).collect(), r2: f.r2, n: y.len() })
}

/// Sharpe style analysis: weights `w >= 0, sum w = 1` minimising `|| y - X w ||^2`.
pub fn style_analysis(y: &[f64], x: &[Vec<f64>]) -> Vec<f64> {
    let (t, k) = (y.len() as f64, x[0].len());
    let mut h = vec![0.0; k * k];
    let mut c = vec![0.0; k];
    for (yi, r) in y.iter().zip(x) {
        for a in 0..k {
            c[a] += r[a] * yi / t;
            for b in 0..k {
                h[a * k + b] += r[a] * r[b] / t;
            }
        }
    }
    optimize::qp(&h, &c, &vec![0.0; k], &vec![1.0; k], 1.0)
}
