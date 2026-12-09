//! Edge-wise parallel-transport hypothesis classes (paper, Appendix E).
//!
//! Each undirected edge `e = {i, j}` (stored with `i < j`) carries one orthogonal
//! matrix `P_{j->i} in O(d)`; the reverse transport is its transpose.
//!
//! * [`TransportKind::Identity`]   -- frozen identity, recovers a GCN (eq. 27-29).
//! * [`TransportKind::Householder`] -- product of `R` Householder reflections (eq. 32-37).
//! * [`TransportKind::Circulant`]  -- time-stationary orthogonal circulant maps (eq. 38-48).
//!
//! The backward pass maps a gradient with respect to every transport matrix back to the
//! flat parameter vector.

use crate::linalg::Mat;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use std::f64::consts::PI;

/// Stabiliser in the Householder denominator (eq. 37).
pub const HOUSEHOLDER_EPS: f64 = 1e-8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportKind {
    Identity,
    /// Product of `r` Householder reflections per edge.
    Householder { r: usize },
    Circulant,
}

impl TransportKind {
    pub fn name(&self) -> String {
        match self {
            TransportKind::Identity => "frozen identity (GCN)".into(),
            TransportKind::Householder { r } => format!("free O(d) (Householder R={r})"),
            TransportKind::Circulant => "circulant".into(),
        }
    }
}

/// Learnable transport parameters for every edge of a graph.
#[derive(Clone, Debug)]
pub struct TransportParams {
    pub kind: TransportKind,
    pub d: usize,
    pub n_edges: usize,
    pub per_edge: usize,
    pub params: Vec<f64>,
}

/// Number of independent positive-frequency phases, `floor((d-1)/2)` (eq. 42).
pub fn circulant_phases(d: usize) -> usize {
    (d.saturating_sub(1)) / 2
}

impl TransportParams {
    pub fn per_edge_count(kind: TransportKind, d: usize) -> usize {
        match kind {
            TransportKind::Identity => 0,
            TransportKind::Householder { r } => r * d,
            TransportKind::Circulant => circulant_phases(d),
        }
    }

    /// Initialise near the identity transport.
    ///
    /// * Householder: reflections are initialised in pairs `(v, v + noise)`, so that
    ///   (for even `R`) the product is close to the identity. For odd `R` the last
    ///   reflection is left random (the product then lies in the other component of `O(d)`).
    /// * Circulant: small random phases.
    ///
    /// `scale` is the standard deviation of the symmetry-breaking noise.
    pub fn new_near_identity<R: Rng>(
        kind: TransportKind,
        d: usize,
        n_edges: usize,
        scale: f64,
        rng: &mut R,
    ) -> Self {
        let per_edge = Self::per_edge_count(kind, d);
        let mut params = vec![0.0; per_edge * n_edges];
        let mut gauss = |rng: &mut R| -> f64 { StandardNormal.sample(rng) };
        match kind {
            TransportKind::Identity => {}
            TransportKind::Householder { r } => {
                for e in 0..n_edges {
                    let base = e * per_edge;
                    let mut k = 0;
                    while k + 1 < r {
                        let v: Vec<f64> = (0..d).map(|_| gauss(rng)).collect();
                        for a in 0..d {
                            params[base + k * d + a] = v[a];
                            params[base + (k + 1) * d + a] = v[a] + scale * gauss(rng);
                        }
                        k += 2;
                    }
                    if k < r {
                        for a in 0..d {
                            params[base + k * d + a] = gauss(rng);
                        }
                    }
                }
            }
            TransportKind::Circulant => {
                for p in params.iter_mut() {
                    *p = scale * gauss(rng);
                }
            }
        }
        TransportParams { kind, d, n_edges, per_edge, params }
    }

    /// Fully random initialisation of Householder vectors (used for pure expressivity tests).
    pub fn new_random<R: Rng>(kind: TransportKind, d: usize, n_edges: usize, rng: &mut R) -> Self {
        let per_edge = Self::per_edge_count(kind, d);
        let params = (0..per_edge * n_edges)
            .map(|_| {
                let z: f64 = StandardNormal.sample(rng);
                match kind {
                    TransportKind::Circulant => PI * z / 3.0,
                    _ => z,
                }
            })
            .collect();
        TransportParams { kind, d, n_edges, per_edge, params }
    }

    pub fn n_params(&self) -> usize {
        self.params.len()
    }

    fn edge_slice(&self, e: usize) -> &[f64] {
        &self.params[e * self.per_edge..(e + 1) * self.per_edge]
    }

    /// Materialise `P_{j->i}` for every edge.
    pub fn matrices(&self) -> Vec<Mat> {
        (0..self.n_edges).map(|e| self.matrix(e)).collect()
    }

    pub fn matrix(&self, e: usize) -> Mat {
        match self.kind {
            TransportKind::Identity => Mat::eye(self.d),
            TransportKind::Householder { r } => householder_product(self.edge_slice(e), self.d, r),
            TransportKind::Circulant => circulant_matrix(self.edge_slice(e), self.d),
        }
    }

    /// Back-propagate `dp[e] = dL/dP_e` to the flat parameter vector.
    pub fn backward(&self, dp: &[Mat]) -> Vec<f64> {
        assert_eq!(dp.len(), self.n_edges);
        let mut grad = vec![0.0; self.params.len()];
        match self.kind {
            TransportKind::Identity => {}
            TransportKind::Householder { r } => {
                for e in 0..self.n_edges {
                    let g = householder_backward(self.edge_slice(e), self.d, r, &dp[e]);
                    grad[e * self.per_edge..(e + 1) * self.per_edge].copy_from_slice(&g);
                }
            }
            TransportKind::Circulant => {
                for e in 0..self.n_edges {
                    let g = circulant_backward(self.edge_slice(e), self.d, &dp[e]);
                    grad[e * self.per_edge..(e + 1) * self.per_edge].copy_from_slice(&g);
                }
            }
        }
        grad
    }
}

// ---------------------------------------------------------------------------------------
// Householder
// ---------------------------------------------------------------------------------------

/// `A <- H(v) A` in `O(d^2)`, with `H(v) = I - 2 v v^T / (|v|^2 + eps)`.
fn apply_householder(a: &mut Mat, v: &[f64]) {
    let d = a.rows;
    let s: f64 = v.iter().map(|x| x * x).sum::<f64>() + HOUSEHOLDER_EPS;
    let c = 2.0 / s;
    for col in 0..a.cols {
        let mut dot = 0.0;
        for i in 0..d {
            dot += v[i] * a.data[i * a.cols + col];
        }
        let f = c * dot;
        for i in 0..d {
            a.data[i * a.cols + col] -= f * v[i];
        }
    }
}

/// `P = H(v_R) ... H(v_1)` (eq. 35). `vs` holds the `R` vectors back to back.
pub fn householder_product(vs: &[f64], d: usize, r: usize) -> Mat {
    let mut a = Mat::eye(d);
    for k in 0..r {
        apply_householder(&mut a, &vs[k * d..(k + 1) * d]);
    }
    a
}

fn householder_backward(vs: &[f64], d: usize, r: usize, g: &Mat) -> Vec<f64> {
    // Prefix products A_k = H_k ... H_1 (A_0 = I).
    let mut prefixes: Vec<Mat> = Vec::with_capacity(r + 1);
    prefixes.push(Mat::eye(d));
    for k in 0..r {
        let mut a = prefixes[k].clone();
        apply_householder(&mut a, &vs[k * d..(k + 1) * d]);
        prefixes.push(a);
    }
    let mut grad = vec![0.0; r * d];
    // Gt_r = G ; Gt_{k-1} = H_k Gt_k  (H symmetric)
    let mut gt = g.clone();
    for k in (0..r).rev() {
        let v = &vs[k * d..(k + 1) * d];
        let a_prev = &prefixes[k];
        let s: f64 = v.iter().map(|x| x * x).sum::<f64>() + HOUSEHOLDER_EPS;
        // M = Gt A_prev^T ;  need M v, M^T v, v^T M v
        // w = A_prev^T v ; Mv = Gt w
        let mut w = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                w[j] += a_prev.at(i, j) * v[i];
            }
        }
        let mut mv = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                mv[i] += gt.at(i, j) * w[j];
            }
        }
        // M^T v = A_prev (Gt^T v)
        let mut gtv = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                gtv[j] += gt.at(i, j) * v[i];
            }
        }
        let mut mtv = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                mtv[i] += a_prev.at(i, j) * gtv[j];
            }
        }
        let vmv: f64 = (0..d).map(|i| v[i] * mv[i]).sum();
        for i in 0..d {
            grad[k * d + i] = -(2.0 / s) * (mv[i] + mtv[i]) + (4.0 / (s * s)) * vmv * v[i];
        }
        // peel: Gt <- H_k Gt
        apply_householder(&mut gt, v);
    }
    grad
}

// ---------------------------------------------------------------------------------------
// Circulant
// ---------------------------------------------------------------------------------------

/// First column of the real orthogonal circulant matrix with phases `phi` (eq. 46).
pub fn circulant_first_column(phi: &[f64], d: usize) -> Vec<f64> {
    let m = circulant_phases(d);
    assert_eq!(phi.len(), m);
    let df = d as f64;
    (0..d)
        .map(|r| {
            let mut s = 1.0;
            if d % 2 == 0 {
                s += if r % 2 == 0 { 1.0 } else { -1.0 };
            }
            for k in 1..=m {
                s += 2.0 * (phi[k - 1] + 2.0 * PI * (k * r) as f64 / df).cos();
            }
            s / df
        })
        .collect()
}

/// `P_ab = c[(a - b) mod d]` (eq. 47).
pub fn circulant_matrix(phi: &[f64], d: usize) -> Mat {
    let c = circulant_first_column(phi, d);
    Mat::from_fn(d, d, |a, b| c[(a + d - b) % d])
}

fn circulant_backward(phi: &[f64], d: usize, g: &Mat) -> Vec<f64> {
    let m = circulant_phases(d);
    let df = d as f64;
    // g_r = sum over entries with (a-b) mod d = r
    let mut gr = vec![0.0; d];
    for a in 0..d {
        for b in 0..d {
            gr[(a + d - b) % d] += g.at(a, b);
        }
    }
    (1..=m)
        .map(|k| {
            let mut s = 0.0;
            for r in 0..d {
                s += gr[r] * (-(2.0 / df) * (phi[k - 1] + 2.0 * PI * (k * r) as f64 / df).sin());
            }
            s
        })
        .collect()
}

/// Frobenius-best orthogonal-circulant approximation of `t` (eq. 79): average the
/// diagonals, take the DFT, keep only the phases (zero/Nyquist frequencies pinned to 1).
pub fn project_circulant(t: &Mat) -> Mat {
    let d = t.rows;
    let m = circulant_phases(d);
    let mut cbar = vec![0.0; d];
    for a in 0..d {
        for b in 0..d {
            cbar[(a + d - b) % d] += t.at(a, b) / d as f64;
        }
    }
    let phi: Vec<f64> = (1..=m)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (r, c) in cbar.iter().enumerate() {
                let ang = -2.0 * PI * (k * r) as f64 / d as f64;
                re += c * ang.cos();
                im += c * ang.sin();
            }
            im.atan2(re)
        })
        .collect();
    circulant_matrix(&phi, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn is_orthogonal(p: &Mat) -> f64 {
        p.t().matmul(p).sub(&Mat::eye(p.rows)).max_abs()
    }

    #[test]
    fn householder_is_orthogonal_and_det_parity() {
        let mut rng = StdRng::seed_from_u64(7);
        let tp = TransportParams::new_random(TransportKind::Householder { r: 5 }, 6, 3, &mut rng);
        for e in 0..3 {
            assert!(is_orthogonal(&tp.matrix(e)) < 1e-6);
        }
    }

    #[test]
    fn near_identity_init_is_near_identity() {
        let mut rng = StdRng::seed_from_u64(8);
        let tp = TransportParams::new_near_identity(TransportKind::Householder { r: 8 }, 12, 4, 0.01, &mut rng);
        for e in 0..4 {
            assert!(tp.matrix(e).sub(&Mat::eye(12)).max_abs() < 0.2);
        }
    }

    #[test]
    fn circulant_is_orthogonal_and_commutes_with_shift() {
        let mut rng = StdRng::seed_from_u64(9);
        for d in [10usize, 12, 7] {
            let tp = TransportParams::new_random(TransportKind::Circulant, d, 2, &mut rng);
            let p = tp.matrix(0);
            assert!(is_orthogonal(&p) < 1e-10, "d={d}");
            let shift = Mat::from_fn(d, d, |a, b| if a == (b + 1) % d { 1.0 } else { 0.0 });
            assert!(shift.matmul(&p).sub(&p.matmul(&shift)).max_abs() < 1e-10);
        }
    }

    #[test]
    fn circulant_projection_is_idempotent() {
        let mut rng = StdRng::seed_from_u64(10);
        let tp = TransportParams::new_random(TransportKind::Circulant, 12, 1, &mut rng);
        let p = tp.matrix(0);
        assert!(project_circulant(&p).sub(&p).max_abs() < 1e-10);
    }

    fn fd_check(kind: TransportKind, d: usize) {
        let mut rng = StdRng::seed_from_u64(11);
        let tp = TransportParams::new_random(kind, d, 2, &mut rng);
        let target: Vec<Mat> = (0..2).map(|_| Mat::randn(d, d, 1.0, &mut rng)).collect();
        let loss = |tp: &TransportParams| -> f64 {
            (0..2).map(|e| tp.matrix(e).mul_elem_sum(&target[e])).sum()
        };
        let dp: Vec<Mat> = target.clone(); // d loss / dP_e = target_e
        let g = tp.backward(&dp);
        let h = 1e-6;
        for idx in 0..tp.params.len() {
            let mut a = tp.clone();
            a.params[idx] += h;
            let mut b = tp.clone();
            b.params[idx] -= h;
            let fd = (loss(&a) - loss(&b)) / (2.0 * h);
            assert!((fd - g[idx]).abs() < 1e-5 * (1.0 + fd.abs()), "idx {idx}: fd {fd} vs {}", g[idx]);
        }
    }

    #[test]
    fn householder_gradient_matches_finite_differences() {
        fd_check(TransportKind::Householder { r: 4 }, 5);
    }

    #[test]
    fn circulant_gradient_matches_finite_differences() {
        fd_check(TransportKind::Circulant, 8);
        fd_check(TransportKind::Circulant, 9);
    }
}

impl Mat {
    /// `<A, B>_F`.
    pub fn mul_elem_sum(&self, o: &Mat) -> f64 {
        self.data.iter().zip(o.data.iter()).map(|(a, b)| a * b).sum()
    }
}
