//! Statistical bundle over centred Gaussians (paper, Appendix F.1).
//!
//! Base manifold `M = Sym++(p)` with the Otto-Wasserstein metric
//! `W_S(U, V) = 1/2 Tr(L_S[U] V)`, `L_S[U] S + S L_S[U] = U`.
//! The finite-rank computational fibre at `S` is `Sym(p)` with that inner product
//! (`d = p(p+1)/2`), identified with the Otto-velocity fields `x -> L_S[V] x`.
//!
//! Levi-Civita parallel transport along the Wasserstein geodesic is obtained by
//! integrating `V' = -Gamma_S(S', V)`. Two connections are available:
//!
//! * [`Connection::MetricFd`]: Christoffel symbols computed from the metric tensor by
//!   central finite differences in the linear chart `S = sum_a theta_a E_a`. This is the
//!   Levi-Civita connection by construction (torsion-free, metric compatible).
//! * [`Connection::Derived`]: closed form `Gamma_S(U,V) = -(L_S[V] S L_S[U] + L_S[U] S L_S[V])`,
//!   obtained by projecting the ambient derivative `(B' + B A) x` of the velocity field onto
//!   gradient fields (Otto calculus). It agrees with `MetricFd` to finite-difference accuracy
//!   and is the default for experiments because it is ~100x cheaper.
//! * [`Connection::Paper`]: eq. (57) as printed, `Gamma_S(U,V) = 1/2 (U L_S[V] + V L_S[U])`,
//!   symmetrised. In our tests this does **not** coincide with the Levi-Civita connection of
//!   the Otto-Wasserstein metric; it is kept only so that the discrepancy stays reproducible.
//!
//! [`tests`] compare the connections and check Wasserstein-unitarity of the resulting transports.

use crate::linalg::{cholesky_lower, haar_orthogonal, inverse, sym_eig, sym_fun, Mat};
use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connection {
    /// Christoffel symbols from the metric by finite differences (slow, assumption-free).
    MetricFd,
    /// Closed form derived from Otto calculus: `Gamma(U,V) = -(L[V] S L[U] + L[U] S L[V])`.
    Derived,
    /// Eq. (57) of the paper as printed (does not match the metric-derived connection; see tests).
    Paper,
}

pub struct GaussianBundle {
    pub p: usize,
    pub d: usize,
    basis: Vec<Mat>,
}

impl GaussianBundle {
    pub fn new(p: usize) -> Self {
        let mut basis = Vec::new();
        for i in 0..p {
            for j in i..p {
                let mut e = Mat::zeros(p, p);
                if i == j {
                    e.set(i, i, 1.0);
                } else {
                    let s = std::f64::consts::FRAC_1_SQRT_2;
                    e.set(i, j, s);
                    e.set(j, i, s);
                }
                basis.push(e);
            }
        }
        GaussianBundle { p, d: p * (p + 1) / 2, basis }
    }

    pub fn coords_to_mat(&self, u: &[f64]) -> Mat {
        let mut m = Mat::zeros(self.p, self.p);
        for (a, e) in self.basis.iter().enumerate() {
            m.axpy(u[a], e);
        }
        m
    }

    pub fn mat_to_coords(&self, m: &Mat) -> Vec<f64> {
        self.basis.iter().map(|e| e.mul_elem_sum(m)).collect()
    }

    /// Solve `L S + S L = U` (Lyapunov) by the eigenbasis of `S`.
    pub fn lyap(sigma: &Mat, u: &Mat) -> Mat {
        let (w, q) = sym_eig(sigma);
        Self::lyap_with(&w, &q, u)
    }

    fn lyap_with(w: &[f64], q: &Mat, u: &Mat) -> Mat {
        let p = u.rows;
        let ut = q.t().matmul(u).matmul(q);
        let l = Mat::from_fn(p, p, |i, j| ut.at(i, j) / (w[i] + w[j]));
        q.matmul(&l).matmul(&q.t())
    }

    /// Gram matrix of the Otto-Wasserstein metric in the orthonormal basis of `Sym(p)`.
    pub fn gram(&self, sigma: &Mat) -> Mat {
        let (w, q) = sym_eig(sigma);
        let ls: Vec<Mat> = self.basis.iter().map(|e| Self::lyap_with(&w, &q, e)).collect();
        Mat::from_fn(self.d, self.d, |a, b| 0.5 * ls[a].mul_elem_sum(&self.basis[b]))
    }

    /// 2-Wasserstein distance between `N(0, a)` and `N(0, b)`.
    pub fn w2(a: &Mat, b: &Mat) -> f64 {
        let sa = sym_fun(a, |x| x.sqrt());
        let mid = sym_fun(&sa.matmul(b).matmul(&sa), |x| x.max(0.0).sqrt());
        (a.trace() + b.trace() - 2.0 * mid.trace()).max(0.0).sqrt()
    }

    /// Random covariance `R D R^T`, `R` Haar-orthogonal, eigenvalues log-uniform in `[lo, hi]` (eq. 66).
    pub fn sample<R: Rng>(&self, lo: f64, hi: f64, rng: &mut R) -> Mat {
        let q = haar_orthogonal(self.p, rng);
        let mut dq = q.clone();
        for j in 0..self.p {
            let u: f64 = rng.gen();
            let lam = (lo.ln() + u * (hi.ln() - lo.ln())).exp();
            for i in 0..self.p {
                dq.data[i * self.p + j] *= lam;
            }
        }
        dq.matmul(&q.t()).sym()
    }

    /// Optimal-transport map `T` from `N(0,a)` to `N(0,b)`: `T a T = b`.
    fn ot_map(a: &Mat, b: &Mat) -> Mat {
        let sa = sym_fun(a, |x| x.sqrt());
        let sa_inv = sym_fun(a, |x| 1.0 / x.sqrt());
        let mid = sym_fun(&sa.matmul(b).matmul(&sa), |x| x.max(0.0).sqrt());
        sa_inv.matmul(&mid).matmul(&sa_inv).sym()
    }

    /// Christoffel contraction `M` such that `Gamma_S(U, V)_coords = M V_coords`.
    fn christoffel_matrix(&self, sigma: &Mat, u: &[f64], conn: Connection) -> Mat {
        match conn {
            Connection::Paper => {
                let (w, q) = sym_eig(sigma);
                let um = self.coords_to_mat(u);
                let lu = Self::lyap_with(&w, &q, &um);
                let mut m = Mat::zeros(self.d, self.d);
                for (b, e) in self.basis.iter().enumerate() {
                    let le = Self::lyap_with(&w, &q, e);
                    let g = um.matmul(&le).add(&e.matmul(&lu)).scaled(0.5).sym();
                    let c = self.mat_to_coords(&g);
                    for a in 0..self.d {
                        m.set(a, b, c[a]);
                    }
                }
                m
            }
            Connection::Derived => {
                let (w, q) = sym_eig(sigma);
                let lu = Self::lyap_with(&w, &q, &self.coords_to_mat(u));
                let mut m = Mat::zeros(self.d, self.d);
                for (b, e) in self.basis.iter().enumerate() {
                    let lb = Self::lyap_with(&w, &q, e);
                    let g = lb.matmul(sigma).matmul(&lu).add(&lu.matmul(sigma).matmul(&lb)).scaled(-1.0);
                    let c = self.mat_to_coords(&g.sym());
                    for a in 0..self.d {
                        m.set(a, b, c[a]);
                    }
                }
                m
            }
            Connection::MetricFd => {
                let d = self.d;
                let g = self.gram(sigma);
                let ginv = inverse(&g);
                let h = 1e-5;
                // dg[m] = d g / d theta_m
                let dg: Vec<Mat> = (0..d)
                    .map(|m| {
                        let up = sigma.add(&self.basis[m].scaled(h));
                        let dn = sigma.sub(&self.basis[m].scaled(h));
                        self.gram(&up).sub(&self.gram(&dn)).scaled(0.5 / h)
                    })
                    .collect();
                // A_lj = sum_i u_i dg[i][l][j] ; B_lj = sum_i u_i dg[j][l][i] ; C_lj = sum_i u_i dg[l][i][j]
                let mut inner = Mat::zeros(d, d);
                for l in 0..d {
                    for j in 0..d {
                        let mut s = 0.0;
                        for i in 0..d {
                            s += u[i] * (dg[i].at(l, j) + dg[j].at(l, i) - dg[l].at(i, j));
                        }
                        inner.set(l, j, 0.5 * s);
                    }
                }
                ginv.matmul(&inner)
            }
        }
    }

    /// Levi-Civita parallel transport `P_{from -> to}` along the Wasserstein geodesic, as a
    /// `d x d` matrix acting on coordinate vectors of `Sym(p)` (RK4 with `steps` steps).
    pub fn transport(&self, from: &Mat, to: &Mat, steps: usize, conn: Connection) -> Mat {
        let t_map = Self::ot_map(from, to);
        let id = Mat::eye(self.p);
        let dt = 1.0 / steps as f64;
        let sigma_at = |t: f64| -> (Mat, Mat) {
            let a = id.scaled(1.0 - t).add(&t_map.scaled(t));
            let s = a.matmul(from).matmul(&a).sym();
            let tm = t_map.sub(&id);
            let sd = tm.matmul(from).matmul(&a).add(&a.matmul(from).matmul(&tm)).sym();
            (s, sd)
        };
        let rhs = |t: f64, phi: &Mat| -> Mat {
            let (s, sd) = sigma_at(t);
            let m = self.christoffel_matrix(&s, &self.mat_to_coords(&sd), conn);
            m.matmul(phi).scaled(-1.0)
        };
        let mut phi = Mat::eye(self.d);
        for k in 0..steps {
            let t = k as f64 * dt;
            let k1 = rhs(t, &phi);
            let k2 = rhs(t + 0.5 * dt, &phi.add(&k1.scaled(0.5 * dt)));
            let k3 = rhs(t + 0.5 * dt, &phi.add(&k2.scaled(0.5 * dt)));
            let k4 = rhs(t + dt, &phi.add(&k3.scaled(dt)));
            phi.axpy(dt / 6.0, &k1);
            phi.axpy(dt / 3.0, &k2);
            phi.axpy(dt / 3.0, &k3);
            phi.axpy(dt / 6.0, &k4);
        }
        phi
    }

    /// Upper-triangular `R` with `G_S = R^T R` (eq. 61).
    pub fn cholesky_frame(&self, sigma: &Mat) -> Mat {
        let g = self.gram(sigma);
        cholesky_lower(&g).expect("Gram matrix must be SPD").t()
    }

    /// Cholesky-rescaled transport `R_to P R_from^{-1}` (eq. 63); lies in `O(d)` by metric compatibility.
    pub fn rescaled_transport(&self, from: &Mat, to: &Mat, steps: usize, conn: Connection) -> Mat {
        let p = self.transport(from, to, steps, conn);
        let rf = self.cholesky_frame(from);
        let rt = self.cholesky_frame(to);
        rt.matmul(&p).matmul(&inverse(&rf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn orth_err(p: &Mat) -> f64 {
        p.t().matmul(p).sub(&Mat::eye(p.rows)).max_abs()
    }

    #[test]
    fn lyapunov_solves_equation() {
        let mut rng = StdRng::seed_from_u64(31);
        let gb = GaussianBundle::new(3);
        let s = gb.sample(0.5, 2.0, &mut rng);
        let u = Mat::randn(3, 3, 1.0, &mut rng).sym();
        let l = GaussianBundle::lyap(&s, &u);
        assert!(l.matmul(&s).add(&s.matmul(&l)).sub(&u).max_abs() < 1e-10);
    }

    #[test]
    fn w2_is_a_metric_on_samples() {
        let mut rng = StdRng::seed_from_u64(32);
        let gb = GaussianBundle::new(3);
        let a = gb.sample(0.5, 2.0, &mut rng);
        let b = gb.sample(0.5, 2.0, &mut rng);
        assert!(GaussianBundle::w2(&a, &a) < 1e-6);
        assert!((GaussianBundle::w2(&a, &b) - GaussianBundle::w2(&b, &a)).abs() < 1e-8);
        assert!(GaussianBundle::w2(&a, &b) > 0.0);
    }

    #[test]
    fn geodesic_map_hits_endpoint() {
        let mut rng = StdRng::seed_from_u64(33);
        let gb = GaussianBundle::new(3);
        let a = gb.sample(0.5, 2.0, &mut rng);
        let b = gb.sample(0.5, 2.0, &mut rng);
        let t = GaussianBundle::ot_map(&a, &b);
        assert!(t.matmul(&a).matmul(&t).sub(&b).max_abs() < 1e-8);
    }

    #[test]
    fn gram_matches_otto_inner_product_identity() {
        // <v_U, v_V>_{L2(rho)} = Tr(L[U] L[V] S) = W_S(U, V)  (eqs. 54-55)
        let mut rng = StdRng::seed_from_u64(34);
        let gb = GaussianBundle::new(3);
        let s = gb.sample(0.5, 2.0, &mut rng);
        let g = gb.gram(&s);
        let (w, q) = sym_eig(&s);
        for a in 0..gb.d {
            for b in 0..gb.d {
                let la = GaussianBundle::lyap_with(&w, &q, &gb.basis[a]);
                let lb = GaussianBundle::lyap_with(&w, &q, &gb.basis[b]);
                let lhs = la.matmul(&lb).matmul(&s).trace();
                assert!((lhs - g.at(a, b)).abs() < 1e-9);
            }
        }
        assert!(g.sub(&g.t()).max_abs() < 1e-10);
    }

    #[test]
    fn derived_christoffel_agrees_with_metric_derived_levi_civita() {
        let mut rng = StdRng::seed_from_u64(35);
        for p in [2usize, 3] {
            let gb = GaussianBundle::new(p);
            let s = gb.sample(0.5, 2.0, &mut rng);
            let u: Vec<f64> = (0..gb.d).map(|i| 0.3 * (i as f64 + 1.0).sin()).collect();
            let a = gb.christoffel_matrix(&s, &u, Connection::Derived);
            let b = gb.christoffel_matrix(&s, &u, Connection::MetricFd);
            let rel = a.sub(&b).max_abs() / (1e-12 + b.max_abs());
            eprintln!("p={p}: derived-vs-metric Christoffel max relative diff: {rel:.3e}");
            assert!(rel < 1e-4, "derived closed form differs from metric LC by {rel:.3e}");
        }
    }

    #[test]
    fn paper_eq57_as_printed_does_not_match_metric_levi_civita() {
        // Documents (rather than hides) the discrepancy with eq. (57) of the paper.
        let mut rng = StdRng::seed_from_u64(35);
        let gb = GaussianBundle::new(3);
        let s = gb.sample(0.5, 2.0, &mut rng);
        let u: Vec<f64> = (0..gb.d).map(|i| 0.3 * (i as f64 + 1.0).sin()).collect();
        let a = gb.christoffel_matrix(&s, &u, Connection::Paper);
        let b = gb.christoffel_matrix(&s, &u, Connection::MetricFd);
        let rel = a.sub(&b).max_abs() / (1e-12 + b.max_abs());
        eprintln!("paper eq.(57) vs metric-derived LC: relative diff {rel:.3e}");
        assert!(rel > 1e-2);
    }

    #[test]
    fn derived_transport_is_wasserstein_unitary_and_paper_formula_is_not() {
        let mut rng = StdRng::seed_from_u64(38);
        let gb = GaussianBundle::new(3);
        let a = gb.sample(0.5, 2.0, &mut rng);
        let b = gb.sample(0.5, 2.0, &mut rng);
        let good = orth_err(&gb.rescaled_transport(&a, &b, 20, Connection::Derived));
        let bad = orth_err(&gb.rescaled_transport(&a, &b, 20, Connection::Paper));
        eprintln!("orthogonality error: derived {good:.3e}, paper-as-printed {bad:.3e}");
        assert!(good < 5e-3);
        assert!(bad > good * 10.0);
    }

    #[test]
    fn metric_fd_transport_is_wasserstein_unitary() {
        let mut rng = StdRng::seed_from_u64(36);
        let gb = GaussianBundle::new(3);
        let a = gb.sample(0.5, 2.0, &mut rng);
        let b = gb.sample(0.5, 2.0, &mut rng);
        let pt = gb.rescaled_transport(&a, &b, 20, Connection::MetricFd);
        let e = orth_err(&pt);
        eprintln!("MetricFd rescaled transport orthogonality error: {e:.3e}");
        assert!(e < 5e-3);
    }

    #[test]
    fn transport_is_invertible_by_reverse_path() {
        let mut rng = StdRng::seed_from_u64(37);
        let gb = GaussianBundle::new(2);
        let a = gb.sample(0.5, 2.0, &mut rng);
        let b = gb.sample(0.5, 2.0, &mut rng);
        let ab = gb.transport(&a, &b, 20, Connection::MetricFd);
        let ba = gb.transport(&b, &a, 20, Connection::MetricFd);
        assert!(ba.matmul(&ab).sub(&Mat::eye(gb.d)).max_abs() < 5e-3);
    }
}
