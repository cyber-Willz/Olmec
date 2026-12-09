//! Synthetic transport-recovery experiment (paper Section 6 / Table 1 / Appendix F.1).
//!
//! Sample `n` centred Gaussians, build a kNN graph under `W2` with Gaussian-kernel weights,
//! compute the ground-truth Levi-Civita transports in Cholesky-rescaled coordinates, and
//! fit each transport hypothesis class by minimising the per-edge Frobenius error
//! `L = 1/|E| sum_e |P_e - P~_e|_F^2` (eq. 75). Reported numbers are divided by `d`.
//!
//! * free `O(d)` contains the target, so the optimum is 0;
//! * restricted classes have an analytic plateau given by the Frobenius projection (eq. 76).

use crate::gaussian::{Connection, GaussianBundle};
use crate::linalg::Mat;
use crate::optim::Adam;
use crate::sheaf::Graph;
use crate::transport::{project_circulant, TransportKind, TransportParams};
use rand::{rngs::StdRng, SeedableRng};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct RecoveryConfig {
    /// Gaussian dimension (`d = p(p+1)/2`).
    pub p: usize,
    pub n: usize,
    pub knn: usize,
    /// Kernel bandwidth `t` in `exp(-W2^2/(4t))`.
    pub bandwidth: f64,
    pub epochs: usize,
    pub lr: f64,
    pub householder_r: usize,
    pub rk4_steps: usize,
    pub connection: Connection,
    pub seed: u64,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        RecoveryConfig {
            p: 4,
            n: 64,
            knn: 8,
            bandwidth: 0.5,
            epochs: 2000,
            lr: 5e-3,
            householder_r: 16,
            rk4_steps: 20,
            connection: Connection::Derived,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RecoveryRow {
    pub class: String,
    /// Lowest `L/d` observed during training.
    pub empirical: f64,
    /// Analytic lower bound `L*_C / d` (`None` when not applicable).
    pub theory: Option<f64>,
    pub n_params: usize,
}

pub struct RecoveryReport {
    pub d: usize,
    pub n_edges: usize,
    pub rows: Vec<RecoveryRow>,
    /// Max deviation from orthogonality of the ground-truth rescaled transports.
    pub target_orthogonality_error: f64,
}

pub fn run_recovery(cfg: &RecoveryConfig, kinds: &[TransportKind], mut log: impl FnMut(&str)) -> RecoveryReport {
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let gb = GaussianBundle::new(cfg.p);
    let d = gb.d;
    let sigmas: Vec<Mat> = (0..cfg.n).map(|_| gb.sample(0.5, 2.0, &mut rng)).collect();
    let dist = Mat::from_fn(cfg.n, cfg.n, |i, j| if i == j { 0.0 } else { GaussianBundle::w2(&sigmas[i], &sigmas[j]) });
    let graph = Graph::knn_gaussian(&dist, cfg.knn, cfg.bandwidth);
    log(&format!("n={} p={} d={} edges={}", cfg.n, cfg.p, d, graph.edges.len()));

    let t0 = Instant::now();
    let targets: Vec<Mat> = graph
        .edges
        .iter()
        .map(|e| gb.rescaled_transport(&sigmas[e.j], &sigmas[e.i], cfg.rk4_steps, cfg.connection))
        .collect();
    let orth_err = targets
        .iter()
        .map(|p| p.t().matmul(p).sub(&Mat::eye(d)).max_abs())
        .fold(0.0, f64::max);
    log(&format!(
        "ground-truth transports built in {:.1}s; max |P^T P - I| = {:.2e}",
        t0.elapsed().as_secs_f64(),
        orth_err
    ));

    let ne = graph.edges.len() as f64;
    let mut rows = Vec::new();
    for &kind in kinds {
        let mut tp = TransportParams::new_random(kind, d, graph.edges.len(), &mut rng);
        let theory = match kind {
            TransportKind::Identity => {
                Some(targets.iter().map(|t| t.sub(&Mat::eye(d)).fro2()).sum::<f64>() / ne / d as f64)
            }
            TransportKind::Circulant => {
                Some(targets.iter().map(|t| t.sub(&project_circulant(t)).fro2()).sum::<f64>() / ne / d as f64)
            }
            TransportKind::Householder { .. } => Some(0.0),
        };
        let mut best = f64::INFINITY;
        if tp.n_params() > 0 {
            let mut opt = Adam::new(tp.n_params());
            for epoch in 0..cfg.epochs {
                let mats = tp.matrices();
                let mut loss = 0.0;
                let dp: Vec<Mat> = mats
                    .iter()
                    .zip(targets.iter())
                    .map(|(p, t)| {
                        let diff = p.sub(t);
                        loss += diff.fro2();
                        diff.scaled(2.0 / ne / d as f64)
                    })
                    .collect();
                let l = loss / ne / d as f64;
                best = best.min(l);
                let g = tp.backward(&dp);
                opt.step(&mut tp.params, &g, cfg.lr);
                if epoch % (cfg.epochs / 5).max(1) == 0 {
                    log(&format!("  [{}] epoch {epoch:5}  L/d = {l:.3e}", kind.name()));
                }
            }
            let mats = tp.matrices();
            let l: f64 = mats.iter().zip(targets.iter()).map(|(p, t)| p.sub(t).fro2()).sum::<f64>() / ne / d as f64;
            best = best.min(l);
        } else {
            best = theory.unwrap();
        }
        rows.push(RecoveryRow { class: kind.name(), empirical: best, theory, n_params: tp.n_params() });
    }
    RecoveryReport { d, n_edges: graph.edges.len(), rows, target_orthogonality_error: orth_err }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_class_recovers_levi_civita_transports() {
        let cfg = RecoveryConfig { p: 2, n: 12, knn: 3, epochs: 3000, lr: 2e-2, householder_r: 4, ..Default::default() };
        let rep = run_recovery(&cfg, &[TransportKind::Householder { r: 4 }, TransportKind::Identity, TransportKind::Circulant], |_| {});
        let free = &rep.rows[0];
        let ident = &rep.rows[1];
        let circ = &rep.rows[2];
        eprintln!("free {:.3e}  identity {:.3e}  circulant {:.3e}", free.empirical, ident.empirical, circ.empirical);
        assert!(rep.target_orthogonality_error < 1e-6);
        assert!(free.empirical < 1e-3, "free O(d) should fit; got {}", free.empirical);
        assert!(free.empirical < ident.empirical);
        assert!(circ.empirical >= circ.theory.unwrap() * (1.0 - 1e-6)); // cannot beat the projection bound
    }
}
