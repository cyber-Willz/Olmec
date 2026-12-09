//! Network sheaf on a graph and its sheaf Laplacian (paper eqs. 8, 24, 25).
//!
//! For a graph with `n` nodes, stalk dimension `d`, scalar kernel weights `k_ij` and
//! orthogonal transports `P_{j->i}`, the sheaf Laplacian is the `nd x nd` block matrix
//!
//! ```text
//! L_ii = (sum_r k_ir) I_d
//! L_ij = -k_ij P_{j->i}      (i ~ j)
//! ```
//!
//! so that `(L s)_i = sum_j k_ij (s_i - P_{j->i} s_j)` and
//! `s^T L s = sum_{ij} k_ij |s_i - P_{j->i} s_j|^2 >= 0`.
//!
//! The matrix is never assembled: signals are stored as `(n*d) x F` matrices (row
//! `i*d + t` = coordinate `t` of the stalk at node `i`, channel `f`) and `L` is applied
//! block-sparsely. Because the full matrix is symmetric (`L_ji = L_ij^T`), `L^T = L`, which
//! the backward pass exploits.

use crate::linalg::{gemm, gemm_a_bt, gemm_at_b, Mat};

/// Undirected weighted edge with `i < j`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub i: usize,
    pub j: usize,
    /// Scalar kernel weight `k_ij` (before any normalisation).
    pub w: f64,
}

/// Weighted undirected graph given by an edge list (`i < j`, no duplicates).
#[derive(Clone, Debug)]
pub struct Graph {
    pub n: usize,
    pub edges: Vec<Edge>,
}

impl Graph {
    /// Build from a symmetric weight matrix, keeping entries `>= threshold` (DCRNN style).
    pub fn from_weight_matrix(w: &Mat, threshold: f64) -> Graph {
        assert_eq!(w.rows, w.cols);
        let n = w.rows;
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                // symmetrise with max(W, W^T)
                let wij = w.at(i, j).max(w.at(j, i));
                if wij >= threshold && wij > 0.0 {
                    edges.push(Edge { i, j, w: wij });
                }
            }
        }
        Graph { n, edges }
    }

    /// kNN graph from a pairwise distance matrix, symmetrised by union, with Gaussian-kernel
    /// weights `exp(-dist^2 / (4 t))` (eq. 67).
    pub fn knn_gaussian(dist: &Mat, k: usize, t: f64) -> Graph {
        let n = dist.rows;
        let mut present = vec![false; n * n];
        for i in 0..n {
            let mut idx: Vec<usize> = (0..n).filter(|&j| j != i).collect();
            idx.sort_by(|&a, &b| dist.at(i, a).partial_cmp(&dist.at(i, b)).unwrap());
            for &j in idx.iter().take(k) {
                let (a, b) = if i < j { (i, j) } else { (j, i) };
                present[a * n + b] = true;
            }
        }
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if present[i * n + j] {
                    let dd = dist.at(i, j);
                    edges.push(Edge { i, j, w: (-dd * dd / (4.0 * t)).exp() });
                }
            }
        }
        Graph { n, edges }
    }

    pub fn degrees(&self) -> Vec<f64> {
        let mut deg = vec![0.0; self.n];
        for e in &self.edges {
            deg[e.i] += e.w;
            deg[e.j] += e.w;
        }
        deg
    }
}

/// How the scalar weights enter the Laplacian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    /// Exactly eq. (8): `L_ii = (sum k) I`, `L_ij = -k P`.
    None,
    /// Symmetric block normalisation `D^{-1/2} L D^{-1/2}`: `L_ii = I`, `L_ij = -k/sqrt(d_i d_j) P`.
    /// Not in the paper; an implementation option that keeps the spectrum in `[0, 2]`, which
    /// is what makes polynomial filters of the raw Laplacian well-conditioned on real graphs.
    Symmetric,
}

/// A sheaf Laplacian with concrete transport matrices.
#[derive(Clone, Debug)]
pub struct SheafLaplacian {
    pub n: usize,
    pub d: usize,
    pub edges: Vec<Edge>,
    /// Effective off-diagonal weights (after normalisation), one per edge.
    pub w_eff: Vec<f64>,
    /// Scalar multiplying the identity on the diagonal block of each node.
    pub diag: Vec<f64>,
    /// `P_{j->i}` for each edge (`d x d`).
    pub transports: Vec<Mat>,
}

impl SheafLaplacian {
    pub fn new(graph: &Graph, d: usize, transports: Vec<Mat>, norm: Normalization) -> Self {
        assert_eq!(graph.edges.len(), transports.len(), "one transport per edge required");
        for p in &transports {
            assert_eq!((p.rows, p.cols), (d, d));
        }
        let deg = graph.degrees();
        let (w_eff, diag) = match norm {
            Normalization::None => (graph.edges.iter().map(|e| e.w).collect(), deg.clone()),
            Normalization::Symmetric => {
                let w = graph
                    .edges
                    .iter()
                    .map(|e| e.w / (deg[e.i] * deg[e.j]).sqrt())
                    .collect();
                let dg = deg.iter().map(|&x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
                (w, dg)
            }
        };
        SheafLaplacian { n: graph.n, d, edges: graph.edges.clone(), w_eff, diag, transports }
    }

    /// Replace the transport maps (same graph) -- used after each optimiser step.
    pub fn set_transports(&mut self, transports: Vec<Mat>) {
        assert_eq!(transports.len(), self.edges.len());
        self.transports = transports;
    }

    /// `Y = L S` for `S` of shape `(n d) x F`.
    pub fn apply(&self, s: &Mat) -> Mat {
        let (n, d, f) = (self.n, self.d, s.cols);
        assert_eq!(s.rows, n * d);
        let mut out = Mat::zeros(n * d, f);
        for i in 0..n {
            let a = self.diag[i];
            if a != 0.0 {
                let src = s.row_block(i * d, d);
                let dst = out.row_block_mut(i * d, d);
                for (o, x) in dst.iter_mut().zip(src.iter()) {
                    *o += a * x;
                }
            }
        }
        for (e, edge) in self.edges.iter().enumerate() {
            let w = self.w_eff[e];
            let p = &self.transports[e];
            // out_i -= w P s_j
            let sj = s.row_block(edge.j * d, d);
            gemm(out.row_block_mut(edge.i * d, d), &p.data, sj, d, d, f, -w);
            // out_j -= w P^T s_i
            let si = s.row_block(edge.i * d, d);
            gemm_at_b(out.row_block_mut(edge.j * d, d), &p.data, si, d, d, f, -w);
        }
        out
    }

    /// Accumulate `dL/dP_e` for the bilinear form `<G, L Z>` into `acc[e]`, i.e. the gradient
    /// of `sum G_{ac} (L Z)_{ac}` with respect to every transport matrix.
    ///
    /// With `L_ij = -w P`, `L_ji = -w P^T`:
    /// `dP = -w ( G_i Z_j^T + (G_j Z_i^T)^T )`.
    pub fn accumulate_transport_grad(&self, g: &Mat, z: &Mat, acc: &mut [Mat]) {
        let (d, f) = (self.d, g.cols);
        assert_eq!(g.rows, self.n * d);
        assert_eq!((z.rows, z.cols), (g.rows, g.cols));
        assert_eq!(acc.len(), self.edges.len());
        let mut t1 = vec![0.0; d * d];
        let mut t2 = vec![0.0; d * d];
        for (e, edge) in self.edges.iter().enumerate() {
            let w = self.w_eff[e];
            t1.iter_mut().for_each(|x| *x = 0.0);
            t2.iter_mut().for_each(|x| *x = 0.0);
            gemm_a_bt(&mut t1, g.row_block(edge.i * d, d), z.row_block(edge.j * d, d), d, f, d, 1.0);
            gemm_a_bt(&mut t2, g.row_block(edge.j * d, d), z.row_block(edge.i * d, d), d, f, d, 1.0);
            let a = &mut acc[e].data;
            for r in 0..d {
                for c in 0..d {
                    a[r * d + c] -= w * (t1[r * d + c] + t2[c * d + r]);
                }
            }
        }
    }

    /// Dense `nd x nd` matrix (for tests / small graphs only).
    pub fn to_dense(&self) -> Mat {
        let nd = self.n * self.d;
        let mut cols = Mat::zeros(nd, nd);
        for c in 0..nd {
            let mut e = Mat::zeros(nd, 1);
            e.data[c] = 1.0;
            let y = self.apply(&e);
            for r in 0..nd {
                cols.data[r * nd + c] = y.data[r];
            }
        }
        cols
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{TransportKind, TransportParams};
    use rand::{rngs::StdRng, SeedableRng};

    fn small_graph() -> Graph {
        Graph {
            n: 5,
            edges: vec![
                Edge { i: 0, j: 1, w: 0.9 },
                Edge { i: 1, j: 2, w: 0.5 },
                Edge { i: 0, j: 3, w: 0.7 },
                Edge { i: 3, j: 4, w: 0.3 },
                Edge { i: 2, j: 4, w: 1.1 },
            ],
        }
    }

    #[test]
    fn laplacian_is_symmetric_psd_and_matches_quadratic_form() {
        let mut rng = StdRng::seed_from_u64(21);
        let g = small_graph();
        let d = 4;
        let tp = TransportParams::new_random(TransportKind::Householder { r: 3 }, d, g.edges.len(), &mut rng);
        let lap = SheafLaplacian::new(&g, d, tp.matrices(), Normalization::None);
        let dense = lap.to_dense();
        assert!(dense.sub(&dense.t()).max_abs() < 1e-12);
        let s = Mat::randn(g.n * d, 1, 1.0, &mut rng);
        let quad = s.t().matmul(&dense).matmul(&s).at(0, 0);
        let mut expect = 0.0;
        for (e, edge) in g.edges.iter().enumerate() {
            let p = &lap.transports[e];
            let si = Mat::from_vec(d, 1, s.row_block(edge.i * d, d).to_vec());
            let sj = Mat::from_vec(d, 1, s.row_block(edge.j * d, d).to_vec());
            expect += edge.w * si.sub(&p.matmul(&sj)).fro2();
        }
        // Householder with the eps stabiliser is orthogonal only to ~1e-8
        assert!((quad - expect).abs() < 1e-6 * (1.0 + expect.abs()));
        assert!(quad >= -1e-12);
    }

    #[test]
    fn identity_transport_is_kronecker_graph_laplacian() {
        let g = small_graph();
        let d = 3;
        let lap = SheafLaplacian::new(&g, d, vec![Mat::eye(d); g.edges.len()], Normalization::None);
        let dense = lap.to_dense();
        // graph Laplacian L_G
        let mut lg = Mat::zeros(g.n, g.n);
        for e in &g.edges {
            lg.data[e.i * g.n + e.i] += e.w;
            lg.data[e.j * g.n + e.j] += e.w;
            lg.data[e.i * g.n + e.j] -= e.w;
            lg.data[e.j * g.n + e.i] -= e.w;
        }
        for i in 0..g.n * d {
            for j in 0..g.n * d {
                let expect = if i % d == j % d { lg.at(i / d, j / d) } else { 0.0 };
                assert!((dense.at(i, j) - expect).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn constant_section_is_harmonic_when_transports_are_flat() {
        // With P_{j->i} = Q_i Q_j^T for node frames Q_i the sheaf is flat: s_i = Q_i c is in ker L.
        let mut rng = StdRng::seed_from_u64(22);
        let g = small_graph();
        let d = 4;
        let frames: Vec<Mat> = (0..g.n).map(|_| crate::linalg::haar_orthogonal(d, &mut rng)).collect();
        let transports = g.edges.iter().map(|e| frames[e.i].matmul(&frames[e.j].t())).collect();
        let lap = SheafLaplacian::new(&g, d, transports, Normalization::None);
        let c = Mat::randn(d, 1, 1.0, &mut rng);
        let mut s = Mat::zeros(g.n * d, 1);
        for i in 0..g.n {
            let v = frames[i].matmul(&c);
            s.row_block_mut(i * d, d).copy_from_slice(&v.data);
        }
        assert!(lap.apply(&s).max_abs() < 1e-10);
    }

    #[test]
    fn transport_gradient_matches_finite_differences() {
        let mut rng = StdRng::seed_from_u64(23);
        let g = small_graph();
        let (d, f) = (3, 2);
        let tp = TransportParams::new_random(TransportKind::Householder { r: 3 }, d, g.edges.len(), &mut rng);
        let z = Mat::randn(g.n * d, f, 1.0, &mut rng);
        let gmat = Mat::randn(g.n * d, f, 1.0, &mut rng);
        let lap = SheafLaplacian::new(&g, d, tp.matrices(), Normalization::Symmetric);
        let mut acc = vec![Mat::zeros(d, d); g.edges.len()];
        lap.accumulate_transport_grad(&gmat, &z, &mut acc);
        let h = 1e-6;
        let f_of = |mats: Vec<Mat>| {
            SheafLaplacian::new(&g, d, mats, Normalization::Symmetric).apply(&z).mul_elem_sum(&gmat)
        };
        for e in 0..g.edges.len() {
            for a in 0..d {
                for b in 0..d {
                    let mut up = lap.transports.clone();
                    up[e].data[a * d + b] += h;
                    let mut dn = lap.transports.clone();
                    dn[e].data[a * d + b] -= h;
                    let fd = (f_of(up) - f_of(dn)) / (2.0 * h);
                    assert!((fd - acc[e].at(a, b)).abs() < 1e-6 * (1.0 + fd.abs()));
                }
            }
        }
    }
}
