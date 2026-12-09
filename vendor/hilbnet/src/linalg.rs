//! Minimal dense linear algebra (row-major `f64`) used throughout the crate.
//!
//! Everything here is deliberately small and dependency-free: the matrices in
//! HilbNets are tiny per-stalk blocks (`d x d`) and thin feature matrices
//! (`nd x F`), so cache-friendly loops are enough.

use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

/// Dense row-major matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn eye(n: usize) -> Self {
        let mut m = Mat::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "shape/data mismatch");
        Mat { rows, cols, data }
    }

    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut m = Mat::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                m.data[i * cols + j] = f(i, j);
            }
        }
        m
    }

    pub fn randn<R: Rng>(rows: usize, cols: usize, scale: f64, rng: &mut R) -> Self {
        let data = (0..rows * cols)
            .map(|_| {
                let z: f64 = StandardNormal.sample(rng);
                z * scale
            })
            .collect();
        Mat { rows, cols, data }
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] = v;
    }

    pub fn t(&self) -> Mat {
        let mut out = Mat::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    pub fn matmul(&self, o: &Mat) -> Mat {
        assert_eq!(self.cols, o.rows, "matmul shape mismatch");
        let mut out = Mat::zeros(self.rows, o.cols);
        gemm(&mut out.data, &self.data, &o.data, self.rows, self.cols, o.cols, 1.0);
        out
    }

    pub fn add(&self, o: &Mat) -> Mat {
        let mut r = self.clone();
        r.axpy(1.0, o);
        r
    }

    pub fn sub(&self, o: &Mat) -> Mat {
        let mut r = self.clone();
        r.axpy(-1.0, o);
        r
    }

    pub fn scaled(&self, a: f64) -> Mat {
        Mat { rows: self.rows, cols: self.cols, data: self.data.iter().map(|x| a * x).collect() }
    }

    /// `self += alpha * o`
    pub fn axpy(&mut self, alpha: f64, o: &Mat) {
        assert_eq!((self.rows, self.cols), (o.rows, o.cols));
        for (a, b) in self.data.iter_mut().zip(o.data.iter()) {
            *a += alpha * b;
        }
    }

    pub fn fro2(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum()
    }

    pub fn trace(&self) -> f64 {
        (0..self.rows.min(self.cols)).map(|i| self.at(i, i)).sum()
    }

    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0, |m, x| m.max(x.abs()))
    }

    /// Symmetrised copy `(A + A^T)/2`.
    pub fn sym(&self) -> Mat {
        assert_eq!(self.rows, self.cols);
        Mat::from_fn(self.rows, self.cols, |i, j| 0.5 * (self.at(i, j) + self.at(j, i)))
    }

    pub fn row_block(&self, r0: usize, nr: usize) -> &[f64] {
        &self.data[r0 * self.cols..(r0 + nr) * self.cols]
    }

    pub fn row_block_mut(&mut self, r0: usize, nr: usize) -> &mut [f64] {
        let c = self.cols;
        &mut self.data[r0 * c..(r0 + nr) * c]
    }
}

/// `out(m x n) += alpha * a(m x k) * b(k x n)`.
pub fn gemm(out: &mut [f64], a: &[f64], b: &[f64], m: usize, k: usize, n: usize, alpha: f64) {
    debug_assert_eq!(out.len(), m * n);
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    for i in 0..m {
        let orow = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = alpha * a[i * k + p];
            if av == 0.0 {
                continue;
            }
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                orow[j] += av * brow[j];
            }
        }
    }
}

/// `out(k x n) += alpha * a(m x k)^T * b(m x n)`.
pub fn gemm_at_b(out: &mut [f64], a: &[f64], b: &[f64], m: usize, k: usize, n: usize, alpha: f64) {
    debug_assert_eq!(out.len(), k * n);
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), m * n);
    for p in 0..m {
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..k {
            let av = alpha * a[p * k + i];
            if av == 0.0 {
                continue;
            }
            let orow = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                orow[j] += av * brow[j];
            }
        }
    }
}

/// `out(m x n) += alpha * a(m x k) * b(n x k)^T`.
pub fn gemm_a_bt(out: &mut [f64], a: &[f64], b: &[f64], m: usize, k: usize, n: usize, alpha: f64) {
    debug_assert_eq!(out.len(), m * n);
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut s = 0.0;
            for p in 0..k {
                s += arow[p] * brow[p];
            }
            out[i * n + j] += alpha * s;
        }
    }
}

/// Symmetric eigendecomposition by cyclic Jacobi rotations.
/// Returns `(eigenvalues, Q)` with `A = Q diag(w) Q^T`; columns of `Q` are eigenvectors.
pub fn sym_eig(a: &Mat) -> (Vec<f64>, Mat) {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    let mut m = a.sym();
    let mut q = Mat::eye(n);
    for _sweep in 0..100 {
        let mut off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                off += m.at(i, j) * m.at(i, j);
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for r in (p + 1)..n {
                let apq = m.at(p, r);
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m.at(r, r) - m.at(p, p)) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m.at(k, p);
                    let mkr = m.at(k, r);
                    m.set(k, p, c * mkp - s * mkr);
                    m.set(k, r, s * mkp + c * mkr);
                }
                for k in 0..n {
                    let mpk = m.at(p, k);
                    let mrk = m.at(r, k);
                    m.set(p, k, c * mpk - s * mrk);
                    m.set(r, k, s * mpk + c * mrk);
                }
                for k in 0..n {
                    let qkp = q.at(k, p);
                    let qkr = q.at(k, r);
                    q.set(k, p, c * qkp - s * qkr);
                    q.set(k, r, s * qkp + c * qkr);
                }
            }
        }
    }
    let w = (0..n).map(|i| m.at(i, i)).collect();
    (w, q)
}

/// Apply a scalar function to the spectrum of a symmetric matrix.
pub fn sym_fun(a: &Mat, f: impl Fn(f64) -> f64) -> Mat {
    let (w, q) = sym_eig(a);
    let n = a.rows;
    let mut qd = q.clone();
    for j in 0..n {
        let fj = f(w[j]);
        for i in 0..n {
            qd.data[i * n + j] *= fj;
        }
    }
    qd.matmul(&q.t())
}

/// Lower Cholesky factor `L` with `A = L L^T`. Returns `None` if `A` is not positive definite.
pub fn cholesky_lower(a: &Mat) -> Option<Mat> {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    let mut l = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a.at(i, j);
            for k in 0..j {
                s -= l.at(i, k) * l.at(j, k);
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l.set(i, j, s.sqrt());
            } else {
                l.set(i, j, s / l.at(j, j));
            }
        }
    }
    Some(l)
}

/// Inverse of an invertible triangular or general small matrix via Gauss-Jordan with pivoting.
pub fn inverse(a: &Mat) -> Mat {
    assert_eq!(a.rows, a.cols);
    let n = a.rows;
    let mut m = a.clone();
    let mut inv = Mat::eye(n);
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if m.at(r, col).abs() > m.at(piv, col).abs() {
                piv = r;
            }
        }
        assert!(m.at(piv, col).abs() > 1e-300, "singular matrix in inverse()");
        if piv != col {
            for k in 0..n {
                let (x, y) = (m.at(col, k), m.at(piv, k));
                m.set(col, k, y);
                m.set(piv, k, x);
                let (x, y) = (inv.at(col, k), inv.at(piv, k));
                inv.set(col, k, y);
                inv.set(piv, k, x);
            }
        }
        let d = m.at(col, col);
        for k in 0..n {
            m.data[col * n + k] /= d;
            inv.data[col * n + k] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = m.at(r, col);
                if f != 0.0 {
                    for k in 0..n {
                        let (mk, ik) = (m.at(col, k), inv.at(col, k));
                        m.data[r * n + k] -= f * mk;
                        inv.data[r * n + k] -= f * ik;
                    }
                }
            }
        }
    }
    inv
}

/// Haar-random orthogonal matrix: QR of a Gaussian matrix with the sign of `diag(R)` fixed.
pub fn haar_orthogonal<R: Rng>(n: usize, rng: &mut R) -> Mat {
    let g = Mat::randn(n, n, 1.0, rng);
    let mut q = Mat::zeros(n, n);
    // modified Gram-Schmidt on columns
    for j in 0..n {
        let mut v: Vec<f64> = (0..n).map(|i| g.at(i, j)).collect();
        for k in 0..j {
            let dot: f64 = (0..n).map(|i| v[i] * q.at(i, k)).sum();
            for i in 0..n {
                v[i] -= dot * q.at(i, k);
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for i in 0..n {
            q.set(i, j, v[i] / nrm);
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn eig_reconstructs() {
        let mut rng = StdRng::seed_from_u64(1);
        let a = Mat::randn(6, 6, 1.0, &mut rng).sym();
        let (w, q) = sym_eig(&a);
        let mut d = Mat::zeros(6, 6);
        for i in 0..6 {
            d.set(i, i, w[i]);
        }
        let rec = q.matmul(&d).matmul(&q.t());
        assert!(rec.sub(&a).max_abs() < 1e-10);
        assert!(q.t().matmul(&q).sub(&Mat::eye(6)).max_abs() < 1e-10);
    }

    #[test]
    fn inverse_and_cholesky() {
        let mut rng = StdRng::seed_from_u64(2);
        let g = Mat::randn(5, 5, 1.0, &mut rng);
        let a = g.t().matmul(&g).add(&Mat::eye(5));
        let l = cholesky_lower(&a).unwrap();
        assert!(l.matmul(&l.t()).sub(&a).max_abs() < 1e-10);
        assert!(inverse(&a).matmul(&a).sub(&Mat::eye(5)).max_abs() < 1e-10);
    }

    #[test]
    fn haar_is_orthogonal() {
        let mut rng = StdRng::seed_from_u64(3);
        let q = haar_orthogonal(7, &mut rng);
        assert!(q.t().matmul(&q).sub(&Mat::eye(7)).max_abs() < 1e-10);
    }
}
