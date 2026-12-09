//! Discretised HilbNet (paper Definition 5 / eq. 10) with a per-node linear readout.
//!
//! Layer `l`:   `S^{l+1} = sigma( sum_{k=0}^{K-1} L^k S^l W_{l,k} )`,
//! where `S^l in R^{nd x F_l}` and `L` is the network sheaf Laplacian.
//!
//! Because each node stalk is a time window (`d = T`), the rows of the final feature matrix
//! `S^L in R^{nT x F_L}` reshape (row-major, for free) to `n x (T F_L)`, which is fed to a
//! linear readout shared across nodes, as in the DCRNN convention used by the paper.
//!
//! Back-propagation is written out by hand. The only non-standard piece is the gradient
//! with respect to the Laplacian itself, which is routed to the transport matrices through
//! [`SheafLaplacian::accumulate_transport_grad`].

use crate::linalg::{gemm, gemm_a_bt, gemm_at_b, Mat};
use crate::sheaf::SheafLaplacian;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    Tanh,
    Identity,
}

impl Activation {
    #[inline]
    fn f(self, x: f64) -> f64 {
        match self {
            Activation::Relu => x.max(0.0),
            Activation::Tanh => x.tanh(),
            Activation::Identity => x,
        }
    }
    /// Derivative expressed in terms of pre-activation `x`.
    #[inline]
    fn df(self, x: f64) -> f64 {
        match self {
            Activation::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Tanh => 1.0 - x.tanh().powi(2),
            Activation::Identity => 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HilbNetConfig {
    /// Number of graph nodes `n`.
    pub n: usize,
    /// Stalk dimension `d` (= number of retained time steps `T`).
    pub d: usize,
    /// Channel widths `[F_0, F_1, ..., F_L]`; `L = channels.len() - 1` sheaf-conv layers.
    pub channels: Vec<usize>,
    /// Polynomial filter order `K` (`K = 1` is a fibre-wise MLP, `K = 2` one-hop).
    pub order: usize,
    /// Output length of the readout (forecast horizon).
    pub t_out: usize,
    pub activation: Activation,
}

impl HilbNetConfig {
    pub fn layers(&self) -> usize {
        self.channels.len() - 1
    }
    fn conv_offsets(&self) -> Vec<usize> {
        // offset of W_{l,k} in the flat conv parameter vector
        let mut offs = Vec::new();
        let mut o = 0;
        for l in 0..self.layers() {
            for _k in 0..self.order {
                offs.push(o);
                o += self.channels[l] * self.channels[l + 1];
            }
        }
        offs.push(o);
        offs
    }
    pub fn n_conv(&self) -> usize {
        *self.conv_offsets().last().unwrap()
    }
    pub fn readout_in(&self) -> usize {
        self.d * self.channels[self.layers()]
    }
    pub fn n_readout(&self) -> usize {
        self.readout_in() * self.t_out + self.t_out
    }
}

/// Learnable non-transport parameters.
#[derive(Clone, Debug)]
pub struct HilbNet {
    pub cfg: HilbNetConfig,
    /// All `W_{l,k}` flattened (row-major `F_l x F_{l+1}` blocks, ordered by `(l, k)`).
    pub conv: Vec<f64>,
    /// Readout weight `(T F_L) x t_out` followed by bias `t_out`.
    pub readout: Vec<f64>,
}

/// Gradients with the same layout as [`HilbNet`] plus per-edge transport gradients.
#[derive(Clone, Debug)]
pub struct Grads {
    pub conv: Vec<f64>,
    pub readout: Vec<f64>,
    pub transports: Vec<Mat>,
}

impl Grads {
    pub fn zeros(cfg: &HilbNetConfig, n_edges: usize) -> Self {
        Grads {
            conv: vec![0.0; cfg.n_conv()],
            readout: vec![0.0; cfg.n_readout()],
            transports: vec![Mat::zeros(cfg.d, cfg.d); n_edges],
        }
    }
    pub fn scale(&mut self, a: f64) {
        self.conv.iter_mut().for_each(|x| *x *= a);
        self.readout.iter_mut().for_each(|x| *x *= a);
        for t in &mut self.transports {
            t.data.iter_mut().for_each(|x| *x *= a);
        }
    }
}

/// Forward-pass cache needed for the backward pass.
pub struct Cache {
    /// `zs[l][k] = L^k S^l`
    zs: Vec<Vec<Mat>>,
    pre: Vec<Mat>,
    /// Final feature matrix `S^L` (`nT x F_L`).
    feat: Mat,
}

impl HilbNet {
    pub fn new<R: Rng>(cfg: HilbNetConfig, rng: &mut R) -> Self {
        let offs = cfg.conv_offsets();
        let mut conv = vec![0.0; cfg.n_conv()];
        let mut idx = 0;
        for l in 0..cfg.layers() {
            let (fi, fo) = (cfg.channels[l], cfg.channels[l + 1]);
            // Glorot-style scale, shared across the K polynomial terms
            let std = (2.0 / (fi + fo) as f64).sqrt() / (cfg.order as f64).sqrt();
            for _k in 0..cfg.order {
                for p in offs[idx]..offs[idx] + fi * fo {
                    let z: f64 = StandardNormal.sample(rng);
                    conv[p] = std * z;
                }
                idx += 1;
            }
        }
        let rin = cfg.readout_in();
        let mut readout = vec![0.0; cfg.n_readout()];
        let std = (1.0 / rin as f64).sqrt();
        for p in readout.iter_mut().take(rin * cfg.t_out) {
            let z: f64 = StandardNormal.sample(rng);
            *p = std * z;
        }
        HilbNet { cfg, conv, readout }
    }

    pub fn n_params(&self) -> usize {
        self.conv.len() + self.readout.len()
    }

    fn w_slice(&self, l: usize, k: usize) -> &[f64] {
        let offs = self.cfg.conv_offsets();
        let i = l * self.cfg.order + k;
        &self.conv[offs[i]..offs[i + 1]]
    }

    /// Forward pass. `x` is `(n T) x F_0`; returns predictions `n x t_out`.
    pub fn forward(&self, lap: &SheafLaplacian, x: &Mat) -> (Mat, Cache) {
        let c = &self.cfg;
        assert_eq!(lap.n, c.n);
        assert_eq!(lap.d, c.d);
        assert_eq!(x.rows, c.n * c.d);
        assert_eq!(x.cols, c.channels[0]);
        let nd = c.n * c.d;
        let mut zs_all = Vec::new();
        let mut pre_all = Vec::new();
        let mut s = x.clone();
        for l in 0..c.layers() {
            let (fi, fo) = (c.channels[l], c.channels[l + 1]);
            let mut zs: Vec<Mat> = Vec::with_capacity(c.order);
            zs.push(s.clone());
            for k in 1..c.order {
                let next = lap.apply(&zs[k - 1]);
                zs.push(next);
            }
            let mut pre = Mat::zeros(nd, fo);
            for k in 0..c.order {
                gemm(&mut pre.data, &zs[k].data, self.w_slice(l, k), nd, fi, fo, 1.0);
            }
            let mut out = pre.clone();
            out.data.iter_mut().for_each(|v| *v = c.activation.f(*v));
            zs_all.push(zs);
            pre_all.push(pre);
            s = out;
        }
        // readout
        let rin = c.readout_in();
        let (w, b) = self.readout.split_at(rin * c.t_out);
        let mut pred = Mat::zeros(c.n, c.t_out);
        gemm(&mut pred.data, &s.data, w, c.n, rin, c.t_out, 1.0);
        for i in 0..c.n {
            for o in 0..c.t_out {
                pred.data[i * c.t_out + o] += b[o];
            }
        }
        (pred, Cache { zs: zs_all, pre: pre_all, feat: s })
    }

    /// Backward pass given `dpred = dLoss/dpred` (`n x t_out`). Gradients are *accumulated* into `g`.
    pub fn backward(&self, lap: &SheafLaplacian, cache: &Cache, dpred: &Mat, g: &mut Grads) {
        let c = &self.cfg;
        let nd = c.n * c.d;
        let rin = c.readout_in();
        let offs = c.conv_offsets();
        // readout
        {
            let (gw, gb) = g.readout.split_at_mut(rin * c.t_out);
            gemm_at_b(gw, &cache.feat.data, &dpred.data, c.n, rin, c.t_out, 1.0);
            for i in 0..c.n {
                for o in 0..c.t_out {
                    gb[o] += dpred.data[i * c.t_out + o];
                }
            }
        }
        let (w, _) = self.readout.split_at(rin * c.t_out);
        // dFeat = dpred W^T  : (n x t_out)(t_out x rin) -> reshape to nd x F_L
        let mut dout = Mat::zeros(nd, c.channels[c.layers()]);
        gemm_a_bt(&mut dout.data, &dpred.data, w, c.n, c.t_out, rin, 1.0);
        for l in (0..c.layers()).rev() {
            let (fi, fo) = (c.channels[l], c.channels[l + 1]);
            // dpre = dout * sigma'(pre)
            let mut dpre = dout;
            for (dv, pv) in dpre.data.iter_mut().zip(cache.pre[l].data.iter()) {
                *dv *= c.activation.df(*pv);
            }
            let zs = &cache.zs[l];
            // dW_k = Z_k^T dpre ; dZ_k = dpre W_k^T
            let mut dz: Vec<Mat> = Vec::with_capacity(c.order);
            for k in 0..c.order {
                let o = offs[l * c.order + k];
                gemm_at_b(&mut g.conv[o..o + fi * fo], &zs[k].data, &dpre.data, nd, fi, fo, 1.0);
                let mut dzk = Mat::zeros(nd, fi);
                gemm_a_bt(&mut dzk.data, &dpre.data, self.w_slice(l, k), nd, fo, fi, 1.0);
                dz.push(dzk);
            }
            // chain through Z_k = L Z_{k-1}
            for k in (1..c.order).rev() {
                lap.accumulate_transport_grad(&dz[k], &zs[k - 1], &mut g.transports);
                let back = lap.apply(&dz[k]); // L^T = L
                dz[k - 1].axpy(1.0, &back);
            }
            dout = dz.swap_remove(0);
        }
    }
}

/// Masked mean-absolute-error loss and its gradient with respect to `pred`.
/// Entries with `mask == 0` are ignored. Returns `(loss, dpred)`.
pub fn masked_l1(pred: &Mat, target: &Mat, mask: &Mat) -> (f64, Mat) {
    let cnt: f64 = mask.data.iter().sum::<f64>().max(1.0);
    let mut loss = 0.0;
    let mut d = Mat::zeros(pred.rows, pred.cols);
    for i in 0..pred.data.len() {
        if mask.data[i] > 0.0 {
            let diff = pred.data[i] - target.data[i];
            loss += diff.abs();
            d.data[i] = diff.signum() / cnt;
        }
    }
    (loss / cnt, d)
}

/// Mean-squared-error loss (used in gradient checks, smooth everywhere).
pub fn mse(pred: &Mat, target: &Mat) -> (f64, Mat) {
    let cnt = pred.data.len() as f64;
    let mut loss = 0.0;
    let mut d = Mat::zeros(pred.rows, pred.cols);
    for i in 0..pred.data.len() {
        let diff = pred.data[i] - target.data[i];
        loss += diff * diff;
        d.data[i] = 2.0 * diff / cnt;
    }
    (loss / cnt, d)
}
