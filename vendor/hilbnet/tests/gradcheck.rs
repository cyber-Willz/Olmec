//! Finite-difference verification of the hand-written backward pass of the full HilbNet
//! (conv weights, readout, and transport parameters for every transport class).

use hilbnet::linalg::Mat;
use hilbnet::model::{mse, Activation, Grads, HilbNet, HilbNetConfig};
use hilbnet::sheaf::{Edge, Graph, Normalization, SheafLaplacian};
use hilbnet::transport::{TransportKind, TransportParams};
use rand::{rngs::StdRng, SeedableRng};

fn graph() -> Graph {
    Graph {
        n: 6,
        edges: vec![
            Edge { i: 0, j: 1, w: 0.9 },
            Edge { i: 1, j: 2, w: 0.5 },
            Edge { i: 0, j: 3, w: 0.7 },
            Edge { i: 3, j: 4, w: 0.3 },
            Edge { i: 2, j: 4, w: 1.1 },
            Edge { i: 4, j: 5, w: 0.6 },
        ],
    }
}

fn loss(net: &HilbNet, tp: &TransportParams, g: &Graph, norm: Normalization, x: &Mat, y: &Mat) -> f64 {
    let lap = SheafLaplacian::new(g, net.cfg.d, tp.matrices(), norm);
    let (pred, _) = net.forward(&lap, x);
    mse(&pred, y).0
}

fn check(kind: TransportKind, act: Activation, order: usize, norm: Normalization) {
    let mut rng = StdRng::seed_from_u64(1234);
    let g = graph();
    let cfg = HilbNetConfig { n: g.n, d: 6, channels: vec![2, 4, 3], order, t_out: 5, activation: act };
    let net = HilbNet::new(cfg.clone(), &mut rng);
    let tp = TransportParams::new_random(kind, cfg.d, g.edges.len(), &mut rng);
    let x = Mat::randn(g.n * cfg.d, 2, 1.0, &mut rng);
    let y = Mat::randn(g.n, cfg.t_out, 1.0, &mut rng);

    let lap = SheafLaplacian::new(&g, cfg.d, tp.matrices(), norm);
    let (pred, cache) = net.forward(&lap, &x);
    let (_, dpred) = mse(&pred, &y);
    let mut grads = Grads::zeros(&cfg, g.edges.len());
    net.backward(&lap, &cache, &dpred, &mut grads);
    let tgrad = tp.backward(&grads.transports);

    let h = 1e-6;
    let tol = |fd: f64| 1e-5 * (1.0 + fd.abs());
    let mut worst: f64 = 0.0;
    for i in 0..net.conv.len() {
        let (mut a, mut b) = (net.clone(), net.clone());
        a.conv[i] += h;
        b.conv[i] -= h;
        let fd = (loss(&a, &tp, &g, norm, &x, &y) - loss(&b, &tp, &g, norm, &x, &y)) / (2.0 * h);
        assert!((fd - grads.conv[i]).abs() < tol(fd), "{kind:?} conv[{i}]: fd {fd} vs {}", grads.conv[i]);
        worst = worst.max((fd - grads.conv[i]).abs());
    }
    for i in 0..net.readout.len() {
        let (mut a, mut b) = (net.clone(), net.clone());
        a.readout[i] += h;
        b.readout[i] -= h;
        let fd = (loss(&a, &tp, &g, norm, &x, &y) - loss(&b, &tp, &g, norm, &x, &y)) / (2.0 * h);
        assert!((fd - grads.readout[i]).abs() < tol(fd), "{kind:?} readout[{i}]: fd {fd} vs {}", grads.readout[i]);
        worst = worst.max((fd - grads.readout[i]).abs());
    }
    for i in 0..tp.params.len() {
        let (mut a, mut b) = (tp.clone(), tp.clone());
        a.params[i] += h;
        b.params[i] -= h;
        let fd = (loss(&net, &a, &g, norm, &x, &y) - loss(&net, &b, &g, norm, &x, &y)) / (2.0 * h);
        assert!((fd - tgrad[i]).abs() < tol(fd), "{kind:?} transport[{i}]: fd {fd} vs {}", tgrad[i]);
        worst = worst.max((fd - tgrad[i]).abs());
    }
    eprintln!("{kind:?} {act:?} K={order} {norm:?}: max |fd - analytic| = {worst:.2e}");
}

#[test]
fn householder_k2_tanh() {
    check(TransportKind::Householder { r: 3 }, Activation::Tanh, 2, Normalization::None);
}

#[test]
fn householder_k3_tanh_normalized() {
    check(TransportKind::Householder { r: 4 }, Activation::Tanh, 3, Normalization::Symmetric);
}

#[test]
fn circulant_k2_tanh() {
    check(TransportKind::Circulant, Activation::Tanh, 2, Normalization::Symmetric);
}

#[test]
fn circulant_k3_identity_act() {
    check(TransportKind::Circulant, Activation::Identity, 3, Normalization::None);
}

#[test]
fn identity_transport_has_no_params() {
    check(TransportKind::Identity, Activation::Tanh, 2, Normalization::Symmetric);
}
