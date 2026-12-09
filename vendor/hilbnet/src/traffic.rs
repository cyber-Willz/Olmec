//! Spatio-temporal forecasting with HilbNets (paper Section 6, Appendix F.2).
//!
//! Each sensor is a node whose stalk is its `T`-step time window (`d = T`). Input channels are
//! `[z-scored speed, time-of-day]`; targets are the next `t_out` speeds per node. Data can be
//! loaded from CSV (METR-LA / PEMS-BAY style) or generated synthetically.

use crate::linalg::Mat;
use crate::model::{masked_l1, Activation, Grads, HilbNet, HilbNetConfig};
use crate::optim::{clip_global_norm, cosine_lr, Adam};
use crate::sheaf::{Graph, Normalization, SheafLaplacian};
use crate::transport::{TransportKind, TransportParams};
use rand::seq::SliceRandom;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use std::time::Instant;

pub struct TrafficData {
    pub n: usize,
    pub steps: usize,
    /// `steps x n`, row-major. Zero means missing.
    pub speeds: Vec<f64>,
    /// `n x n` weight matrix (symmetrised and thresholded when building the graph).
    pub adj: Mat,
    pub steps_per_day: usize,
}

impl TrafficData {
    #[inline]
    pub fn speed(&self, t: usize, i: usize) -> f64 {
        self.speeds[t * self.n + i]
    }

    /// Synthetic stand-in: sensors on a unit square, delayed rush-hour waves that travel
    /// across space (so neighbouring time series are phase-shifted copies), plus incidents.
    pub fn synthetic(n: usize, days: usize, seed: u64) -> TrafficData {
        let mut rng = StdRng::seed_from_u64(seed);
        let spd = 288usize;
        let pos: Vec<(f64, f64)> = (0..n).map(|_| (rng.gen(), rng.gen())).collect();
        let dist = |a: usize, b: usize| ((pos[a].0 - pos[b].0).powi(2) + (pos[a].1 - pos[b].1).powi(2)).sqrt();
        let mut ds = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                ds.push(dist(i, j));
            }
        }
        let mean = ds.iter().sum::<f64>() / ds.len() as f64;
        let sigma2 = ds.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ds.len() as f64;
        let adj = Mat::from_fn(n, n, |i, j| if i == j { 0.0 } else { (-dist(i, j).powi(2) / sigma2.max(1e-9)).exp() });
        let steps = days * spd;
        let amp: Vec<f64> = (0..n).map(|_| 0.6 + 0.6 * rng.gen::<f64>()).collect();
        let delay: Vec<f64> = pos.iter().map(|p| 30.0 * p.0 + 10.0 * p.1).collect();
        let mut speeds = vec![0.0; steps * n];
        let mut noise = vec![0.0; n];
        // incidents: (source, start, duration)
        let n_inc = days * 3;
        let incidents: Vec<(usize, f64, f64)> = (0..n_inc)
            .map(|_| (rng.gen_range(0..n), rng.gen_range(0.0..steps as f64), rng.gen_range(6.0..18.0)))
            .collect();
        for t in 0..steps {
            let tod = (t % spd) as f64;
            let weekend = (t / spd) % 7 >= 5;
            for i in 0..n {
                let tt = tod - delay[i];
                let c = (-(tt - 96.0).powi(2) / (2.0 * 18.0f64.powi(2))).exp()
                    + 1.2 * (-(tt - 204.0).powi(2) / (2.0 * 24.0f64.powi(2))).exp();
                let a = amp[i] * if weekend { 0.3 } else { 1.0 };
                let mut v = 65.0 - 25.0 * a * c;
                for &(src, start, dur) in &incidents {
                    let dd = dist(src, i);
                    let lag = 40.0 * dd;
                    let x = t as f64 - start - lag;
                    if x >= 0.0 && x < dur {
                        v -= 20.0 * (-dd / 0.2).exp();
                    }
                }
                let z: f64 = StandardNormal.sample(&mut rng);
                noise[i] = 0.8 * noise[i] + 1.2 * z;
                speeds[t * n + i] = (v + noise[i]).clamp(3.0, 80.0);
            }
        }
        TrafficData { n, steps, speeds, adj, steps_per_day: spd }
    }

    /// Load `speeds.csv` (rows = time, cols = sensors) and `adj.csv` (`n x n`).
    /// A non-numeric first row is treated as a header.
    pub fn from_csv(speeds_path: &str, adj_path: &str, steps_per_day: usize) -> Result<TrafficData, String> {
        let read = |path: &str| -> Result<Vec<Vec<f64>>, String> {
            let txt = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let mut rows = Vec::new();
            for (ln, line) in txt.lines().enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                let parsed: Result<Vec<f64>, _> = line.split(',').map(|x| x.trim().parse::<f64>()).collect();
                match parsed {
                    Ok(r) => rows.push(r),
                    Err(_) if ln == 0 => continue,
                    Err(e) => return Err(format!("{path}:{}: {e}", ln + 1)),
                }
            }
            Ok(rows)
        };
        let sp = read(speeds_path)?;
        let aj = read(adj_path)?;
        let n = sp.first().map(|r| r.len()).ok_or("empty speeds file")?;
        if aj.len() != n || aj.iter().any(|r| r.len() != n) {
            return Err(format!("adjacency must be {n}x{n}"));
        }
        if sp.iter().any(|r| r.len() != n) {
            return Err("ragged speeds file".into());
        }
        let steps = sp.len();
        Ok(TrafficData {
            n,
            steps,
            speeds: sp.into_iter().flatten().collect(),
            adj: Mat::from_vec(n, n, aj.into_iter().flatten().collect()),
            steps_per_day,
        })
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub kind: TransportKind,
    pub channels_hidden: Vec<usize>,
    pub order: usize,
    pub t_in: usize,
    pub t_out: usize,
    pub epochs: usize,
    pub patience: usize,
    pub batch: usize,
    pub lr: f64,
    pub lr_min: f64,
    pub clip: f64,
    pub lambda_reg: f64,
    pub edge_threshold: f64,
    pub normalization: Normalization,
    pub max_train: Option<usize>,
    pub max_eval: Option<usize>,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            kind: TransportKind::Circulant,
            channels_hidden: vec![16, 32],
            order: 2,
            t_in: 12,
            t_out: 12,
            epochs: 20,
            patience: 20,
            batch: 32,
            lr: 5e-3,
            lr_min: 1e-6,
            clip: 5.0,
            lambda_reg: 0.01,
            edge_threshold: 0.1,
            normalization: Normalization::Symmetric,
            max_train: None,
            max_eval: None,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HorizonMetrics {
    pub horizon: usize,
    pub mae: f64,
    pub rmse: f64,
    pub mape: f64,
}

#[derive(Clone, Debug)]
pub struct TrainReport {
    pub n_params: usize,
    pub n_edges: usize,
    pub best_val_mae: f64,
    pub test: Vec<HorizonMetrics>,
    pub persistence: Vec<HorizonMetrics>,
    pub seconds: f64,
}

struct Scaler {
    mean: f64,
    std: f64,
}

struct Sample {
    x: Mat,
    y: Mat,
    mask: Mat,
    raw: Mat,
}

fn make_sample(data: &TrafficData, sc: &Scaler, start: usize, t_in: usize, t_out: usize) -> Sample {
    let n = data.n;
    let mut x = Mat::zeros(n * t_in, 2);
    let mut y = Mat::zeros(n, t_out);
    let mut mask = Mat::zeros(n, t_out);
    let mut raw = Mat::zeros(n, t_out);
    for i in 0..n {
        for t in 0..t_in {
            let tt = start + t;
            x.set(i * t_in + t, 0, (data.speed(tt, i) - sc.mean) / sc.std);
            x.set(i * t_in + t, 1, (tt % data.steps_per_day) as f64 / data.steps_per_day as f64);
        }
        for h in 0..t_out {
            let v = data.speed(start + t_in + h, i);
            raw.set(i, h, v);
            y.set(i, h, (v - sc.mean) / sc.std);
            mask.set(i, h, if v > 0.0 { 1.0 } else { 0.0 });
        }
    }
    Sample { x, y, mask, raw }
}

/// Kernel-alignment regulariser (eq. 15): `-mean_e kappa(P_e s_j, s_i)` with an RBF kernel on the
/// speed channel of the input window. Adds `lambda * dReg/dP_e` to `g` and returns the value.
pub fn kernel_reg(lap: &SheafLaplacian, x: &Mat, lambda: f64, g: &mut [Mat]) -> f64 {
    let d = lap.d;
    let h2 = d as f64;
    let ne = lap.edges.len().max(1) as f64;
    let mut total = 0.0;
    for (e, edge) in lap.edges.iter().enumerate() {
        let si: Vec<f64> = (0..d).map(|t| x.at(edge.i * d + t, 0)).collect();
        let sj: Vec<f64> = (0..d).map(|t| x.at(edge.j * d + t, 0)).collect();
        let p = &lap.transports[e];
        let a: Vec<f64> = (0..d).map(|r| (0..d).map(|c| p.at(r, c) * sj[c]).sum::<f64>() - si[r]).collect();
        let kappa = (-a.iter().map(|v| v * v).sum::<f64>() / (2.0 * h2)).exp();
        total -= kappa / ne;
        let f = lambda * kappa / h2 / ne;
        for r in 0..d {
            for c in 0..d {
                g[e].data[r * d + c] += f * a[r] * sj[c];
            }
        }
    }
    total
}

fn evaluate(
    net: &HilbNet,
    lap: &SheafLaplacian,
    data: &TrafficData,
    sc: &Scaler,
    starts: &[usize],
    cfg: &TrainConfig,
) -> (f64, Vec<HorizonMetrics>, Vec<HorizonMetrics>) {
    let hs: Vec<usize> = [3usize, 6, 12].iter().cloned().filter(|&h| h <= cfg.t_out).collect();
    let mut acc = vec![(0.0, 0.0, 0.0, 0.0); hs.len()]; // abs, sq, ape, count
    let mut pacc = acc.clone();
    let (mut all_abs, mut all_cnt) = (0.0f64, 0.0f64);
    for &s in starts {
        let smp = make_sample(data, sc, s, cfg.t_in, cfg.t_out);
        let (pred, _) = net.forward(lap, &smp.x);
        for i in 0..data.n {
            let last = data.speed(s + cfg.t_in - 1, i);
            for (k, &h) in hs.iter().enumerate() {
                let tv = smp.raw.at(i, h - 1);
                if tv > 0.0 {
                    let pv = pred.at(i, h - 1) * sc.std + sc.mean;
                    acc[k].0 += (pv - tv).abs();
                    acc[k].1 += (pv - tv).powi(2);
                    acc[k].2 += (pv - tv).abs() / tv;
                    acc[k].3 += 1.0;
                    pacc[k].0 += (last - tv).abs();
                    pacc[k].1 += (last - tv).powi(2);
                    pacc[k].2 += (last - tv).abs() / tv;
                    pacc[k].3 += 1.0;
                }
            }
            for h in 0..cfg.t_out {
                if smp.mask.at(i, h) > 0.0 {
                    all_abs += (pred.at(i, h) * sc.std + sc.mean - smp.raw.at(i, h)).abs();
                    all_cnt += 1.0;
                }
            }
        }
    }
    let fin = |a: &Vec<(f64, f64, f64, f64)>| {
        hs.iter()
            .zip(a.iter())
            .map(|(&h, v)| HorizonMetrics {
                horizon: h,
                mae: v.0 / v.3.max(1.0),
                rmse: (v.1 / v.3.max(1.0)).sqrt(),
                mape: 100.0 * v.2 / v.3.max(1.0),
            })
            .collect::<Vec<_>>()
    };
    (all_abs / all_cnt.max(1.0), fin(&acc), fin(&pacc))
}

pub fn train_and_eval(data: &TrafficData, cfg: &TrainConfig, mut log: impl FnMut(&str)) -> TrainReport {
    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let graph = Graph::from_weight_matrix(&data.adj, cfg.edge_threshold);
    let ne = graph.edges.len();
    let nwin = data.steps - cfg.t_in - cfg.t_out + 1;
    let (n_tr, n_va) = ((nwin as f64 * 0.7) as usize, (nwin as f64 * 0.1) as usize);
    let train: Vec<usize> = (0..n_tr).collect();
    let val: Vec<usize> = (n_tr..n_tr + n_va).collect();
    let test: Vec<usize> = (n_tr + n_va..nwin).collect();
    let cap = |v: &Vec<usize>, m: Option<usize>| -> Vec<usize> {
        match m {
            Some(k) if k < v.len() => (0..k).map(|i| v[i * v.len() / k]).collect(),
            _ => v.clone(),
        }
    };
    let (train, val, test) = (cap(&train, cfg.max_train), cap(&val, cfg.max_eval), cap(&test, cfg.max_eval));

    // scaler from non-missing training entries
    let (mut s, mut s2, mut c) = (0.0f64, 0.0f64, 0.0f64);
    for t in 0..(n_tr + cfg.t_in) {
        for i in 0..data.n {
            let v = data.speed(t, i);
            if v > 0.0 {
                s += v;
                s2 += v * v;
                c += 1.0;
            }
        }
    }
    let mean = s / c;
    let sc = Scaler { mean, std: (s2 / c - mean * mean).max(1e-9).sqrt() };

    let mut channels = vec![2];
    channels.extend(cfg.channels_hidden.iter().cloned());
    let ncfg = HilbNetConfig {
        n: data.n,
        d: cfg.t_in,
        channels,
        order: cfg.order,
        t_out: cfg.t_out,
        activation: Activation::Relu,
    };
    let mut net = HilbNet::new(ncfg.clone(), &mut rng);
    let mut tp = TransportParams::new_near_identity(cfg.kind, cfg.t_in, ne, 0.1, &mut rng);
    let mut lap = SheafLaplacian::new(&graph, cfg.t_in, tp.matrices(), cfg.normalization);
    let n_params = net.n_params() + tp.n_params();
    log(&format!(
        "{}: nodes={} edges={} params={} (transport {}) train/val/test windows={}/{}/{}",
        cfg.kind.name(),
        data.n,
        ne,
        n_params,
        tp.n_params(),
        train.len(),
        val.len(),
        test.len()
    ));

    let (mut opt_c, mut opt_r, mut opt_t) = (Adam::new(net.conv.len()), Adam::new(net.readout.len()), Adam::new(tp.n_params()));
    let total_steps = cfg.epochs * train.len().div_ceil(cfg.batch);
    let mut step = 0;
    let (mut best_val, mut best_state, mut since) = (f64::INFINITY, (net.clone(), tp.clone()), 0usize);
    let mut order: Vec<usize> = train.clone();
    for epoch in 0..cfg.epochs {
        order.shuffle(&mut rng);
        let mut ep_loss = 0.0;
        for chunk in order.chunks(cfg.batch) {
            let mut g = Grads::zeros(&ncfg, ne);
            for &s in chunk {
                let smp = make_sample(data, &sc, s, cfg.t_in, cfg.t_out);
                let (pred, cache) = net.forward(&lap, &smp.x);
                let (l, dpred) = masked_l1(&pred, &smp.y, &smp.mask);
                ep_loss += l;
                net.backward(&lap, &cache, &dpred, &mut g);
                if cfg.lambda_reg > 0.0 && cfg.kind != TransportKind::Identity {
                    kernel_reg(&lap, &smp.x, cfg.lambda_reg, &mut g.transports);
                }
            }
            g.scale(1.0 / chunk.len() as f64);
            let mut tg = tp.backward(&g.transports);
            clip_global_norm(&mut [&mut g.conv, &mut g.readout, &mut tg], cfg.clip);
            let lr = cosine_lr(cfg.lr, cfg.lr_min, step, total_steps);
            step += 1;
            opt_c.step(&mut net.conv, &g.conv, lr);
            opt_r.step(&mut net.readout, &g.readout, lr);
            if tp.n_params() > 0 {
                opt_t.step(&mut tp.params, &tg, lr);
                lap.set_transports(tp.matrices());
            }
        }
        let (val_mae, _, _) = evaluate(&net, &lap, data, &sc, &val, cfg);
        log(&format!(
            "  epoch {:3}  train L1(z) {:.4}  val MAE(all horizons) {:.4}",
            epoch + 1,
            ep_loss / train.len() as f64,
            val_mae
        ));
        if val_mae < best_val {
            best_val = val_mae;
            best_state = (net.clone(), tp.clone());
            since = 0;
        } else {
            since += 1;
            if since >= cfg.patience {
                log("  early stopping");
                break;
            }
        }
    }
    net = best_state.0;
    tp = best_state.1;
    lap.set_transports(tp.matrices());
    let (_, test_m, pers) = evaluate(&net, &lap, data, &sc, &test, cfg);
    TrainReport { n_params, n_edges: ne, best_val_mae: best_val, test: test_m, persistence: pers, seconds: t0.elapsed().as_secs_f64() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_reg_gradient_matches_finite_differences() {
        let mut rng = StdRng::seed_from_u64(5);
        let g = Graph {
            n: 3,
            edges: vec![crate::sheaf::Edge { i: 0, j: 1, w: 1.0 }, crate::sheaf::Edge { i: 1, j: 2, w: 1.0 }],
        };
        let d = 4;
        let tp = TransportParams::new_random(TransportKind::Householder { r: 2 }, d, 2, &mut rng);
        let x = Mat::randn(3 * d, 2, 1.0, &mut rng);
        let lap = SheafLaplacian::new(&g, d, tp.matrices(), Normalization::None);
        let mut grad = vec![Mat::zeros(d, d); 2];
        kernel_reg(&lap, &x, 1.0, &mut grad);
        let h = 1e-6;
        for e in 0..2 {
            for k in 0..d * d {
                let mut up = lap.clone();
                up.transports[e].data[k] += h;
                let mut dn = lap.clone();
                dn.transports[e].data[k] -= h;
                let mut z = vec![Mat::zeros(d, d); 2];
                let fd = (kernel_reg(&up, &x, 1.0, &mut z) - kernel_reg(&dn, &x, 1.0, &mut z)) / (2.0 * h);
                assert!((fd - grad[e].data[k]).abs() < 1e-7, "e{e} k{k}: {fd} vs {}", grad[e].data[k]);
            }
        }
    }

    #[test]
    fn training_beats_persistence_on_synthetic_data() {
        let data = TrafficData::synthetic(20, 14, 0);
        let cfg = TrainConfig {
            kind: TransportKind::Circulant,
            channels_hidden: vec![16, 16],
            epochs: 8,
            max_train: Some(600),
            max_eval: Some(200),
            ..Default::default()
        };
        let rep = train_and_eval(&data, &cfg, |_| {});
        let m12 = rep.test.last().unwrap();
        let p12 = rep.persistence.last().unwrap();
        eprintln!("h=12 MAE model {:.3} vs persistence {:.3}", m12.mae, p12.mae);
        assert!(m12.mae.is_finite());
        assert!(m12.mae < p12.mae, "model should beat last-value persistence at horizon 12");
    }
}
