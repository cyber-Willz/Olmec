use aios::clock::ManualClock;
use aios::embed::HashEmbedder;
use aios::env::Env;
use aios::fund::book::{Book, Limits, Order};
use aios::fund::data::Panel;
use aios::fund::optimize::{self, Constraints, Method};
use aios::fund::{backtest, signals, stats, tools::{install, FundData}};
use aios::hitl::*;
use aios::kernel::{Kernel, RunState, Sys};
use aios::llm::RuleLlm;
use nexgraph::Database;
use std::path::PathBuf;
use std::sync::Arc;

/// Deterministic pseudo-random numbers in (-1, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn panel(t: usize, vols: &[f64], ppy: f64) -> Panel {
    let mut g = Lcg(7);
    Panel {
        dates: (0..t).map(|i| format!("{}-{:02}-28", 2000 + i / 12, i % 12 + 1)).collect(),
        assets: (0..vols.len()).map(|j| format!("A{j}")).collect(),
        r: (0..t).map(|_| vols.iter().map(|v| 0.004 + v * g.next()).collect()).collect(),
        ppy,
    }
}

fn diag(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        c[i * n + i] = v[i] * v[i];
    }
    c
}

#[test]
fn projection_hits_budget_and_bounds_exactly() {
    let w = optimize::project(&[0.9, -0.4, 2.0, 0.3], &[0.0; 4], &[0.5; 4], 1.0);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(w.iter().all(|x| *x >= -1e-12 && *x <= 0.5 + 1e-12), "{w:?}");
}

#[test]
fn optimisers_respect_constraints_and_have_expected_character() {
    let vols = [0.01, 0.02, 0.04, 0.08];
    let cov = diag(&vols);
    let mu = vec![0.0; 4];
    let c = Constraints::long_only(1.0);
    // risk parity on uncorrelated assets: weights proportional to 1/vol
    let rp = optimize::solve(Method::RiskParity, &mu, &cov, &c).unwrap();
    let inv: Vec<f64> = vols.iter().map(|v| 1.0 / v).collect();
    let s: f64 = inv.iter().sum();
    for (w, i) in rp.iter().zip(&inv) {
        assert!((w - i / s).abs() < 2e-3, "{rp:?}");
    }
    let rc = optimize::risk_contrib(&rp, &cov);
    assert!(rc.iter().all(|x| (x - 0.25).abs() < 5e-3), "{rc:?}");
    // min variance beats equal weight
    let mv = optimize::solve(Method::MinVariance, &mu, &cov, &c).unwrap();
    let iv2: Vec<f64> = vols.iter().map(|v| 1.0 / (v * v)).collect();
    let s2: f64 = iv2.iter().sum();
    for (w, i) in mv.iter().zip(&iv2) {
        assert!((w - i / s2).abs() < 2e-3, "min-variance on a diagonal covariance is proportional to 1/var: {mv:?}");
    }
    let ew = vec![0.25; 4];
    assert!(optimize::quad(&mv, &cov) < optimize::quad(&ew, &cov));
    // every method: budget 1, long-only, cap respected
    let capped = Constraints::long_only(0.4);
    for m in Method::ALL {
        let w = optimize::solve(m, &[0.01, 0.02, 0.015, 0.005], &cov, &capped).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6, "{m:?} {w:?}");
        assert!(w.iter().all(|x| *x >= -1e-9), "{m:?} {w:?}");
        if !matches!(m, Method::EqualWeight | Method::InverseVol | Method::RiskParity | Method::Hrp) {
            assert!(w.iter().all(|x| *x <= 0.4 + 1e-6), "{m:?} {w:?}");
        }
    }
    // infeasible bounds are reported, not silently violated
    assert!(optimize::solve(Method::MinVariance, &mu, &cov, &Constraints::long_only(0.2)).is_err());
}

#[test]
fn risk_parity_equalises_risk_on_correlated_assets() {
    // factor-structured covariance with strong correlations: vols 5..12%, one factor
    let n = 8;
    let vol: Vec<f64> = (0..n).map(|i| 0.05 + 0.01 * i as f64).collect();
    let load: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { -0.4 } else { 0.5 + 0.05 * i as f64 }).collect();
    let mut cov = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let rho = if i == j { 1.0 } else { (load[i] * load[j]).clamp(-0.9, 0.9) };
            cov[i * n + j] = rho * vol[i] * vol[j];
        }
    }
    let w = optimize::risk_parity(&cov);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-9 && w.iter().all(|x| *x > 0.0), "{w:?}");
    let rc = optimize::risk_contrib(&w, &cov);
    assert!(rc.iter().all(|x| (x - 1.0 / n as f64).abs() < 1e-6), "risk contributions not equal: {rc:?}");
}

#[test]
fn ledoit_wolf_intensity_is_a_proper_fraction() {
    let p = panel(60, &[0.02, 0.03, 0.01], 12.0);
    let (_, d) = stats::ledoit_wolf(&p.r);
    assert!((0.0..=1.0).contains(&d), "{d}");
}

#[test]
fn backtest_has_no_lookahead_and_costs_hurt() {
    let vols = [0.02, 0.03, 0.04, 0.05];
    let full = panel(120, &vols, 12.0);
    let mut cfg = backtest::BtConfig::new(Method::RiskParity);
    cfg.lookback = 24;
    let a = backtest::run(&full, &cfg).unwrap();
    // change the last period wildly: every earlier net return must be identical
    let mut bad = full.clone();
    bad.r.last_mut().unwrap().iter_mut().for_each(|x| *x = 5.0);
    let b = backtest::run(&bad, &cfg).unwrap();
    let n = a.net.len();
    assert_eq!(&a.net[..n - 1], &b.net[..n - 1], "past results changed when the future changed");
    // higher costs lower the compounded result
    cfg.cost_bps = 200.0;
    let c = backtest::run(&full, &cfg).unwrap();
    assert!(c.metrics.ann_return < a.metrics.ann_return);
    assert!(backtest::run(&panel(10, &vols, 12.0), &cfg).is_err(), "too little history must error");
}

#[test]
fn spearman_and_ic_harness() {
    assert!((signals::spearman(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]) - 1.0).abs() < 1e-12);
    assert!((signals::spearman(&[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
    let mut g = Lcg(3);
    let rows: Vec<signals::ConsensusRow> = (0..4)
        .flat_map(|q| (0..60).map(move |i| (q, i)))
        .map(|(q, i)| signals::ConsensusRow { quarter: format!("2020Q{q}"), ticker: format!("T{i}"), hold_ratio: 0.0, d_hold_ratio: 0.0, fwd: g.next() * 0.1 })
        .collect();
    let perfect = signals::evaluate(&rows, "perfect", &|r| r.fwd);
    assert!(perfect.mean_ic > 0.99);
    let junk = signals::evaluate(&rows, "junk", &|r| r.ticker.len() as f64 + r.hold_ratio);
    assert!(junk.mean_ic.abs() < 0.3, "{}", junk.mean_ic);
}

fn book_env() -> Env {
    Env::new(Arc::new(Database::in_memory()), Arc::new(HashEmbedder::default()), Arc::new(ManualClock::new(1_000))).unwrap()
}
fn px(kv: &[(&str, f64)]) -> aios::fund::book::Prices {
    kv.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

#[test]
fn book_conserves_value_and_enforces_hard_limits_atomically() {
    let b = Book::new(book_env()).unwrap();
    assert!(b.plan(&Default::default(), &px(&[]), false).is_err(), "no book yet");
    b.open(100_000.0).unwrap();
    assert!(b.open(5.0).is_err(), "only one book");
    let lim = Limits::default();
    let ok = vec![Order { ticker: "AAA".into(), qty: 100.0, price: 100.0 }, Order { ticker: "BBB".into(), qty: 200.0, price: 50.0 }];
    b.execute(&ok, &lim, "pm").unwrap();
    let s = b.snapshot().unwrap();
    let fees = 20_000.0 * lim.fee_bps / 1e4;
    assert!((s.nav() - (100_000.0 - fees)).abs() < 1e-6, "NAV only falls by fees: {}", s.nav());
    assert_eq!(b.fill_count(), 2);
    // breach: 60% in one name. Nothing may change, not even the other (valid) order in the same batch.
    let bad = vec![Order { ticker: "BBB".into(), qty: -50.0, price: 50.0 }, Order { ticker: "CCC".into(), qty: 600.0, price: 100.0 }];
    let err = b.execute(&bad, &lim, "pm").unwrap_err().to_string();
    assert!(err.contains("nothing executed") && err.contains("CCC"), "{err}");
    let s2 = b.snapshot().unwrap();
    assert_eq!((s2.cash, b.fill_count()), (s.cash, 2));
    assert_eq!(s2.positions.iter().find(|p| p.ticker == "BBB").unwrap().qty, 200.0);
    // no shorting, no leverage
    assert!(b.execute(&[Order { ticker: "ZZZ".into(), qty: -1.0, price: 10.0 }], &lim, "pm").is_err());
    assert!(b.execute(&[Order { ticker: "AAA".into(), qty: -101.0, price: 100.0 }], &lim, "pm").is_err());
    let lev = Limits { max_weight: 5.0, min_cash: 0.0, ..lim.clone() };
    assert!(b.execute(&[Order { ticker: "AAA".into(), qty: 2000.0, price: 100.0 }], &lev, "pm").is_err(), "cash may not go negative");
    // marking moves NAV and the peak; drawdown follows
    let m = b.mark(&px(&[("AAA", 150.0)])).unwrap();
    assert!(m.nav() > s.nav() && m.drawdown().abs() < 1e-12);
    let m2 = b.mark(&px(&[("AAA", 50.0)])).unwrap();
    assert!(m2.drawdown() > 0.0);
    // plan: whole shares only, sells before buys
    let o = b.plan(&[("AAA".to_string(), 0.0), ("BBB".to_string(), 0.15)].into_iter().collect(), &px(&[("AAA", 50.0), ("BBB", 50.0)]), false).unwrap();
    assert!(o.iter().all(|o| o.qty.fract() == 0.0));
    assert!(o[0].qty < 0.0);
}

// ---- kernel integration on synthetic datasets -------------------------------------------------------

fn data_root() -> PathBuf {
    let root = std::env::temp_dir().join(format!("aios_fund_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("archive_6")).unwrap();
    std::fs::create_dir_all(root.join("archive_7")).unwrap();
    let names = ["AAPL", "AMZN", "GOOGL", "META", "NFLX", "MSFT"];
    let mut g = Lcg(11);
    let mut px = vec![100.0f64; names.len()];
    let mut wide = String::from("Date,AAPL,AMZN,GOOGL,META,NFLX\n");
    let mut single: Vec<String> = vec![String::from("Date,Close\n"); 3];
    for d in 0..400 {
        let date = format!("{}-{:02}-{:02}", 2020 + d / 336, (d % 336) / 28 + 1, d % 28 + 1);
        for (j, p) in px.iter_mut().enumerate() {
            *p *= 1.0 + 0.0005 + 0.01 * (1.0 + j as f64 * 0.3) * g.next();
        }
        wide += &format!("{date},{:.4},{:.4},{:.4},{:.4},{:.4}\n", px[0], px[1], px[2], px[3], px[4]);
        single[0] += &format!("{date},{:.4}\n", px[0]);
        single[1] += &format!("{date},{:.4}\n", px[5]);
        single[2] += &format!("{date},{:.4}\n", px[2]);
    }
    std::fs::write(root.join("archive_6/faang_stocks.csv"), wide).unwrap();
    for (n, s) in ["AAPL", "MSFT", "GOOGL"].iter().zip(single) {
        std::fs::write(root.join(format!("archive_7/{n}.csv")), s).unwrap();
    }
    root
}

fn desk(reviewer: Arc<dyn Reviewer>, root: &PathBuf) -> Kernel {
    let env = book_env();
    let mut k = Kernel::with(env, Arc::new(RuleLlm), reviewer, b"test-key");
    install(&mut k, FundData::new(root)).unwrap();
    k
}

fn approve(k: &Kernel, id: u64, by: &str) {
    k.decide(id, Decision::Approve { by: by.into(), note: String::new() }).unwrap();
}

#[test]
fn desk_end_to_end_with_gates_capabilities_and_audit() {
    let root = data_root();
    let k = desk(Arc::new(QueueReviewer), &root);
    let book = Book::new(k.env.clone()).unwrap();

    // opening a book is high risk: it waits for a human
    let (pid, st) = k.run_goal("pm", "open the book with 1,000,000").unwrap();
    let RunState::Blocked(id) = st else { panic!("{st:?}") };
    assert!(book.snapshot().is_none(), "nothing happens before approval");
    approve(&k, id, "cio");
    assert!(matches!(k.run(pid).unwrap(), RunState::Done(_)));
    assert_eq!(book.snapshot().unwrap().cash, 1_000_000.0);

    // research tools are low risk and run unattended; the quant can analyse but not trade
    let (_, st) = k.run_goal("quant", "backtest risk parity on the equities").unwrap();
    assert!(matches!(&st, RunState::Done(r) if r.contains("risk-parity")), "{st:?}");
    let qpid = k.spawn("quant", "try to trade").unwrap();
    assert!(matches!(k.syscall(qpid, "book_rebalance", &Default::default()).unwrap(), Sys::Denied(_)));
    let rpid = k.spawn("risk_officer", "try to trade").unwrap();
    assert!(matches!(k.syscall(rpid, "book_open", &Default::default()).unwrap(), Sys::Denied(_)));

    // a full rebalance is critical: one approver is not enough, two distinct ones are
    let (pid, st) = k.run_goal("pm", "rebalance to risk parity on equities, max 20% per name").unwrap();
    let RunState::Blocked(id) = st else { panic!("{st:?}") };
    approve(&k, id, "pm-lead");
    assert!(matches!(k.run(pid).unwrap(), RunState::Blocked(_)), "one approver must not suffice");
    assert!(book.snapshot().unwrap().positions.is_empty());
    approve(&k, id, "cio");
    let st = k.run(pid).unwrap();
    assert!(matches!(&st, RunState::Done(r) if r.contains("rebalance executed")), "{st:?}");
    let s = book.snapshot().unwrap();
    assert!(s.positions.len() >= 5);
    assert!(s.weights().values().all(|w| *w <= 0.20 + 1e-9), "{:?}", s.weights());
    assert!(s.cash >= 0.02 * s.nav() - 1.0, "min cash respected: {} of {}", s.cash, s.nav());
    let fills = book.fill_count();
    let cash = s.cash;

    // a hard-limit breach stays refused even with both approvals; the book is untouched
    let (pid, st) = k.run_goal("pm", "rebalance AAPL=0.60").unwrap();
    let RunState::Blocked(id) = st else { panic!("{st:?}") };
    approve(&k, id, "pm-lead");
    approve(&k, id, "cio");
    let st = k.run(pid).unwrap();
    assert!(format!("{st:?}").contains("hard limit breach"), "{st:?}");
    let s2 = book.snapshot().unwrap();
    assert_eq!((book.fill_count(), s2.cash), (fills, cash));

    // read-only views for the risk officer
    let (_, st) = k.run_goal("risk_officer", "book risk").unwrap();
    assert!(matches!(&st, RunState::Done(r) if r.contains("risk share")), "{st:?}");
    let (_, st) = k.run_goal("risk_officer", "show the book").unwrap();
    assert!(matches!(&st, RunState::Done(r) if r.contains("NAV")), "{st:?}");

    // the orchestrator routes fund goals to the right specialist
    let (_, st) = k.run_goal("orchestrator", "optimize target weights on the equities with hrp").unwrap();
    assert!(matches!(&st, RunState::Done(r) if r.contains("quant") && r.contains("hrp")), "{st:?}");

    // and every step is on the tamper-evident log
    assert!(k.audit.verify().is_ok());
    let _ = std::fs::remove_dir_all(root);
}
