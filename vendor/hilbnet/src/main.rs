use hilbnet::gaussian::Connection;
use hilbnet::recovery::{run_recovery, RecoveryConfig};
use hilbnet::sheaf::Normalization;
use hilbnet::traffic::{train_and_eval, TrafficData, TrainConfig};
use hilbnet::transport::TransportKind;
use std::collections::HashMap;

const HELP: &str = "hilbnet -- HilbNets (Hilbert bundles / cellular sheaves) in Rust

USAGE:
  hilbnet recover [--p 4] [--n 64] [--knn 8] [--epochs 2000] [--lr 5e-3] [--r 16]
                  [--classes free,circulant,identity] [--connection derived|metric|paper] [--seed 0]
  hilbnet traffic [--synthetic [--nodes 30] [--days 14] | --speeds F.csv --adj A.csv]
                  [--transport identity|circulant|free|all] [--epochs 20] [--batch 32] [--lr 5e-3]
                  [--hidden 16,32] [--order 2] [--r 8] [--lambda 0.01] [--threshold 0.1]
                  [--norm sym|none] [--max-train N] [--max-eval N] [--steps-per-day 288] [--seed 0]
";

fn parse(args: &[String]) -> HashMap<String, String> {
    let mut m = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                m.insert(k.to_string(), args[i + 1].clone());
                i += 2;
            } else {
                m.insert(k.to_string(), "true".into());
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    m
}

fn get<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str, default: T) -> T {
    m.get(k).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn kind_of(s: &str, r: usize) -> TransportKind {
    match s {
        "identity" | "gcn" => TransportKind::Identity,
        "circulant" => TransportKind::Circulant,
        "free" | "householder" => TransportKind::Householder { r },
        other => {
            eprintln!("unknown transport class '{other}'");
            std::process::exit(2)
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().cloned() else {
        print!("{HELP}");
        return;
    };
    let m = parse(&args[1..]);
    match cmd.as_str() {
        "recover" => {
            let d = RecoveryConfig::default();
            let cfg = RecoveryConfig {
                p: get(&m, "p", d.p),
                n: get(&m, "n", d.n),
                knn: get(&m, "knn", d.knn),
                epochs: get(&m, "epochs", d.epochs),
                lr: get(&m, "lr", d.lr),
                householder_r: get(&m, "r", d.householder_r),
                seed: get(&m, "seed", d.seed),
                connection: match m.get("connection").map(|s| s.as_str()) {
                    Some("metric") => Connection::MetricFd,
                    Some("paper") => Connection::Paper,
                    _ => Connection::Derived,
                },
                ..d
            };
            let classes = m.get("classes").cloned().unwrap_or("free,circulant,identity".into());
            let kinds: Vec<TransportKind> = classes.split(',').map(|c| kind_of(c, cfg.householder_r)).collect();
            let rep = run_recovery(&cfg, &kinds, |s| eprintln!("{s}"));
            println!("\nTransport recovery  (n={}, d={}, edges={}, max|PtP-I| of targets = {:.1e})", cfg.n, rep.d, rep.n_edges, rep.target_orthogonality_error);
            println!("{:<32} {:>12} {:>12} {:>9}", "class", "empirical", "theory", "params");
            for r in rep.rows {
                println!("{:<32} {:>12.3e} {:>12} {:>9}", r.class, r.empirical, r.theory.map(|t| format!("{t:.3e}")).unwrap_or("-".into()), r.n_params);
            }
        }
        "traffic" => {
            let data = if let (Some(s), Some(a)) = (m.get("speeds"), m.get("adj")) {
                TrafficData::from_csv(s, a, get(&m, "steps-per-day", 288)).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1)
                })
            } else {
                eprintln!("(no CSV given: using the synthetic generator)");
                TrafficData::synthetic(get(&m, "nodes", 30), get(&m, "days", 14), get(&m, "seed", 0))
            };
            let r = get(&m, "r", 8usize);
            let which = m.get("transport").cloned().unwrap_or("all".into());
            let kinds: Vec<TransportKind> = if which == "all" {
                vec![TransportKind::Identity, TransportKind::Circulant, TransportKind::Householder { r }]
            } else {
                vec![kind_of(&which, r)]
            };
            let d = TrainConfig::default();
            let hidden: Vec<usize> = m.get("hidden").map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(d.channels_hidden.clone());
            let mut results = Vec::new();
            for kind in kinds {
                let cfg = TrainConfig {
                    kind,
                    channels_hidden: hidden.clone(),
                    order: get(&m, "order", d.order),
                    epochs: get(&m, "epochs", d.epochs),
                    batch: get(&m, "batch", d.batch),
                    lr: get(&m, "lr", d.lr),
                    lambda_reg: get(&m, "lambda", d.lambda_reg),
                    edge_threshold: get(&m, "threshold", d.edge_threshold),
                    normalization: if m.get("norm").map(|s| s.as_str()) == Some("none") { Normalization::None } else { Normalization::Symmetric },
                    max_train: m.get("max-train").and_then(|v| v.parse().ok()),
                    max_eval: m.get("max-eval").and_then(|v| v.parse().ok()),
                    seed: get(&m, "seed", d.seed),
                    ..d.clone()
                };
                let rep = train_and_eval(&data, &cfg, |s| eprintln!("{s}"));
                results.push((kind, rep));
            }
            println!("\n{:<32} {:>8} | {:^23} | {:^23} | {:^23}", "model", "params", "h=3 MAE/RMSE/MAPE", "h=6", "h=12");
            for (k, rep) in &results {
                let cells: Vec<String> = rep.test.iter().map(|h| format!("{:.3}/{:.3}/{:.2}%", h.mae, h.rmse, h.mape)).collect();
                println!("{:<32} {:>8} | {:^23} | {:^23} | {:^23}", k.name(), rep.n_params, cells.get(0).cloned().unwrap_or_default(), cells.get(1).cloned().unwrap_or_default(), cells.get(2).cloned().unwrap_or_default());
            }
            if let Some((_, rep)) = results.first() {
                let cells: Vec<String> = rep.persistence.iter().map(|h| format!("{:.3}/{:.3}/{:.2}%", h.mae, h.rmse, h.mape)).collect();
                println!("{:<32} {:>8} | {:^23} | {:^23} | {:^23}", "last-value persistence", 0, cells.get(0).cloned().unwrap_or_default(), cells.get(1).cloned().unwrap_or_default(), cells.get(2).cloned().unwrap_or_default());
            }
        }
        _ => print!("{HELP}"),
    }
}
