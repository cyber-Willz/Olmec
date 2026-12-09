//! Hedge-fund portfolio management on top of the AI-OS kernel.
//!
//! * `data`, `csv`: loaders (prices, EDHEC hedge-fund indices, multi-asset returns, Fama-French).
//! * `stats`, `optimize`, `factor`, `backtest`: risk analytics, constrained optimisers (min-variance,
//!   max-Sharpe, risk parity, HRP), factor / style attribution, walk-forward backtester.
//! * `signals`: 13F consensus, insider and filing-quality ideas (with an IC evaluation harness).
//! * `book`: the paper-trading book in NexGraph: positions, cash, NAV, risk limits, atomic execution.
//! * `tools`: agent tools that put all of it behind the kernel's capability / risk / human gate.
//!
//! Paper trading only: there is no broker connection.

pub mod backtest;
pub mod book;
pub mod csv;
pub mod data;
pub mod factor;
pub mod optimize;
pub mod signals;
pub mod stats;
pub mod tools;
