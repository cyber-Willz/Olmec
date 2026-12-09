//! Paper-trading book persisted in NexGraph (`:Book`, `:Position`, `:Fill` nodes).
//!
//! There is no broker: execution means "update the simulated book at the supplied prices". Orders are
//! validated against **hard limits** as a whole and applied in a single database transaction, so a
//! rebalance either happens completely or not at all. Long-only, no leverage, no shorting.

use crate::env::{f, i, s, Env};
use crate::error::{Error, Result};
use nexgraph::{props, Id, Value};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Limits {
    /// Max weight of any single position after trading (hard).
    pub max_weight: f64,
    /// Minimum cash as a fraction of NAV after trading (hard).
    pub min_cash: f64,
    /// Max number of open positions (hard).
    pub max_positions: usize,
    /// Proportional fee per trade in bps of notional.
    pub fee_bps: f64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_weight: 0.20, min_cash: 0.02, max_positions: 30, fee_bps: 5.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Pos {
    pub ticker: String,
    pub qty: f64,
    pub cost: f64,
    pub mark: f64,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub cash: f64,
    pub initial: f64,
    pub peak: f64,
    pub positions: Vec<Pos>,
}

impl Snapshot {
    pub fn nav(&self) -> f64 {
        self.cash + self.positions.iter().map(|p| p.qty * p.mark).sum::<f64>()
    }
    pub fn drawdown(&self) -> f64 {
        if self.peak > 0.0 { 1.0 - self.nav() / self.peak } else { 0.0 }
    }
    pub fn weights(&self) -> BTreeMap<String, f64> {
        let nav = self.nav();
        self.positions.iter().filter(|p| p.qty > 0.0).map(|p| (p.ticker.clone(), p.qty * p.mark / nav)).collect()
    }
}

#[derive(Clone, Debug)]
pub struct Order {
    pub ticker: String,
    /// Positive = buy, negative = sell (shares; whole shares only).
    pub qty: f64,
    pub price: f64,
}

impl Order {
    pub fn notional(&self) -> f64 {
        (self.qty * self.price).abs()
    }
}

pub type Prices = BTreeMap<String, f64>;

#[derive(Clone)]
pub struct Book {
    env: Env,
}

impl Book {
    pub fn new(env: Env) -> Result<Book> {
        let need = env.db.read(|v| !v.has_prop_index("Position", "ticker"));
        if need {
            let mut t = env.db.begin();
            t.create_property_index("Position", "ticker");
            t.commit()?;
        }
        Ok(Book { env })
    }

    fn book_node(&self) -> Option<Id> {
        self.env.db.read(|v| v.nodes_with_label("Book").into_iter().next())
    }

    /// Create the book with starting cash. Fails if one exists.
    pub fn open(&self, cash: f64) -> Result<()> {
        if cash <= 0.0 || !cash.is_finite() {
            return Err(Error::Invalid("starting cash must be positive".into()));
        }
        if self.book_node().is_some() {
            return Err(Error::Invalid("a book already exists".into()));
        }
        let mut t = self.env.db.begin();
        t.create_node(&["Book"], props([("cash", Value::from(cash)), ("initial", Value::from(cash)), ("peak", Value::from(cash))]))?;
        t.commit()?;
        Ok(())
    }

    pub fn snapshot(&self) -> Option<Snapshot> {
        self.env.db.read(|v| {
            let b = v.node(v.nodes_with_label("Book").into_iter().next()?)?;
            let positions = v
                .nodes_with_label("Position")
                .into_iter()
                .filter_map(|id| v.node(id))
                .filter(|p| f(p, "qty") > 0.0)
                .map(|p| Pos { ticker: s(p, "ticker"), qty: f(p, "qty"), cost: f(p, "cost"), mark: f(p, "mark") })
                .collect();
            Some(Snapshot { cash: f(b, "cash"), initial: f(b, "initial"), peak: f(b, "peak"), positions })
        })
    }

    pub fn fill_count(&self) -> usize {
        self.env.db.read(|v| v.nodes_with_label("Fill").len())
    }

    /// Re-mark positions at `prices` (missing tickers keep their last mark) and update the NAV peak.
    pub fn mark(&self, prices: &Prices) -> Result<Snapshot> {
        let bid = self.book_node().ok_or_else(|| Error::Invalid("no book: open one first".into()))?;
        let ids: Vec<(Id, String)> = self.env.db.read(|v| v.nodes_with_label("Position").into_iter().filter_map(|id| v.node(id).map(|b| (id, s(b, "ticker")))).collect());
        let mut t = self.env.db.begin();
        for (id, tk) in ids {
            if let Some(&p) = prices.get(&tk) {
                t.set_prop(id, "mark", Value::from(p))?;
            }
        }
        t.commit()?;
        let snap = self.snapshot().ok_or_else(|| Error::Invalid("no book".into()))?;
        if snap.nav() > snap.peak {
            let mut t = self.env.db.begin();
            t.set_prop(bid, "peak", Value::from(snap.nav()))?;
            t.commit()?;
        }
        self.snapshot().ok_or_else(|| Error::Invalid("no book".into()))
    }

    /// Turn target weights into whole-share orders (sells first). Held names absent from `targets` are
    /// left alone unless `liquidate_rest`. Prices are required for every ticker traded.
    pub fn plan(&self, targets: &BTreeMap<String, f64>, prices: &Prices, liquidate_rest: bool) -> Result<Vec<Order>> {
        let snap = self.snapshot().ok_or_else(|| Error::Invalid("no book: open one first".into()))?;
        let nav = snap.nav();
        let held: BTreeMap<&str, f64> = snap.positions.iter().map(|p| (p.ticker.as_str(), p.qty)).collect();
        let mut tgt: BTreeMap<String, f64> = targets.clone();
        if liquidate_rest {
            for p in &snap.positions {
                tgt.entry(p.ticker.clone()).or_insert(0.0);
            }
        }
        let mut orders = vec![];
        for (tk, w) in &tgt {
            let px = *prices.get(tk).ok_or_else(|| Error::Invalid(format!("no price for {tk}")))?;
            if !(px > 0.0) {
                return Err(Error::Invalid(format!("bad price for {tk}")));
            }
            let cur = held.get(tk.as_str()).copied().unwrap_or(0.0);
            let want = (w * nav / px).floor().max(0.0);
            let dq = want - cur;
            if dq.abs() >= 1.0 {
                orders.push(Order { ticker: tk.clone(), qty: dq, price: px });
            }
        }
        orders.sort_by(|a, b| a.qty.partial_cmp(&0.0).unwrap().cmp(&b.qty.partial_cmp(&0.0).unwrap()).then(a.ticker.cmp(&b.ticker)));
        Ok(orders)
    }

    /// Check the hard limits on the post-trade book. Returns every violation.
    pub fn violations(&self, orders: &[Order], lim: &Limits) -> Result<Vec<String>> {
        let (post, _fees) = self.apply_in_memory(orders, lim)?;
        let nav = post.nav();
        let mut v = vec![];
        if post.cash < -1e-6 {
            v.push(format!("cash would be negative ({:.2}): no leverage allowed", post.cash));
        } else if post.cash < lim.min_cash * nav - 1e-6 {
            v.push(format!("cash {:.2} below minimum {:.1}% of NAV", post.cash, lim.min_cash * 100.0));
        }
        for (tk, w) in post.weights() {
            if w > lim.max_weight + 1e-9 {
                v.push(format!("{tk} weight {:.1}% exceeds max {:.1}%", w * 100.0, lim.max_weight * 100.0));
            }
        }
        let n = post.positions.iter().filter(|p| p.qty > 0.0).count();
        if n > lim.max_positions {
            v.push(format!("{n} positions exceeds max {}", lim.max_positions));
        }
        Ok(v)
    }

    fn apply_in_memory(&self, orders: &[Order], lim: &Limits) -> Result<(Snapshot, f64)> {
        let mut snap = self.snapshot().ok_or_else(|| Error::Invalid("no book: open one first".into()))?;
        let mut fees = 0.0;
        for o in orders {
            if !(o.price > 0.0) || !o.qty.is_finite() || o.qty.fract() != 0.0 {
                return Err(Error::Invalid(format!("bad order for {}", o.ticker)));
            }
            let fee = o.notional() * lim.fee_bps / 1e4;
            fees += fee;
            snap.cash -= o.qty * o.price + fee;
            match snap.positions.iter_mut().find(|p| p.ticker == o.ticker) {
                Some(p) => {
                    if o.qty > 0.0 {
                        p.cost = (p.cost * p.qty + o.price * o.qty) / (p.qty + o.qty);
                    }
                    p.qty += o.qty;
                    p.mark = o.price;
                    if p.qty < -1e-9 {
                        return Err(Error::Invalid(format!("cannot sell more {} than held (no shorting)", o.ticker)));
                    }
                }
                None => {
                    if o.qty < 0.0 {
                        return Err(Error::Invalid(format!("cannot sell {}: not held (no shorting)", o.ticker)));
                    }
                    snap.positions.push(Pos { ticker: o.ticker.clone(), qty: o.qty, cost: o.price, mark: o.price });
                }
            }
        }
        snap.positions.retain(|p| p.qty > 0.0);
        Ok((snap, fees))
    }

    /// Validate then apply all orders in one transaction. Returns human-readable fill lines.
    pub fn execute(&self, orders: &[Order], lim: &Limits, agent: &str) -> Result<Vec<String>> {
        let viol = self.violations(orders, lim)?;
        if !viol.is_empty() {
            return Err(Error::Invalid(format!("hard limit breach, nothing executed: {}", viol.join("; "))));
        }
        let bid = self.book_node().ok_or_else(|| Error::Invalid("no book".into()))?;
        let (post, _) = self.apply_in_memory(orders, lim)?;
        let ts = self.env.clock.now() as i64;
        let seq0 = self.fill_count() as i64;
        let existing: BTreeMap<String, Id> = self.env.db.read(|v| v.nodes_with_label("Position").into_iter().filter_map(|id| v.node(id).map(|b| (s(b, "ticker"), id))).collect());
        let mut t = self.env.db.begin();
        let mut lines = vec![];
        for (k, o) in orders.iter().enumerate() {
            let fee = o.notional() * lim.fee_bps / 1e4;
            t.create_node(
                &["Fill"],
                props([
                    ("seq", Value::Int(seq0 + k as i64 + 1)),
                    ("ticker", Value::from(o.ticker.as_str())),
                    ("qty", Value::from(o.qty)),
                    ("price", Value::from(o.price)),
                    ("fee", Value::from(fee)),
                    ("ts", Value::Int(ts)),
                    ("agent", Value::from(agent)),
                ]),
            )?;
            lines.push(format!("{} {} x {} @ {:.2} (fee {:.2})", if o.qty > 0.0 { "BUY " } else { "SELL" }, o.qty.abs(), o.ticker, o.price, fee));
        }
        let mut touched: Vec<&str> = orders.iter().map(|o| o.ticker.as_str()).collect();
        touched.dedup();
        for tk in touched {
            let np = post.positions.iter().find(|p| p.ticker == tk);
            let (qty, cost, mark) = np.map(|p| (p.qty, p.cost, p.mark)).unwrap_or((0.0, 0.0, 0.0));
            match existing.get(tk) {
                Some(&id) => t.set_props(id, props([("qty", Value::from(qty)), ("cost", Value::from(cost)), ("mark", Value::from(mark))]), &[])?,
                None => {
                    t.create_node(&["Position"], props([("ticker", Value::from(tk)), ("qty", Value::from(qty)), ("cost", Value::from(cost)), ("mark", Value::from(mark))]))?;
                }
            }
        }
        let peak = post.peak.max(post.nav());
        t.set_props(bid, props([("cash", Value::from(post.cash)), ("peak", Value::from(peak))]), &[])?;
        t.commit()?;
        let _ = i; // keep the shared accessor import used when features change
        Ok(lines)
    }

    pub fn fills(&self, last: usize) -> Vec<String> {
        let mut v: Vec<(i64, String)> = self.env.db.read(|v| {
            v.nodes_with_label("Fill")
                .into_iter()
                .filter_map(|id| v.node(id))
                .map(|b| (i(b, "seq"), format!("#{} {} {:+} {} @ {:.2} by {}", i(b, "seq"), if f(b, "qty") > 0.0 { "BUY" } else { "SELL" }, f(b, "qty"), s(b, "ticker"), f(b, "price"), s(b, "agent"))))
                .collect()
        });
        v.sort();
        v.into_iter().rev().take(last).map(|x| x.1).collect()
    }
}
