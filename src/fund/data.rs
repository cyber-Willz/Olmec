//! Return panels and loaders for the datasets this module understands.

use super::csv::{num, Table};
use crate::error::{Error, Result};
use std::collections::BTreeMap;

/// A `T x N` matrix of *simple periodic returns* with ISO dates and asset names.
#[derive(Clone, Debug)]
pub struct Panel {
    pub dates: Vec<String>,
    pub assets: Vec<String>,
    pub r: Vec<Vec<f64>>,
    /// Periods per year (252 daily, 12 monthly).
    pub ppy: f64,
}

impl Panel {
    pub fn t(&self) -> usize {
        self.r.len()
    }
    pub fn n(&self) -> usize {
        self.assets.len()
    }
    pub fn col(&self, j: usize) -> Vec<f64> {
        self.r.iter().map(|row| row[j]).collect()
    }
    pub fn idx(&self, name: &str) -> Option<usize> {
        self.assets.iter().position(|a| a == name)
    }
    pub fn rows(&self, a: usize, b: usize) -> &[Vec<f64>] {
        &self.r[a..b]
    }
    pub fn select(&self, names: &[&str]) -> Result<Panel> {
        let ix: Vec<usize> = names.iter().map(|n| self.idx(n).ok_or_else(|| Error::Invalid(format!("unknown asset '{n}'")))).collect::<Result<_>>()?;
        Ok(Panel { dates: self.dates.clone(), assets: ix.iter().map(|&i| self.assets[i].clone()).collect(), r: self.r.iter().map(|row| ix.iter().map(|&i| row[i]).collect()).collect(), ppy: self.ppy })
    }
    pub fn slice(&self, a: usize, b: usize) -> Panel {
        Panel { dates: self.dates[a..b].to_vec(), assets: self.assets.clone(), r: self.r[a..b].to_vec(), ppy: self.ppy }
    }
    /// Keep only dates present in both panels (matching on the first `key_len` characters of the date:
    /// 10 = exact day, 7 = year-month).
    pub fn align(a: &Panel, b: &Panel, key_len: usize) -> (Panel, Panel) {
        let kb: BTreeMap<&str, usize> = b.dates.iter().enumerate().map(|(i, d)| (&d[..key_len.min(d.len())], i)).collect();
        let (mut ia, mut ib) = (vec![], vec![]);
        for (i, d) in a.dates.iter().enumerate() {
            if let Some(&j) = kb.get(&d[..key_len.min(d.len())]) {
                ia.push(i);
                ib.push(j);
            }
        }
        let pick = |p: &Panel, ix: &[usize]| Panel { dates: ix.iter().map(|&i| p.dates[i].clone()).collect(), assets: p.assets.clone(), r: ix.iter().map(|&i| p.r[i].clone()).collect(), ppy: p.ppy };
        (pick(a, &ia), pick(b, &ib))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DateFmt {
    Iso,
    /// dd/mm/yyyy
    Dmy,
    /// m/d/yy (two-digit year; >= 70 is 19xx)
    Mdy2,
}

pub fn parse_date(s: &str, f: DateFmt) -> Option<String> {
    let s = s.trim();
    match f {
        DateFmt::Iso => (s.len() >= 10 && s.as_bytes()[4] == b'-').then(|| s[..10].to_string()),
        DateFmt::Dmy => {
            let p: Vec<&str> = s.split('/').collect();
            if p.len() != 3 {
                return None;
            }
            Some(format!("{:04}-{:02}-{:02}", p[2].parse::<u32>().ok()?, p[1].parse::<u32>().ok()?, p[0].parse::<u32>().ok()?))
        }
        DateFmt::Mdy2 => {
            let p: Vec<&str> = s.split('/').collect();
            if p.len() != 3 {
                return None;
            }
            let y: u32 = p[2].parse().ok()?;
            let y = if y < 100 { if y >= 70 { 1900 + y } else { 2000 + y } } else { y };
            Some(format!("{:04}-{:02}-{:02}", y, p[0].parse::<u32>().ok()?, p[1].parse::<u32>().ok()?))
        }
    }
}

/// Prices (first column = date, every other column a price series) -> simple returns.
/// Rows with a missing price in any column are dropped before differencing.
pub fn prices_to_panel(dates: Vec<String>, assets: Vec<String>, prices: Vec<Vec<f64>>, ppy: f64) -> Panel {
    let mut r = Vec::new();
    let mut d = Vec::new();
    for t in 1..prices.len() {
        r.push((0..assets.len()).map(|j| prices[t][j] / prices[t - 1][j] - 1.0).collect());
        d.push(dates[t].clone());
    }
    Panel { dates: d, assets, r, ppy }
}

pub fn load_prices(path: &str, fmt: DateFmt, ppy: f64) -> Result<Panel> {
    let t = Table::load(path)?;
    let assets: Vec<String> = t.header[1..].to_vec();
    let (mut dates, mut px) = (vec![], vec![]);
    for row in &t.rows {
        let Some(d) = row.first().and_then(|d| parse_date(d, fmt)) else { continue };
        let v: Vec<Option<f64>> = (1..t.header.len()).map(|j| row.get(j).and_then(|c| num(c))).collect();
        if v.iter().all(|x| x.map(|p| p > 0.0).unwrap_or(false)) {
            dates.push(d);
            px.push(v.into_iter().map(|x| x.unwrap()).collect());
        }
    }
    if px.len() < 3 {
        return Err(Error::Invalid(format!("{path}: fewer than 3 complete price rows")));
    }
    Ok(prices_to_panel(dates, assets, px, ppy))
}

/// One file per ticker with `Date` and `Close` columns -> price columns joined on date.
pub fn load_ticker_files(files: &[(String, String)]) -> Result<(Vec<String>, Vec<String>, Vec<Vec<f64>>)> {
    let mut maps: Vec<BTreeMap<String, f64>> = vec![];
    for (_, path) in files {
        let t = Table::load(path)?;
        let (dc, cc) = (t.col("Date")?, t.col("Close")?);
        maps.push(t.rows.iter().filter_map(|r| Some((parse_date(r.get(dc)?, DateFmt::Iso)?, num(r.get(cc)?)?))).collect());
    }
    let dates: Vec<String> = maps[0].keys().filter(|d| maps.iter().all(|m| m.contains_key(*d))).cloned().collect();
    let px = dates.iter().map(|d| maps.iter().map(|m| m[d]).collect()).collect();
    Ok((dates, files.iter().map(|f| f.0.clone()).collect(), px))
}

/// A panel of *returns* given as a table (first column date). `percent` divides by 100.
pub fn load_returns(path: &str, fmt: DateFmt, percent: bool, ppy: f64) -> Result<Panel> {
    let t = Table::load(path)?;
    let assets: Vec<String> = t.header[1..].iter().map(|h| h.to_string()).collect();
    let (mut dates, mut r) = (vec![], vec![]);
    for row in &t.rows {
        let Some(d) = row.first().and_then(|d| parse_date(d, fmt)) else { continue };
        let v: Vec<Option<f64>> = (1..t.header.len()).map(|j| row.get(j).and_then(|c| num(c))).collect();
        if v.iter().all(|x| x.is_some()) {
            dates.push(d);
            r.push(v.into_iter().map(|x| x.unwrap() / if percent { 100.0 } else { 1.0 }).collect());
        }
    }
    Ok(Panel { dates, assets, r, ppy })
}

/// EDHEC hedge-fund strategy indices (monthly, dd/mm/yyyy, percent).
pub fn load_edhec(path: &str) -> Result<Panel> {
    load_returns(path, DateFmt::Dmy, true, 12.0)
}

/// Multi-asset class monthly returns (`Data_Oct2018_v2.csv`: m/d/yy, decimals). The regime columns are dropped.
pub fn load_multi_asset(path: &str) -> Result<Panel> {
    let p = load_returns(path, DateFmt::Mdy2, false, 12.0)?;
    let keep: Vec<&str> = p.assets.iter().filter(|a| !a.starts_with("Regime")).map(|a| a.as_str()).collect();
    p.select(&keep)
}

/// Fama-French monthly factors (`Mkt-RF, SMB, HML, RF`), percent, rows keyed `yyyymm`; stops at the first
/// non-monthly row (the file has an annual section after the monthly one).
pub fn load_ff_monthly(path: &str) -> Result<Panel> {
    let t = Table::load(path)?;
    let (mut dates, mut r) = (vec![], vec![]);
    for row in &t.rows {
        let k = row[0].trim();
        if k.len() != 6 || !k.bytes().all(|b| b.is_ascii_digit()) {
            if !dates.is_empty() {
                break;
            }
            continue;
        }
        let v: Vec<Option<f64>> = (1..5).map(|j| row.get(j).and_then(|c| num(c))).collect();
        if v.iter().all(|x| x.is_some()) {
            dates.push(format!("{}-{}-28", &k[..4], &k[4..]));
            r.push(v.into_iter().map(|x| x.unwrap() / 100.0).collect());
        }
    }
    Ok(Panel { dates, assets: vec!["Mkt-RF".into(), "SMB".into(), "HML".into(), "RF".into()], r, ppy: 12.0 })
}

/// Equity universe: adjusted closes from per-ticker files take priority; extra tickers come from a wide
/// price file (`Date,AAPL,AMZN,...`). Dates are inner-joined. Returns the panel and the last price of each name.
pub fn load_equities(wide_csv: Option<&str>, ticker_files: &[(String, String)]) -> Result<(Panel, BTreeMap<String, f64>)> {
    let mut cols: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    if let Some(p) = wide_csv {
        let t = Table::load(p)?;
        for (j, name) in t.header.iter().enumerate().skip(1) {
            let m = t.rows.iter().filter_map(|r| Some((parse_date(r.first()?, DateFmt::Iso)?, num(r.get(j)?)?))).collect();
            cols.insert(name.clone(), m);
        }
    }
    for (name, path) in ticker_files {
        let t = Table::load(path)?;
        let (dc, cc) = (t.col("Date")?, t.col("Close")?);
        cols.insert(name.clone(), t.rows.iter().filter_map(|r| Some((parse_date(r.get(dc)?, DateFmt::Iso)?, num(r.get(cc)?)?))).collect());
    }
    if cols.is_empty() {
        return Err(Error::Invalid("no equity price sources".into()));
    }
    let first = cols.values().next().unwrap();
    let dates: Vec<String> = first.keys().filter(|d| cols.values().all(|m| m.contains_key(*d))).cloned().collect();
    let assets: Vec<String> = cols.keys().cloned().collect();
    let px: Vec<Vec<f64>> = dates.iter().map(|d| assets.iter().map(|a| cols[a][d]).collect()).collect();
    let last: BTreeMap<String, f64> = assets.iter().cloned().zip(px.last().cloned().unwrap_or_default()).collect();
    Ok((prices_to_panel(dates, assets, px, 252.0), last))
}
