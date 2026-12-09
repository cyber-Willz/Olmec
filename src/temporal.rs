//! Temporal reasoning.
//!
//! * A dependency-free proleptic-Gregorian calendar (UTC, seconds since the Unix epoch).
//! * [`Interval`]: half-open `[start, end)` valid-time intervals with open ends, overlap / intersection,
//!   and the 13 **Allen relations** between intervals.
//! * A natural-language time-expression parser ([`parse_interval`], [`parse_instant`]): ISO dates,
//!   `march 2021`, `q2 2020`, `last week`, `since 2019`, `between 2018 and 2021`, `3 days ago`, ...
//! * [`Stn`]: a Simple Temporal Network (difference constraints solved with Floyd-Warshall) for
//!   consistency checking and tightest-bound inference over events.
//! * [`Freshness`]: per-predicate staleness half-lives, used to discount open-ended facts nobody has
//!   re-confirmed for a long time.
//!
//! Knowledge-graph facts are *bitemporal*: `valid` (when the fact holds in the world) is independent of
//! `recorded` (when the system learned it). See [`crate::kg`].

use crate::error::{invalid, Result};
use std::collections::{BTreeMap, HashMap};
use std::fmt;

/// Seconds since the Unix epoch (UTC).
pub type Ts = i64;
pub const MINUTE: i64 = 60;
pub const HOUR: i64 = 3600;
pub const DAY: i64 = 86_400;

// ---- calendar -------------------------------------------------------------------------------------

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Civil date `(year, month 1-12, day 1-31)` for a day count since 1970-01-01.
pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

pub fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
    }
}

/// Midnight UTC of a civil date; `None` if the date does not exist.
pub fn ymd_to_ts(y: i64, m: i64, d: i64) -> Option<Ts> {
    if !(1..=12).contains(&m) || d < 1 || d > days_in_month(y, m) || !(-9999..=9999).contains(&y) {
        return None;
    }
    Some(days_from_civil(y, m, d) * DAY)
}

pub fn ts_to_ymd(ts: Ts) -> (i64, i64, i64) {
    civil_from_days(ts.div_euclid(DAY))
}

/// `2021-03-04` at midnight, `2021-03-04T10:20:30Z` otherwise.
pub fn ts_to_iso(ts: Ts) -> String {
    let (y, m, d) = ts_to_ymd(ts);
    let sod = ts.rem_euclid(DAY);
    if sod == 0 {
        format!("{y:04}-{m:02}-{d:02}")
    } else {
        format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", sod / 3600, sod % 3600 / 60, sod % 60)
    }
}

/// Monday = 0 ... Sunday = 6.
pub fn weekday(ts: Ts) -> i64 {
    (ts.div_euclid(DAY) + 3).rem_euclid(7)
}

pub fn add_months(ts: Ts, n: i64) -> Ts {
    let (y, m, d) = ts_to_ymd(ts);
    let total = y * 12 + (m - 1) + n;
    let (ny, nm) = (total.div_euclid(12), total.rem_euclid(12) + 1);
    let nd = d.min(days_in_month(ny, nm));
    days_from_civil(ny, nm, nd) * DAY + ts.rem_euclid(DAY)
}

pub fn start_of_day(ts: Ts) -> Ts {
    ts.div_euclid(DAY) * DAY
}
pub fn start_of_week(ts: Ts) -> Ts {
    start_of_day(ts) - weekday(ts) * DAY
}
pub fn start_of_month(ts: Ts) -> Ts {
    let (y, m, _) = ts_to_ymd(ts);
    days_from_civil(y, m, 1) * DAY
}
pub fn start_of_quarter(ts: Ts) -> Ts {
    let (y, m, _) = ts_to_ymd(ts);
    days_from_civil(y, (m - 1) / 3 * 3 + 1, 1) * DAY
}
pub fn start_of_year(ts: Ts) -> Ts {
    let (y, _, _) = ts_to_ymd(ts);
    days_from_civil(y, 1, 1) * DAY
}

/// Parse `YYYY`, `YYYY-MM`, `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM[:SS][Z]` (also with a space instead of `T`)
/// into the *interval it denotes* (a year, a month, a day, a minute or a second).
fn parse_iso_interval(s: &str) -> Option<Interval> {
    let s = s.trim().trim_end_matches(['Z', 'z']);
    let (date, time) = match s.split_once(['T', 't', ' ']) {
        Some((d, t)) => (d, Some(t)),
        None => (s, None),
    };
    let parts: Vec<&str> = date.split('-').collect();
    if parts.is_empty() || parts[0].len() != 4 || !parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let y: i64 = parts[0].parse().ok()?;
    match (parts.len(), time) {
        (1, None) => Some(Interval::between(ymd_to_ts(y, 1, 1)?, ymd_to_ts(y + 1, 1, 1)?)),
        (2, None) => {
            let m: i64 = parts[1].parse().ok()?;
            let s0 = ymd_to_ts(y, m, 1)?;
            Some(Interval::between(s0, add_months(s0, 1)))
        }
        (3, None) => {
            let (m, d): (i64, i64) = (parts[1].parse().ok()?, parts[2].parse().ok()?);
            let s0 = ymd_to_ts(y, m, d)?;
            Some(Interval::between(s0, s0 + DAY))
        }
        (3, Some(t)) => {
            let (m, d): (i64, i64) = (parts[1].parse().ok()?, parts[2].parse().ok()?);
            let base = ymd_to_ts(y, m, d)?;
            let hms: Vec<&str> = t.split(':').collect();
            let h: i64 = hms.first()?.parse().ok()?;
            let mi: i64 = hms.get(1).map(|x| x.parse().ok()).unwrap_or(Some(0))?;
            let sec: i64 = hms.get(2).map(|x| x.parse().ok()).unwrap_or(Some(0))?;
            if h > 23 || mi > 59 || sec > 59 {
                return None;
            }
            let t0 = base + h * HOUR + mi * MINUTE + sec;
            let width = if hms.len() >= 3 { 1 } else { MINUTE };
            Some(Interval::between(t0, t0 + width))
        }
        _ => None,
    }
}

// ---- intervals ------------------------------------------------------------------------------------

/// Half-open valid-time interval `[start, end)`. `None` is unbounded on that side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Interval {
    pub start: Option<Ts>,
    pub end: Option<Ts>,
}

/// The 13 interval relations of Allen's algebra, `a <relation> b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Allen {
    Before,
    Meets,
    Overlaps,
    Starts,
    During,
    Finishes,
    Equals,
    FinishedBy,
    Contains,
    StartedBy,
    OverlappedBy,
    MetBy,
    After,
}

impl Allen {
    pub fn inverse(self) -> Allen {
        use Allen::*;
        match self {
            Before => After,
            Meets => MetBy,
            Overlaps => OverlappedBy,
            Starts => StartedBy,
            During => Contains,
            Finishes => FinishedBy,
            Equals => Equals,
            FinishedBy => Finishes,
            Contains => During,
            StartedBy => Starts,
            OverlappedBy => Overlaps,
            MetBy => Meets,
            After => Before,
        }
    }
    pub fn name(self) -> &'static str {
        use Allen::*;
        match self {
            Before => "before",
            Meets => "meets",
            Overlaps => "overlaps",
            Starts => "starts",
            During => "during",
            Finishes => "finishes",
            Equals => "equals",
            FinishedBy => "finished-by",
            Contains => "contains",
            StartedBy => "started-by",
            OverlappedBy => "overlapped-by",
            MetBy => "met-by",
            After => "after",
        }
    }
}

const NEG_INF: i128 = i128::MIN / 4;
const POS_INF: i128 = i128::MAX / 4;

impl Interval {
    pub const fn forever() -> Interval {
        Interval { start: None, end: None }
    }
    pub const fn from(start: Ts) -> Interval {
        Interval { start: Some(start), end: None }
    }
    pub const fn until(end: Ts) -> Interval {
        Interval { start: None, end: Some(end) }
    }
    /// Caller guarantees `start < end` (use [`Interval::new`] for untrusted input).
    pub const fn between(start: Ts, end: Ts) -> Interval {
        Interval { start: Some(start), end: Some(end) }
    }
    pub fn new(start: Option<Ts>, end: Option<Ts>) -> Result<Interval> {
        if let (Some(s), Some(e)) = (start, end) {
            if e <= s {
                return invalid(format!("empty or inverted interval: end {} is not after start {}", ts_to_iso(e), ts_to_iso(s)));
            }
        }
        Ok(Interval { start, end })
    }
    pub fn is_forever(&self) -> bool {
        self.start.is_none() && self.end.is_none()
    }
    pub fn is_bounded(&self) -> bool {
        self.start.is_some() && self.end.is_some()
    }
    pub fn duration(&self) -> Option<i64> {
        Some(self.end? - self.start?)
    }
    fn lo(&self) -> i128 {
        self.start.map(i128::from).unwrap_or(NEG_INF)
    }
    fn hi(&self) -> i128 {
        self.end.map(i128::from).unwrap_or(POS_INF)
    }
    /// `start <= t < end`.
    pub fn contains(&self, t: Ts) -> bool {
        let t = i128::from(t);
        self.lo() <= t && t < self.hi()
    }
    /// Share at least one instant.
    pub fn overlaps(&self, o: &Interval) -> bool {
        self.lo() < o.hi() && o.lo() < self.hi()
    }
    /// Overlap or touch (`a.end == b.start`): a fact valid in both pieces is one continuous fact.
    pub fn overlaps_or_touches(&self, o: &Interval) -> bool {
        self.lo() <= o.hi() && o.lo() <= self.hi()
    }
    pub fn intersect(&self, o: &Interval) -> Option<Interval> {
        if !self.overlaps(o) {
            return None;
        }
        let s = if self.lo() >= o.lo() { self.start } else { o.start };
        let e = if self.hi() <= o.hi() { self.end } else { o.end };
        Some(Interval { start: s, end: e })
    }
    /// Smallest interval covering both.
    pub fn hull(&self, o: &Interval) -> Interval {
        let s = if self.lo() <= o.lo() { self.start } else { o.start };
        let e = if self.hi() >= o.hi() { self.end } else { o.end };
        Interval { start: s, end: e }
    }
    /// Allen relation of `self` to `o`. Unbounded ends are treated as +-infinity.
    pub fn allen(&self, o: &Interval) -> Allen {
        use Allen::*;
        let (as_, ae, bs, be) = (self.lo(), self.hi(), o.lo(), o.hi());
        if ae < bs {
            Before
        } else if ae == bs {
            Meets
        } else if be < as_ {
            After
        } else if be == as_ {
            MetBy
        } else if as_ == bs && ae == be {
            Equals
        } else if as_ == bs {
            if ae < be {
                Starts
            } else {
                StartedBy
            }
        } else if ae == be {
            if as_ > bs {
                Finishes
            } else {
                FinishedBy
            }
        } else if as_ > bs && ae < be {
            During
        } else if as_ < bs && ae > be {
            Contains
        } else if as_ < bs {
            Overlaps
        } else {
            OverlappedBy
        }
    }
}

impl fmt::Display for Interval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.start.map(ts_to_iso).unwrap_or_default();
        let e = self.end.map(ts_to_iso).unwrap_or_default();
        write!(f, "{s}..{e}")
    }
}

// ---- natural-language time expressions ------------------------------------------------------------

const MONTHS: [(&str, i64); 23] = [
    ("january", 1), ("jan", 1), ("february", 2), ("feb", 2), ("march", 3), ("mar", 3), ("april", 4), ("apr", 4), ("may", 5), ("june", 6), ("jun", 6),
    ("july", 7), ("jul", 7), ("august", 8), ("aug", 8), ("september", 9), ("sep", 9), ("sept", 9), ("october", 10), ("oct", 10), ("november", 11), ("nov", 11), ("december", 12),
];

fn month_of(tok: &str) -> Option<i64> {
    if tok == "dec" {
        return Some(12);
    }
    MONTHS.iter().find(|(n, _)| *n == tok).map(|(_, m)| *m)
}

#[derive(Clone, Copy, PartialEq)]
enum Unit {
    Day,
    Week,
    Month,
    Quarter,
    Year,
}

fn unit_of(tok: &str) -> Option<Unit> {
    match tok.trim_end_matches('s') {
        "day" => Some(Unit::Day),
        "week" => Some(Unit::Week),
        "month" => Some(Unit::Month),
        "quarter" => Some(Unit::Quarter),
        "year" => Some(Unit::Year),
        _ => None,
    }
}

fn unit_start(u: Unit, t: Ts) -> Ts {
    match u {
        Unit::Day => start_of_day(t),
        Unit::Week => start_of_week(t),
        Unit::Month => start_of_month(t),
        Unit::Quarter => start_of_quarter(t),
        Unit::Year => start_of_year(t),
    }
}

/// `t` shifted by `n` units (calendar-aware for months, quarters and years).
fn unit_add(u: Unit, t: Ts, n: i64) -> Ts {
    match u {
        Unit::Day => t + n * DAY,
        Unit::Week => t + n * 7 * DAY,
        Unit::Month => add_months(t, n),
        Unit::Quarter => add_months(t, 3 * n),
        Unit::Year => add_months(t, 12 * n),
    }
}

fn unit_interval(u: Unit, t: Ts) -> Interval {
    let s = unit_start(u, t);
    Interval::between(s, unit_add(u, s, 1))
}

fn period(tokens: &[&str], now: Ts) -> Option<Interval> {
    let tokens: Vec<&str> = tokens.iter().copied().filter(|t| *t != "the" && *t != "of").collect();
    let t = tokens.as_slice();
    let num = |s: &str| s.parse::<i64>().ok();
    match t {
        [] => None,
        ["now"] | ["currently"] | ["present"] | ["current"] => Some(Interval::between(now, now + 1)),
        ["today"] => Some(unit_interval(Unit::Day, now)),
        ["yesterday"] => Some(unit_interval(Unit::Day, now - DAY)),
        ["tomorrow"] => Some(unit_interval(Unit::Day, now + DAY)),
        ["forever"] | ["always"] | ["ever"] => Some(Interval::forever()),
        ["this", u] => unit_of(u).map(|u| unit_interval(u, now)),
        ["last", u] | ["previous", u] | ["prior", u] => unit_of(u).map(|u| unit_interval(u, unit_add(u, unit_start(u, now), -1))),
        ["next", u] => unit_of(u).map(|u| unit_interval(u, unit_add(u, unit_start(u, now), 1))),
        ["last", n, u] | ["past", n, u] | ["previous", n, u] => {
            let (n, u) = (num(n)?, unit_of(u)?);
            Some(Interval::between(unit_add(u, now, -n), now))
        }
        ["next", n, u] => {
            let (n, u) = (num(n)?, unit_of(u)?);
            Some(Interval::between(now, unit_add(u, now, n)))
        }
        [n, u, "ago"] => {
            let (n, u) = (num(n)?, unit_of(u)?);
            Some(unit_interval(u, unit_add(u, now, -n)))
        }
        [q, y] | [y, q] if q.len() == 2 && q.starts_with('q') && y.len() == 4 => {
            let qn: i64 = q[1..].parse().ok().filter(|n| (1..=4).contains(n))?;
            let y: i64 = y.parse().ok()?;
            let s = ymd_to_ts(y, (qn - 1) * 3 + 1, 1)?;
            Some(Interval::between(s, add_months(s, 3)))
        }
        [m, y] | [y, m] if month_of(m).is_some() && y.len() == 4 => {
            let s = ymd_to_ts(num(y)?, month_of(m)?, 1)?;
            Some(Interval::between(s, add_months(s, 1)))
        }
        [m, d, y] if month_of(m).is_some() => {
            let s = ymd_to_ts(num(y)?, month_of(m)?, num(d.trim_end_matches(|c: char| c.is_alphabetic()))?)?;
            Some(Interval::between(s, s + DAY))
        }
        [d, m, y] if month_of(m).is_some() => {
            let s = ymd_to_ts(num(y)?, month_of(m)?, num(d.trim_end_matches(|c: char| c.is_alphabetic()))?)?;
            Some(Interval::between(s, s + DAY))
        }
        [one] => parse_iso_interval(one),
        [d, tm] => parse_iso_interval(&format!("{d} {tm}")),
        _ => None,
    }
}

fn norm_tokens(s: &str) -> Vec<String> {
    s.to_lowercase().replace([',', '\u{2013}', '\u{2014}'], " ").split_whitespace().map(|x| x.to_string()).collect()
}

/// Parse a time expression into the interval it denotes (`now` anchors relative expressions).
///
/// Forms: a period (`2021`, `2021-03`, `march 2021`, `q2 2020`, `last month`, `3 days ago`);
/// `since P` / `after P` / `before P` / `until P`; `between P and Q`, `from P to Q`, `P to Q`, `P..Q`.
pub fn parse_interval(s: &str, now: Ts) -> Result<Interval> {
    let bad = || crate::error::Error::Invalid(format!("cannot parse time expression '{s}'"));
    if let Some((l, r)) = s.split_once("..") {
        return parse_range_sides(l, r, now).ok_or_else(bad);
    }
    let toks = norm_tokens(s);
    let t: Vec<&str> = toks.iter().map(|x| x.as_str()).collect();
    if t.is_empty() {
        return Err(bad());
    }
    // "2018-2021"
    if t.len() == 1 && t[0].len() == 9 && t[0].as_bytes()[4] == b'-' && t[0][..4].chars().all(|c| c.is_ascii_digit()) && t[0][5..].chars().all(|c| c.is_ascii_digit()) {
        return parse_range_sides(&t[0][..4], &t[0][5..], now).ok_or_else(bad);
    }
    let split_at = |words: &[&str]| t.iter().position(|w| words.contains(w));
    match t[0] {
        "between" | "from" => {
            let sep = split_at(&["and", "to", "-", "through", "until", "till"]).ok_or_else(bad)?;
            let (a, b) = (period(&t[1..sep], now).ok_or_else(bad)?, period(&t[sep + 1..], now).ok_or_else(bad)?);
            return Interval::new(a.start, b.end).map_err(|_| bad());
        }
        "since" => return Ok(Interval { start: period(&t[1..], now).ok_or_else(bad)?.start, end: None }),
        "after" => return Ok(Interval { start: period(&t[1..], now).ok_or_else(bad)?.end, end: None }),
        "before" => return Ok(Interval { start: None, end: period(&t[1..], now).ok_or_else(bad)?.start }),
        "until" | "till" | "through" | "thru" => return Ok(Interval { start: None, end: period(&t[1..], now).ok_or_else(bad)?.end }),
        "in" | "during" | "on" | "at" | "as" => {
            let rest = if t[0] == "as" && t.get(1) == Some(&"of") { &t[2..] } else { &t[1..] };
            return period(rest, now).ok_or_else(bad);
        }
        _ => {}
    }
    if let Some(sep) = split_at(&["to", "-"]) {
        if sep > 0 {
            if let (Some(a), Some(b)) = (period(&t[..sep], now), period(&t[sep + 1..], now)) {
                return Interval::new(a.start, b.end).map_err(|_| bad());
            }
        }
    }
    period(&t, now).ok_or_else(bad)
}

/// `A..B` where each side is a period (blank = unbounded). The right side is inclusive of its period.
fn parse_range_sides(l: &str, r: &str, now: Ts) -> Option<Interval> {
    let side = |x: &str| -> Option<Option<Interval>> {
        let x = x.trim();
        if x.is_empty() {
            Some(None)
        } else {
            let toks = norm_tokens(x);
            let t: Vec<&str> = toks.iter().map(|y| y.as_str()).collect();
            period(&t, now).map(Some)
        }
    };
    let (a, b) = (side(l)?, side(r)?);
    Interval::new(a.and_then(|i| i.start), b.and_then(|i| i.end)).ok()
}

/// A single instant: `now`, or the *start* of the period the expression denotes
/// (`2020` -> 2020-01-01, `last year` -> start of last year).
pub fn parse_instant(s: &str, now: Ts) -> Result<Ts> {
    let toks = norm_tokens(s);
    if matches!(toks.iter().map(|x| x.as_str()).collect::<Vec<_>>().as_slice(), ["now"] | ["currently"] | ["current"] | ["present"]) {
        return Ok(now);
    }
    let i = parse_interval(s, now)?;
    i.start.ok_or_else(|| crate::error::Error::Invalid(format!("'{s}' does not denote a point in time")))
}

/// Parse `2d`, `-90m`, `1w`, `36h`, `45s`, `0` into seconds.
pub fn parse_duration(s: &str) -> Result<i64> {
    let t = s.trim();
    let bad = || crate::error::Error::Invalid(format!("bad duration '{s}' (use e.g. 90s, 15m, 2h, 3d, 1w)"));
    if t == "0" {
        return Ok(0);
    }
    let (num, unit) = t.split_at(t.find(|c: char| c.is_alphabetic()).ok_or_else(bad)?);
    let n: i64 = num.trim().parse().map_err(|_| bad())?;
    let mult = match unit {
        "s" | "sec" => 1,
        "m" | "min" => MINUTE,
        "h" | "hr" => HOUR,
        "d" => DAY,
        "w" => 7 * DAY,
        _ => return Err(bad()),
    };
    Ok(n * mult)
}

pub fn fmt_duration(secs: i64) -> String {
    if secs == 0 {
        return "0s".into();
    }
    let sign = if secs < 0 { "-" } else { "" };
    let mut s = secs.abs();
    let mut parts = Vec::new();
    for (u, n) in [("w", 7 * DAY), ("d", DAY), ("h", HOUR), ("m", MINUTE), ("s", 1)] {
        if s >= n {
            parts.push(format!("{}{u}", s / n));
            s %= n;
        }
    }
    format!("{sign}{}", parts.join(""))
}

// ---- simple temporal network -------------------------------------------------------------------------

const INF: i64 = i64::MAX / 4;

/// Simple Temporal Network: time points with difference constraints `lo <= t(b) - t(a) <= hi`.
/// [`Stn::solve`] runs Floyd-Warshall: `None` means the constraints are contradictory; otherwise the
/// result gives the tightest implied bounds between any two points.
#[derive(Clone, Debug, Default)]
pub struct Stn {
    names: Vec<String>,
    idx: HashMap<String, usize>,
    d: Vec<Vec<i64>>,
}

#[derive(Clone, Debug)]
pub struct StnSolution {
    names: Vec<String>,
    idx: HashMap<String, usize>,
    d: Vec<Vec<i64>>,
}

impl Stn {
    pub fn new() -> Stn {
        Stn::default()
    }
    pub fn point(&mut self, name: &str) -> usize {
        if let Some(&i) = self.idx.get(name) {
            return i;
        }
        let n = self.names.len();
        for row in &mut self.d {
            row.push(INF);
        }
        self.d.push(vec![INF; n + 1]);
        self.d[n][n] = 0;
        self.names.push(name.to_string());
        self.idx.insert(name.to_string(), n);
        n
    }
    /// `lo <= t(b) - t(a) <= hi`; `None` leaves that side unbounded.
    pub fn constrain(&mut self, a: &str, b: &str, lo: Option<i64>, hi: Option<i64>) {
        let (ia, ib) = (self.point(a), self.point(b));
        if let Some(h) = hi {
            self.d[ia][ib] = self.d[ia][ib].min(h);
        }
        if let Some(l) = lo {
            self.d[ib][ia] = self.d[ib][ia].min(-l);
        }
    }
    /// `t(a) < t(b)` (at least one second apart).
    pub fn before(&mut self, a: &str, b: &str) {
        self.constrain(a, b, Some(1), None);
    }
    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
    pub fn solve(&self) -> Option<StnSolution> {
        let n = self.names.len();
        let mut d = self.d.clone();
        for k in 0..n {
            for i in 0..n {
                if d[i][k] >= INF {
                    continue;
                }
                for j in 0..n {
                    if d[k][j] >= INF {
                        continue;
                    }
                    let via = d[i][k] + d[k][j];
                    if via < d[i][j] {
                        d[i][j] = via;
                    }
                }
            }
        }
        if (0..n).any(|i| d[i][i] < 0) {
            return None;
        }
        Some(StnSolution { names: self.names.clone(), idx: self.idx.clone(), d })
    }
}

impl StnSolution {
    /// Tightest `(lo, hi)` on `t(b) - t(a)`; `None` side = unbounded. `None` overall for unknown points.
    pub fn bounds(&self, a: &str, b: &str) -> Option<(Option<i64>, Option<i64>)> {
        let (ia, ib) = (*self.idx.get(a)?, *self.idx.get(b)?);
        let hi = if self.d[ia][ib] >= INF { None } else { Some(self.d[ia][ib]) };
        let lo = if self.d[ib][ia] >= INF { None } else { Some(-self.d[ib][ia]) };
        Some((lo, hi))
    }
    /// `a` is before `b` in every consistent schedule.
    pub fn necessarily_before(&self, a: &str, b: &str) -> bool {
        matches!(self.bounds(a, b), Some((Some(lo), _)) if lo > 0)
    }
    /// `a` is before `b` in at least one consistent schedule.
    pub fn possibly_before(&self, a: &str, b: &str) -> bool {
        !matches!(self.bounds(a, b), Some((_, Some(hi))) if hi <= 0) && self.idx.contains_key(a) && self.idx.contains_key(b)
    }
    pub fn points(&self) -> &[String] {
        &self.names
    }
}

/// Parse `a -> b : lo..hi` constraint lines (separated by newlines or `;`). Durations like `2d`, `-1h`,
/// `0`; a blank bound is unbounded. Example: `kickoff -> launch: 1d..30d; launch -> review: 0..`.
pub fn parse_constraints(spec: &str) -> Result<Stn> {
    let mut stn = Stn::new();
    for line in spec.split([';', '\n']).map(str::trim).filter(|l| !l.is_empty()) {
        let bad = || crate::error::Error::Invalid(format!("bad constraint '{line}' (expected `a -> b : lo..hi`)"));
        let (pts, rng) = line.split_once(':').ok_or_else(bad)?;
        let (a, b) = pts.split_once("->").ok_or_else(bad)?;
        let (lo, hi) = rng.split_once("..").ok_or_else(bad)?;
        let bound = |x: &str| -> Result<Option<i64>> {
            if x.trim().is_empty() {
                Ok(None)
            } else {
                parse_duration(x).map(Some)
            }
        };
        stn.constrain(a.trim(), b.trim(), bound(lo)?, bound(hi)?);
    }
    Ok(stn)
}

// ---- freshness ----------------------------------------------------------------------------------------

/// Per-predicate staleness model. An **open-ended** fact that nobody has re-confirmed for a long time
/// is less credible than a fresh one; closed (`valid.end` in the past) facts are simply not current.
#[derive(Clone, Debug, Default)]
pub struct Freshness {
    pub half_lives: BTreeMap<String, f64>,
    pub default_half_life: Option<f64>,
}

impl Freshness {
    /// No decay (v0.2 behaviour).
    pub fn none() -> Freshness {
        Freshness::default()
    }
    /// Reasonable decay for facts about people, organisations and positions that change over time.
    pub fn volatile_defaults() -> Freshness {
        let years = |y: f64| y * 365.0 * DAY as f64;
        let mut h = BTreeMap::new();
        for (p, y) in [("works for", 3.0), ("reports to", 1.5), ("manages", 2.0), ("leads", 2.0), ("lives in", 5.0), ("holds", 0.25), ("owns", 5.0), ("supplies", 2.0), ("depends on", 3.0)] {
            h.insert(p.to_string(), years(y));
        }
        Freshness { half_lives: h, default_half_life: None }
    }
    /// Multiplier in `(0, 1]` for a fact last confirmed `age_secs` ago.
    pub fn weight(&self, pred: &str, age_secs: i64) -> f64 {
        match self.half_lives.get(pred).copied().or(self.default_half_life) {
            Some(hl) if hl > 0.0 => 0.5f64.powf(age_secs.max(0) as f64 / hl),
            _ => 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(y: i64, m: i64, dd: i64) -> Ts {
        ymd_to_ts(y, m, dd).unwrap()
    }

    #[test]
    fn calendar_round_trips_and_known_dates() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(d(2000, 3, 1), 951_868_800);
        assert_eq!(d(2024, 2, 29), 1_709_164_800);
        assert!(ymd_to_ts(2023, 2, 29).is_none());
        for z in (-800_000..800_000).step_by(997) {
            let (y, m, dd) = civil_from_days(z);
            assert_eq!(days_from_civil(y, m, dd), z);
        }
        assert_eq!(weekday(d(1970, 1, 5)), 0, "1970-01-05 was a Monday");
        assert_eq!(ts_to_iso(d(2021, 3, 4)), "2021-03-04");
        assert_eq!(add_months(d(2021, 1, 31), 1), d(2021, 2, 28), "month-end clamps");
        assert_eq!(add_months(d(2021, 11, 15), 3), d(2022, 2, 15));
    }

    #[test]
    fn allen_relations_are_complete_and_inverse_consistent() {
        use Allen::*;
        let b = Interval::between(10, 20);
        let cases = [
            (Interval::between(0, 5), Before),
            (Interval::between(0, 10), Meets),
            (Interval::between(5, 15), Overlaps),
            (Interval::between(10, 15), Starts),
            (Interval::between(12, 18), During),
            (Interval::between(15, 20), Finishes),
            (Interval::between(10, 20), Equals),
            (Interval::between(5, 20), FinishedBy),
            (Interval::between(5, 25), Contains),
            (Interval::between(10, 25), StartedBy),
            (Interval::between(15, 25), OverlappedBy),
            (Interval::between(20, 30), MetBy),
            (Interval::between(25, 30), After),
        ];
        for (a, want) in cases {
            assert_eq!(a.allen(&b), want, "{a} vs {b}");
            assert_eq!(b.allen(&a), want.inverse(), "inverse of {want:?}");
        }
        assert_eq!(Interval::from(5).allen(&Interval::from(5)), Equals);
        assert_eq!(Interval::until(5).allen(&Interval::from(5)), Meets);
    }

    #[test]
    fn interval_set_operations() {
        let a = Interval::between(0, 10);
        let b = Interval::between(5, 15);
        assert!(a.overlaps(&b) && !a.overlaps(&Interval::between(10, 20)), "half-open: touching is not overlapping");
        assert!(a.overlaps_or_touches(&Interval::between(10, 20)));
        assert_eq!(a.intersect(&b), Some(Interval::between(5, 10)));
        assert_eq!(a.hull(&b), Interval::between(0, 15));
        assert!(Interval::forever().overlaps(&a) && Interval::from(9).overlaps(&a) && !Interval::from(10).overlaps(&a));
        assert!(a.contains(0) && !a.contains(10));
        assert!(Interval::new(Some(5), Some(5)).is_err());
    }

    #[test]
    fn parses_time_expressions() {
        let now = d(2024, 5, 15) + 10 * HOUR; // Wednesday
        let p = |s: &str| parse_interval(s, now).unwrap_or_else(|e| panic!("{s}: {e}"));
        assert_eq!(p("2021"), Interval::between(d(2021, 1, 1), d(2022, 1, 1)));
        assert_eq!(p("2021-03"), Interval::between(d(2021, 3, 1), d(2021, 4, 1)));
        assert_eq!(p("2021-03-04"), Interval::between(d(2021, 3, 4), d(2021, 3, 5)));
        assert_eq!(p("March 2021"), Interval::between(d(2021, 3, 1), d(2021, 4, 1)));
        assert_eq!(p("march 4, 2021"), Interval::between(d(2021, 3, 4), d(2021, 3, 5)));
        assert_eq!(p("4 mar 2021"), Interval::between(d(2021, 3, 4), d(2021, 3, 5)));
        assert_eq!(p("Q2 2020"), Interval::between(d(2020, 4, 1), d(2020, 7, 1)));
        assert_eq!(p("since 2019"), Interval::from(d(2019, 1, 1)));
        assert_eq!(p("before 2019"), Interval::until(d(2019, 1, 1)));
        assert_eq!(p("after 2019"), Interval::from(d(2020, 1, 1)));
        assert_eq!(p("until 2021"), Interval::until(d(2022, 1, 1)));
        assert_eq!(p("between 2018 and 2021"), Interval::between(d(2018, 1, 1), d(2022, 1, 1)));
        assert_eq!(p("from march 2018 to june 2019"), Interval::between(d(2018, 3, 1), d(2019, 7, 1)));
        assert_eq!(p("2018-2021"), Interval::between(d(2018, 1, 1), d(2022, 1, 1)));
        assert_eq!(p("2018..2021"), Interval::between(d(2018, 1, 1), d(2022, 1, 1)));
        assert_eq!(p("2018.."), Interval::from(d(2018, 1, 1)));
        assert_eq!(p("..2020-06"), Interval::until(d(2020, 7, 1)));
        assert_eq!(p("today"), Interval::between(d(2024, 5, 15), d(2024, 5, 16)));
        assert_eq!(p("yesterday"), Interval::between(d(2024, 5, 14), d(2024, 5, 15)));
        assert_eq!(p("last year"), Interval::between(d(2023, 1, 1), d(2024, 1, 1)));
        assert_eq!(p("this month"), Interval::between(d(2024, 5, 1), d(2024, 6, 1)));
        assert_eq!(p("last week"), Interval::between(d(2024, 5, 6), d(2024, 5, 13)), "ISO weeks start Monday");
        assert_eq!(p("last 30 days"), Interval::between(now - 30 * DAY, now));
        assert_eq!(p("3 days ago"), Interval::between(d(2024, 5, 12), d(2024, 5, 13)));
        assert_eq!(p("2021-03-04T10:30"), Interval::between(d(2021, 3, 4) + 10 * HOUR + 30 * MINUTE, d(2021, 3, 4) + 10 * HOUR + 31 * MINUTE));
        assert_eq!(parse_instant("now", now).unwrap(), now);
        assert_eq!(parse_instant("2020", now).unwrap(), d(2020, 1, 1));
        assert!(parse_interval("sometime soonish", now).is_err());
        assert!(parse_interval("2021-13", now).is_err());
        assert!(parse_interval("between 2021 and 2019", now).is_err());
    }

    #[test]
    fn durations() {
        assert_eq!(parse_duration("2d").unwrap(), 2 * DAY);
        assert_eq!(parse_duration("-90m").unwrap(), -90 * MINUTE);
        assert_eq!(parse_duration("0").unwrap(), 0);
        assert!(parse_duration("2 fortnights").is_err());
        assert_eq!(fmt_duration(DAY + 3 * HOUR), "1d3h");
    }

    #[test]
    fn stn_detects_inconsistency_and_tightens_bounds() {
        let mut n = Stn::new();
        n.constrain("kickoff", "design", Some(DAY), Some(5 * DAY));
        n.constrain("design", "launch", Some(2 * DAY), Some(10 * DAY));
        let s = n.solve().expect("consistent");
        assert_eq!(s.bounds("kickoff", "launch").unwrap(), (Some(3 * DAY), Some(15 * DAY)), "bounds compose along the path");
        assert!(s.necessarily_before("kickoff", "launch"));
        assert!(!s.possibly_before("launch", "kickoff"));
        // launch must be within 2 days of kickoff: contradicts the 3-day minimum
        n.constrain("kickoff", "launch", None, Some(2 * DAY));
        assert!(n.solve().is_none());
        let mut o = Stn::new();
        o.before("a", "b");
        o.before("b", "c");
        o.before("c", "a");
        assert!(o.solve().is_none(), "a cycle of strict orderings is impossible");
        let parsed = parse_constraints("x -> y : 1d..3d; y -> z : 0..").unwrap().solve().unwrap();
        assert_eq!(parsed.bounds("x", "z").unwrap(), (Some(DAY), None));
    }

    #[test]
    fn freshness_decays_only_configured_predicates() {
        let f = Freshness::volatile_defaults();
        assert!((f.weight("works for", 3 * 365 * DAY) - 0.5).abs() < 1e-9);
        assert_eq!(f.weight("is a", 100 * 365 * DAY), 1.0);
        assert_eq!(Freshness::none().weight("works for", 10 * 365 * DAY), 1.0);
    }
}
