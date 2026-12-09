//! Minimal CSV reader (quotes, embedded commas/newlines, BOM, CRLF).

use crate::error::{Error, Result};

pub fn parse(text: &str) -> Vec<Vec<String>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut rows = Vec::new();
    let (mut row, mut cell) = (Vec::new(), String::new());
    let (mut q, mut any) = (false, false);
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        match (c, q) {
            ('"', true) => {
                if it.peek() == Some(&'"') {
                    cell.push('"');
                    it.next();
                } else {
                    q = false;
                }
            }
            ('"', false) => {
                q = true;
                any = true;
            }
            (',', false) => {
                row.push(std::mem::take(&mut cell));
                any = true;
            }
            ('\r', false) => {}
            ('\n', false) => {
                if any || !cell.is_empty() {
                    row.push(std::mem::take(&mut cell));
                    rows.push(std::mem::take(&mut row));
                }
                any = false;
            }
            (c, _) => {
                cell.push(c);
                any = true;
            }
        }
    }
    if any || !cell.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows
}

pub struct Table {
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl Table {
    pub fn load(path: &str) -> Result<Table> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Invalid(format!("cannot read {path}: {e}")))?;
        Table::from_text(&text)
    }
    pub fn from_text(text: &str) -> Result<Table> {
        let mut rows = parse(text);
        if rows.is_empty() {
            return Err(Error::Invalid("empty csv".into()));
        }
        let header = rows.remove(0).into_iter().map(|h| h.trim().to_string()).collect();
        Ok(Table { header, rows })
    }
    pub fn col(&self, name: &str) -> Result<usize> {
        self.header.iter().position(|h| h == name).ok_or_else(|| Error::Invalid(format!("column '{name}' not found (have: {})", self.header.iter().take(12).cloned().collect::<Vec<_>>().join(", "))))
    }
}

/// Parse a number; empty, `NA`, `NaN` and unparsable cells are `None`.
pub fn num(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}
