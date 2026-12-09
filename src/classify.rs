//! Data classification levels (multi-level security). Entities, facts and memories carry a level;
//! agents carry a clearance. An agent may read an item only if `clearance >= level` ("no read up").
//! Unlabelled data is `Public`, so classification is opt-in and v0.2 databases behave as before.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    Public = 0,
    Internal = 1,
    Confidential = 2,
    Restricted = 3,
}

impl Level {
    pub const ALL: [Level; 4] = [Level::Public, Level::Internal, Level::Confidential, Level::Restricted];
    pub fn from_i(x: i64) -> Level {
        match x {
            i64::MIN..=0 => Level::Public,
            1 => Level::Internal,
            2 => Level::Confidential,
            _ => Level::Restricted,
        }
    }
    pub fn as_i(self) -> i64 {
        self as i64
    }
    pub fn name(self) -> &'static str {
        match self {
            Level::Public => "public",
            Level::Internal => "internal",
            Level::Confidential => "confidential",
            Level::Restricted => "restricted",
        }
    }
    pub fn parse(x: &str) -> Option<Level> {
        match x.trim().to_lowercase().as_str() {
            "public" | "0" => Some(Level::Public),
            "internal" | "1" => Some(Level::Internal),
            "confidential" | "2" => Some(Level::Confidential),
            "restricted" | "secret" | "3" => Some(Level::Restricted),
            _ => None,
        }
    }
}

impl std::fmt::Display for Level {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
