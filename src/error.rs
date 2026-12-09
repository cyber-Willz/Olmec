//! Error type shared by every AI-OS subsystem.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    /// Storage / query failure from NexGraph.
    Db(nexgraph::Error),
    /// Caller passed something invalid (unknown tool, malformed args, bad id).
    Invalid(String),
    /// The agent lacks the capability a tool requires.
    Denied { agent: String, tool: String, cap: String },
    /// A human rejected the action.
    Rejected(String),
    /// LLM backend failure.
    Llm(String),
    /// I/O failure.
    Io(std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Db(e) => write!(f, "database: {e}"),
            Error::Invalid(s) => write!(f, "invalid: {s}"),
            Error::Denied { agent, tool, cap } => write!(f, "permission denied: agent '{agent}' lacks capability {cap} required by tool '{tool}'"),
            Error::Rejected(s) => write!(f, "rejected by human: {s}"),
            Error::Llm(s) => write!(f, "llm: {s}"),
            Error::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<nexgraph::Error> for Error {
    fn from(e: nexgraph::Error) -> Self {
        Error::Db(e)
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

pub(crate) fn invalid<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(s.into()))
}
