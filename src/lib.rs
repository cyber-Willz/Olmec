//! # AI Operating System
//!
//! HilbNet (sheaf GNN) + NexGraph (property-hypergraph DB) + knowledge graph + LLM agents +
//! long-term memory + human-in-the-loop governance, behind one [`kernel::Kernel`].
pub mod audit;
pub mod classify;
pub mod clock;
pub mod cortex;
pub mod dist;
pub mod embed;
#[cfg(feature = "http-llm")]
pub mod embed_http;
#[cfg(feature = "http-llm")]
pub mod http;
pub mod env;
pub mod ext_tools;
pub mod error;
pub mod fund;
pub mod gnn;
pub mod hitl;
pub mod kernel;
pub mod kg;
pub mod llm;
pub mod memory;
pub mod policy;
pub mod reason;
pub mod temporal;
pub mod trust;
pub mod tools;
pub use error::{Error, Result};
pub use kernel::Kernel;
