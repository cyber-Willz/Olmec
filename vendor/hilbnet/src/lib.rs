//! # HilbNets in Rust
//!
//! Implementation of *Consistent Geometric Deep Learning via Hilbert Bundles and Cellular
//! Sheaves* (Tandon et al., NeurIPS 2026): convolutional learning on signals whose fibre at
//! each manifold point is a (discretised) Hilbert space, realised as sheaf neural networks on
//! a sampled graph.
//!
//! * [`sheaf`]     -- network sheaf Laplacian (eqs. 8/25) applied block-sparsely
//! * [`transport`] -- identity / Householder / circulant transport classes with analytic gradients
//! * [`model`]     -- polynomial HilbNet (eq. 10) with hand-written backprop
//! * [`gaussian`]  -- Otto-Wasserstein statistical bundle over centred Gaussians
//! * [`recovery`]  -- synthetic transport-recovery experiment (Table 1)
//! * [`traffic`]   -- spatio-temporal forecasting pipeline (Table 2)
pub mod gaussian;
pub mod linalg;
pub mod model;
pub mod optim;
pub mod recovery;
pub mod sheaf;
pub mod traffic;
pub mod transport;
