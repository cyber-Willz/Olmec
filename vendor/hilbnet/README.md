# hilbnet

Rust implementation of **HilbNets** from *Consistent Geometric Deep Learning via Hilbert Bundles
and Cellular Sheaves* (Tandon, Gould, Bhatia, Dominici, Ribeiro, Battiloro; NeurIPS 2026,
arXiv:2605.06395). Only dependencies: `rand`, `rand_distr`. Autodiff is hand-written and
verified against finite differences.

## What is implemented

| Paper | Module |
|---|---|
| Network sheaf Laplacian, eqs. 8 / 24 / 25 (block-sparse, never assembled) | `sheaf` |
| Transport classes: frozen identity (GCN), Householder free O(d) (eqs. 32-37), orthogonal circulant (eqs. 38-48) + analytic circulant projection (eq. 79) | `transport` |
| Polynomial (n,d)-HilbNet, eq. 10, per-node linear readout, full backprop incl. gradient w.r.t. transports | `model` |
| Otto-Wasserstein statistical bundle over centred Gaussians, Levi-Civita transport, Cholesky rescaling (App. F.1) | `gaussian` |
| Synthetic transport-recovery experiment (Table 1) | `recovery` |
| Traffic forecasting pipeline: CSV loader (METR-LA/PEMS-BAY layout), windows, masked L1, kernel regulariser (eq. 15), Adam + cosine LR, clipping, early stopping, MAE/RMSE/MAPE @ 3/6/12 | `traffic` |

Not implemented: the spectral-stability experiment (Fig. 3, dense eigendecompositions of
~10^4 x 10^4 matrices), the MLP / spatiotemporal-GCN / FC-LSTM / STAEformer baselines, and the
continuous Hilbert-bundle theory (Theorems 1-2 are proofs, not code).

## Usage

```bash
cargo test --release                       # 32 unit + gradient-check tests
cargo run --release -- recover --p 4 --n 64 --epochs 2000
cargo run --release -- traffic --synthetic --nodes 20 --days 14 --epochs 8 --max-train 600 --max-eval 200 --hidden 16,16
# real data: speeds.csv (time x sensors, 0 = missing) + adj.csv (n x n weights)
cargo run --release -- traffic --speeds speeds.csv --adj adj.csv --transport all --epochs 150 --hidden 16,32
```

## Deviations and findings (please read)

1. **Eq. (57) of the paper does not match the Levi-Civita connection of the Otto-Wasserstein
   metric.** Christoffel symbols computed directly from the metric (finite differences) give
   transports that are Wasserstein-unitary to ~1e-10; the formula as printed gives an
   orthogonality error of ~2. By projecting the ambient derivative onto gradient fields I derived
   `Gamma(U,V) = -(L[V] S L[U] + L[U] S L[V])`, which agrees with the metric-derived connection to
   ~1e-10 (`Connection::Derived`, the default). `Connection::Paper` is kept so the discrepancy is
   reproducible (`gaussian::tests`). This may be a typo in the paper; I did not check the authors' code.
2. Parallel transport is integrated with RK4 (20 steps) instead of Euler (50 steps).
3. Optional symmetric Laplacian normalisation `D^-1/2 L D^-1/2` (`--norm sym`, default for
   traffic). Not in the paper; use `--norm none` for the exact eq. (8) Laplacian.
4. Householder transports are initialised in pairs `(v, v+noise)` so they start near the identity.
5. Recovery uses full-batch Adam rather than batch size 256.

## Results obtained here (not the paper's numbers)

* **Recovery** (p=2, n=12, 3000 epochs): free O(d) reaches L/d = 1.4e-15 (exact recovery);
  identity plateaus at 1.05e-2; circulant at 4.2e-3 and cannot go below its analytic projection bound.
  The qualitative structure of Table 1 is reproduced.
* **Traffic, synthetic data only** (20 sensors, 8 epochs): all HilbNets beat last-value persistence
  (h=12 MAE ~3.2 vs 4.0), but **learned transports did not improve over the frozen-identity GCN**
  (3.19 circulant / 3.22 free vs 3.18 identity). The paper's Table 2 improvement is therefore *not*
  reproduced here. This is a short run on a generator I wrote, not METR-LA/PEMS-BAY (the sandbox
  cannot download them), so it neither confirms nor refutes the paper.

## Verification

`tests/gradcheck.rs` compares the analytic gradient of the whole network (conv weights, readout,
transport parameters) to central finite differences for all three transport classes, K = 2 and 3,
both normalisations (max error ~1e-7 or better). Unit tests cover orthogonality, shift-commutation,
Laplacian symmetry / positivity / flat-sheaf harmonicity, and the Gaussian-bundle geometry.
