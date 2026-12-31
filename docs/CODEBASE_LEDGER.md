# Codebase ledger

## Verified 2026-12-30 EST

| Module | Contract |
|---|---|
| `conicopt-core/src/lib.rs` | Validate canonical CSC and upper P. Expand interval constraints to equality and signed nonnegative rows. Clarabel handles ordered cone products. |
| `lp.rs` | Own the HiGHS handle. Transpose the Hessian at the ABI boundary. Normalize file maximization for QP export, keep the objective offset separate and append bounded columns as unit rows. Native basis and price indices retain model order. |
| `admm.rs` | Reuse OSQP state. Translate unbounded sides to OSQP sentinels. The separate diagonal kernel tiles independent coordinates, processes paired NEON steps and handles scalar tails. |
| `certificate.rs` | Solve homogeneous equalities over binary64-derived rationals and check strict separation or recession. Never promote an unchecked candidate. |
| `conicopt-cli/src/main.rs` | File solve dispatch and original-sense objective reporting. |
| `conicopt-cli/src/bin/kernel.rs` | In-process kernel timing. C and Python counterparts live under `benchmarks/`. |

Release receipt from `scripts/verify.sh` on Apple M5 Max, 2026-12-31 UTC. Formatting and Clippy passed. Eight integration tests passed, covering malformed input, SOC and exponential optima, mixed rows and warm starts, exact rays, feasibility boundaries, crossover and ranging, LP/MPS Hessian round trips, and vector tails. SciPy checked four LP modes and two QP modes to absolute tolerance 1e-6. All four kernels agreed bit-checksum for every sample in [results.json](../benchmarks/results.json).

Resolved during verification. IEEE infinities interfered with OSQP ray detection. The adapter now uses the native finite sentinel while the verifier retains original bounds. Explicit column and row names eliminate HiGHS export warnings for matrix-built models.

Coverage limits. The release gate exercises one host and analytical problems. It does not certify arbitrary input conditioning, worst-case rational fill-in or full-solver throughput.
