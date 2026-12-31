# conicopt-rs

Solve sparse continuous LPs, convex QPs and conic programs from Rust. Use the CLI for LP and MPS files. The Rust API also accepts Lorentz and exponential cone blocks, reusable simplex bases and warm ADMM iterates.

## Build and run

Install stable Rust, CMake, a C/C++ toolchain and libclang. The workspace links the native HiGHS and OSQP engines. Local verification also uses Clang, rustfmt, Clippy and uv.

```sh
cargo build --locked --release --bin conicopt
target/release/conicopt simplex model.mps
target/release/conicopt crossover model.lp
target/release/conicopt ipm model.lp
target/release/conicopt admm model.mps
```

The CLI prints the original objective, including the file's sense and offset, and variables in file model order. LP basis methods also print row shadow prices. A nonoptimal solve exits with an error.

## Rust API

Add `conicopt-core` as a path dependency on `crates/conicopt-core`. For the problem

$$\min_x \tfrac12 x^T P x + q^T x \quad \text{subject to}\quad l\le Ax\le u,$$

supply canonical compressed sparse columns, only the upper triangle of the positive semidefinite Hessian, and infinite bounds for open sides.

```rust
use conicopt_core::{Admm, Csc, Outcome, Qp, SolverStatus};

fn main() -> Result<(), String> {
    let model = Qp {
        p: Csc::identity(2),
        q: vec![-2., -1.],
        a: Csc::from(&[[1., 1.], [1., 0.], [0., 1.]]),
        lower: vec![1., 0., 0.],
        upper: vec![1., 1., 1.],
    };
    let s = model.ipm()?;
    assert_eq!(s.status, SolverStatus::Solved);
    let mut admm = Admm::new(model)?;
    admm.warm_start(&s.x, &[0.; 3])?;
    admm.update_cost(&[-1., -2.])?;
    match admm.solve() {
        Outcome::Optimal { x, .. } => assert!((x[1] - 1.).abs() < 1e-6),
        other => return Err(format!("{other:?}")),
    }
    Ok(())
}
```

## Methods

- **Interior point.** `conic(p, q, a, b, cones)` solves with $Ax+s=b$ and $s\in K$. Order the zero, nonnegative, second-order and exponential blocks to match the rows. Clarabel 0.11.1 provides the homogeneous embedding, Mehrotra predictor-corrector, Ruiz equilibration and sparse QDLDL factorization. `Qp::ipm` places equalities first, then finite lower and upper faces in row order.
- **LP.** `LinearModel::read`, `write` and `from_qp` handle file and matrix input. `simplex(None)` selects HiGHS dual revised simplex with presolve, steepest-edge pricing and Forrest-Tomlin updates. `crossover()` runs HiGHS IPM with crossover enabled. Pass the returned basis to `simplex(Some(&basis))` on a compatible model, or call `update_row` and reoptimize in place. `ranges()` returns objective coefficient and row bound endpoints for the current optimal basis. Shadow prices are local derivatives and can change at a breakpoint.
- **ADMM.** OSQP 0.6.3 reuses its sparse workspace across cost updates. For a primal infeasibility ray $y$, the Rust verifier requires $A^Ty=0$ and $u^Ty_+ + l^Ty_- < 0$, where $y_-=\min(y,0)$. It rejects nonzero weights on infinite endpoints. For dual infeasibility it checks $Pd=0$, $q^Td<0$ and $Ad\in\operatorname{rec}([l,u])$. Sparse rational elimination reconstructs candidates from the numerical support and checks every condition exactly over the binary input values.

## Kernel benchmark

[Raw samples, versions and checksums](benchmarks/results.json) on Apple M5 Max, 2026-12-31 UTC. Each sample performs 64 scaled ADMM iterations on a deterministic diagonal box QP with 65,536 variables, $A=I$ and $\rho=1$. Each lane computes $w=(z-y-q)/(1+P_{ii})+y$, then $z=\operatorname{clip}(w,l,u)$ and $y=w-z$ using a precomputed reciprocal.

| Implementation | Median ms | Reference time / Rust time |
|---|---:|---:|
| Rust | 0.9070 | 1.00× |
| Clang C, -O3 | 1.2895 | 1.42× |
| NumPy | 6.0954 | 6.72× |
| SciPy CSR | 8.2856 | 9.13× |

Four batches each include two warmups and eleven measured runs. Native execution order alternates by batch. All 44 samples per implementation yielded `84f23210ac47cb5d` over the binary64 projected and dual vectors. Timers exclude initialization, process startup and checksums. Both native kernels use cache blocks. Rust uses paired iterations with NEON on AArch64. NumPy uses in-place vector operations and SciPy uses a sparse diagonal product.

Run `scripts/verify.sh` to regenerate the JSON, run release tests, compare CLI solutions with SciPy and check repository hygiene. Verification runs locally.

## Limits

- The benchmark measures the allocation-free `box_iterations` kernel only. General sparse solves, parsing, factorization, output copies and rational verification have different costs. The measurements establish no end-to-end advantage over other solvers.
- Callers must supply convex models. Structural checks do not prove positive semidefiniteness. Integer variables are unsupported. Conic blocks require the library API. The file reader and writer follow HiGHS format and numerical limits.
- Exact certification applies to ADMM infeasibility rays. Recovery can fail or incur substantial fill-in. `UnverifiedRay` is inconclusive. Optimal solutions and interior-point statuses use floating-point tolerances.

[MIT license](LICENSE). Dependencies retain their own licenses.
