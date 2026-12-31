use super::*;
pub use num_rational::BigRational as Rational;
use osqp::{Problem, Settings, Status};

pub struct Admm {
    problem: Problem,
    model: Qp,
}

#[derive(Debug)]
pub enum Outcome {
    Optimal {
        x: Vec<f64>,
        y: Vec<f64>,
        objective: f64,
        iterations: u32,
    },
    PrimalInfeasible(Vec<Rational>),
    DualInfeasible(Vec<Rational>),
    UnverifiedRay {
        primal_infeasible: bool,
        ray: Vec<f64>,
    },
    Stopped(String),
}

fn borrow(a: &Csc) -> osqp::CscMatrix<'_> {
    osqp::CscMatrix {
        nrows: a.m,
        ncols: a.n,
        indptr: a.colptr.as_slice().into(),
        indices: a.rowval.as_slice().into(),
        data: a.nzval.as_slice().into(),
    }
}

impl Admm {
    pub fn new(model: Qp) -> Result<Self> {
        model.validate()?;
        if model
            .lower
            .iter()
            .chain(&model.upper)
            .any(|x| x.is_finite() && x.abs() >= 1e26)
        {
            return Err("finite bound exceeds OSQP range".into());
        }
        let settings = Settings::default()
            .verbose(false)
            .eps_abs(1e-8)
            .eps_rel(1e-8)
            .max_iter(100_000)
            .warm_start(true);
        let problem = Problem::new(
            borrow(&model.p),
            &model.q,
            borrow(&model.a),
            &model.lower.iter().map(|x| x.max(-1e30)).collect::<Vec<_>>(),
            &model.upper.iter().map(|x| x.min(1e30)).collect::<Vec<_>>(),
            &settings,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self { problem, model })
    }
    pub fn warm_start(&mut self, x: &[f64], y: &[f64]) -> Result<()> {
        if x.len() != self.model.a.n || y.len() != self.model.a.m || !finite(x) || !finite(y) {
            return Err("invalid warm start".into());
        }
        self.problem.warm_start(x, y);
        Ok(())
    }
    pub fn update_cost(&mut self, q: &[f64]) -> Result<()> {
        if q.len() != self.model.a.n || !finite(q) {
            return Err("invalid cost".into());
        }
        self.problem.update_lin_cost(q);
        self.model.q.copy_from_slice(q);
        Ok(())
    }
    pub fn solve(&mut self) -> Outcome {
        let result = self.problem.solve();
        let iterations = result.iter();
        let (primal, ray) = match result {
            Status::Solved(s) => {
                return Outcome::Optimal {
                    x: s.x().to_vec(),
                    y: s.y().to_vec(),
                    objective: s.obj_val(),
                    iterations,
                }
            }
            Status::PrimalInfeasible(c) | Status::PrimalInfeasibleInaccurate(c) => {
                (true, c.delta_y())
            }
            Status::DualInfeasible(c) | Status::DualInfeasibleInaccurate(c) => (false, c.delta_x()),
            _ => return Outcome::Stopped(format!("{result:?}")),
        };
        match certificate::recover(&self.model, primal, ray) {
            Some(v) if primal => Outcome::PrimalInfeasible(v),
            Some(v) => Outcome::DualInfeasible(v),
            None => Outcome::UnverifiedRay {
                primal_infeasible: primal,
                ray: ray.to_vec(),
            },
        }
    }
}

/// Specialized scaled ADMM iteration for diagonal P and identity A, rho = 1.
/// inv = 1/(diag(P)+1), c = -q. All slices must have equal length.
pub fn box_iterations(
    inv: &[f64],
    c: &[f64],
    lower: &[f64],
    upper: &[f64],
    z: &mut [f64],
    dual: &mut [f64],
    steps: usize,
) {
    let n = z.len();
    assert!(
        inv.len() == n && c.len() == n && lower.len() == n && upper.len() == n && dual.len() == n
    );
    // Independent blocks reuse their inputs in L1 across iterations.
    for base in (0..n).step_by(256) {
        let end = (base + 256).min(n);
        #[cfg(target_arch = "aarch64")]
        let split = base + (end - base) / 8 * 8;
        #[cfg(not(target_arch = "aarch64"))]
        let split = base;
        for step in (0..steps).step_by(2) {
            let count = (steps - step).min(2);
            #[cfg(target_arch = "aarch64")]
            for i in (base..split).step_by(8) {
                use std::arch::aarch64::*;
                // AArch64 NEON processes two doubles per vector. The length
                // check and rounded split keep all four vectors in bounds.
                unsafe {
                    for j in [i, i + 2, i + 4, i + 6] {
                        let mut y = vld1q_f64(dual.as_ptr().add(j));
                        let mut p = vld1q_f64(z.as_ptr().add(j));
                        let c = vld1q_f64(c.as_ptr().add(j));
                        let inv = vld1q_f64(inv.as_ptr().add(j));
                        let lo = vld1q_f64(lower.as_ptr().add(j));
                        let hi = vld1q_f64(upper.as_ptr().add(j));
                        for _ in 0..count {
                            let b = vaddq_f64(vsubq_f64(p, y), c);
                            let w = vaddq_f64(vmulq_f64(b, inv), y);
                            p = vminnmq_f64(vmaxnmq_f64(w, lo), hi);
                            y = vsubq_f64(w, p);
                        }
                        vst1q_f64(z.as_mut_ptr().add(j), p);
                        vst1q_f64(dual.as_mut_ptr().add(j), y);
                    }
                }
            }
            for _ in 0..count {
                for i in split..end {
                    let w = (z[i] - dual[i] + c[i]) * inv[i] + dual[i];
                    z[i] = w.max(lower[i]).min(upper[i]);
                    dual[i] = w - z[i];
                }
            }
        }
    }
}
