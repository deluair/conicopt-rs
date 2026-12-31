//! Sparse convex optimization. P stores only the upper triangle.
mod admm;
mod certificate;
mod lp;
pub use admm::*;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver};
pub use clarabel::{
    algebra::CscMatrix as Csc,
    solver::{DefaultSolution, SolverStatus, SupportedConeT as Cone},
};
pub use lp::*;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub struct Qp {
    pub p: Csc,
    pub q: Vec<f64>,
    pub a: Csc,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn matrix(a: &Csc, m: usize, n: usize) -> bool {
    a.m == m
        && a.n == n
        && a.colptr.len() == n + 1
        && a.colptr[0] == 0
        && a.colptr.windows(2).all(|w| w[0] <= w[1])
        && a.colptr[n] == a.nzval.len()
        && a.nzval.len() == a.rowval.len()
        && finite(&a.nzval)
        && a.check_format().is_ok()
}

fn validate(p: &Csc, q: &[f64], a: &Csc, m: usize) -> Result<()> {
    let n = q.len();
    if n == 0
        || !finite(q)
        || !matrix(a, m, n)
        || !matrix(p, n, n)
        || (0..n).any(|j| {
            p.rowval[p.colptr[j]..p.colptr[j + 1]]
                .iter()
                .any(|&i| i > j)
        })
    {
        return Err(
            "invalid dimensions, nonfinite data or noncanonical CSC (P must be upper triangular)"
                .into(),
        );
    }
    Ok(())
}

/// Solve min x'Px/2 + q'x subject to Ax+s=b, s in the ordered cone product.
pub fn conic(
    p: &Csc,
    q: &[f64],
    a: &Csc,
    b: &[f64],
    cones: &[Cone<f64>],
) -> Result<DefaultSolution<f64>> {
    validate(p, q, a, b.len())?;
    let mut rows = 0usize;
    for cone in cones {
        let d = match cone {
            Cone::ZeroConeT(d) | Cone::NonnegativeConeT(d) | Cone::SecondOrderConeT(d)
                if *d > 0 =>
            {
                *d
            }
            Cone::ExponentialConeT() => 3,
            _ => return Err("unsupported or empty cone".into()),
        };
        rows = rows.checked_add(d).ok_or("cone size overflow")?;
    }
    if rows != b.len() || !finite(b) {
        return Err("invalid cone RHS".into());
    }
    let settings = DefaultSettings {
        verbose: false,
        direct_solve_method: "qdldl".into(),
        equilibrate_enable: true,
        ..Default::default()
    };
    let mut solver = DefaultSolver::new(p, q, a, b, cones, settings).map_err(|e| e.to_string())?;
    solver.solve();
    Ok(solver.solution)
}

impl Qp {
    pub fn validate(&self) -> Result<()> {
        validate(&self.p, &self.q, &self.a, self.lower.len())?;
        if self.lower.len() != self.upper.len()
            || self
                .lower
                .iter()
                .zip(&self.upper)
                .any(|(&l, &u)| !(l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY))
        {
            return Err("invalid row bounds".into());
        }
        Ok(())
    }
    /// Duals follow the expanded row order (equalities, then lower and upper faces).
    pub fn ipm(&self) -> Result<DefaultSolution<f64>> {
        self.validate()?;
        let mut b = Vec::new();
        let mut faces = vec![[None; 2]; self.a.m];
        for (i, (&l, &u)) in self.lower.iter().zip(&self.upper).enumerate() {
            if l == u {
                faces[i][0] = Some((b.len(), 1.));
                b.push(u)
            }
        }
        let eq = b.len();
        for (i, (&l, &u)) in self.lower.iter().zip(&self.upper).enumerate() {
            if l != u {
                if l.is_finite() {
                    faces[i][0] = Some((b.len(), -1.));
                    b.push(-l)
                }
                if u.is_finite() {
                    faces[i][1] = Some((b.len(), 1.));
                    b.push(u)
                }
            }
        }
        let mut cones = Vec::new();
        if eq > 0 {
            cones.push(Cone::ZeroConeT(eq))
        }
        if b.len() > eq {
            cones.push(Cone::NonnegativeConeT(b.len() - eq))
        }
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        for j in 0..self.a.n {
            for k in self.a.colptr[j]..self.a.colptr[j + 1] {
                for &(i, sign) in faces[self.a.rowval[k]].iter().flatten() {
                    r.push(i);
                    c.push(j);
                    v.push(sign * self.a.nzval[k]);
                }
            }
        }
        conic(
            &self.p,
            &self.q,
            &Csc::new_from_triplets(b.len(), self.a.n, r, c, v),
            &b,
            &cones,
        )
    }
}
