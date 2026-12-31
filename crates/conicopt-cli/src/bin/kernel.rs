use conicopt_core::box_iterations;
use std::{hint::black_box, time::Instant};

fn main() {
    let n = 65536;
    let inv: Vec<_> = (0..n).map(|i| 1. / (2. + (i % 7) as f64 / 4.)).collect();
    let c: Vec<_> = (0..n).map(|i| (i % 257) as f64 / 32. - 4.).collect();
    let lower = vec![-1.; n];
    let upper = vec![1.; n];
    let mut z = vec![0.; n];
    let mut y = vec![0.; n];
    for run in 0..13 {
        z.fill(0.);
        y.fill(0.);
        let start = Instant::now();
        box_iterations(&inv, &c, &lower, &upper, &mut z, &mut y, 64);
        black_box((&z, &y));
        let ns = start.elapsed().as_nanos();
        let hash = z.iter().chain(&y).fold(14695981039346656037u64, |h, v| {
            (h ^ v.to_bits()).wrapping_mul(1099511628211)
        });
        if run >= 2 {
            println!("{ns} {hash:016x}")
        }
    }
}
