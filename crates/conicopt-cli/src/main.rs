use conicopt_core::*;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: conicopt ipm|admm|simplex|crossover model.lp|model.mps".into());
    }
    let mut model = LinearModel::read(&args[1])?;
    let (obj, x) = match args[0].as_str() {
        "simplex" | "crossover" => {
            let s = if args[0] == "simplex" {
                model.simplex(None)?
            } else {
                model.crossover()?
            };
            println!("shadow_prices {:?}", s.shadow_price);
            (s.objective, s.x)
        }
        "ipm" => {
            let m = model.export()?;
            let s = m.qp.ipm()?;
            if s.status != SolverStatus::Solved {
                return Err(format!("{:?}", s.status));
            }
            (m.original_objective(s.obj_val), s.x)
        }
        "admm" => {
            let m = model.export()?;
            let (offset, sense) = (m.offset, m.sense);
            match Admm::new(m.qp)?.solve() {
                Outcome::Optimal { x, objective, .. } => (offset + objective * sense as f64, x),
                other => return Err(format!("{other:?}")),
            }
        }
        _ => return Err("unknown solver".into()),
    };
    println!("objective {obj}\nx {x:?}");
    Ok(())
}
