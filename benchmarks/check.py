"""Compare solver outputs and time fixed-work ADMM sweeps in each runtime."""
import ast
import json
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog, minimize
from scipy.sparse import diags

N = 65536
STEPS = 64
BATCHES = 4
RUNS = 11
WARMUP = 2


def output(*argv):
    return subprocess.check_output(argv, text=True).strip()


def compare_cli():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "problem.lp"

        def check(method, expected_x, objective):
            lines = output("target/release/conicopt", method, path).splitlines()
            fields = dict(line.split(" ", 1) for line in lines)
            np.testing.assert_allclose(float(fields["objective"]), objective,
                                       rtol=0, atol=1e-6)
            np.testing.assert_allclose(ast.literal_eval(fields["x"]), expected_x,
                                       rtol=0, atol=1e-6)

        path.write_text("""Maximize
 obj: 3 x + 2 y + 7
Subject To
 cap: x + y <= 4
Bounds
 0 <= x <= 2
 0 <= y <= 3
End
""")
        lp = linprog([-3, -2], A_ub=[[1, 1]], b_ub=[4], bounds=[(0, 2), (0, 3)])
        assert lp.success
        for mode in ("simplex", "crossover", "admm", "ipm"):
            check(mode, lp.x, 7 - lp.fun)

        path.write_text("""Minimize
 obj: -3 x -2 y + [ 2 x^2 + 2 x * y + 2 y^2 ] / 2
Subject To
 cap: x + y <= 4
Bounds
 0 <= x <= 2
 0 <= y <= 3
End
""")
        qp = minimize(lambda v: v[0]**2 + v[0]*v[1] + v[1]**2 - 3*v[0] - 2*v[1],
                      [0., 0.], method="SLSQP", bounds=[(0, 2), (0, 3)],
                      constraints={"type": "ineq", "fun": lambda v: 4 - sum(v)},
                      options={"ftol": 1e-14})
        assert qp.success
        for mode in ("admm", "ipm"):
            check(mode, qp.x, qp.fun)


def native(binary):
    return [(int(ns), digest) for ns, digest in
            (line.split() for line in output(binary).splitlines())]


def python_runs(sparse):
    i = np.arange(N)
    p = 1 + (i % 7) / 4
    inv = 1 / (p + 1)
    c = (i % 257) / 32 - 4
    lower, upper = np.full(N, -1.), np.ones(N)
    transform = diags(inv, format="csr")
    z, y, w = np.empty(N), np.empty(N), np.empty(N)
    samples = []
    for run in range(RUNS + WARMUP):
        z.fill(0)
        y.fill(0)
        start = time.perf_counter_ns()
        for _ in range(STEPS):
            np.subtract(z, y, out=w)
            w += c
            if sparse:
                w = transform @ w
            else:
                w *= inv
            w += y
            np.clip(w, lower, upper, out=z)
            np.subtract(w, z, out=y)
        ns = time.perf_counter_ns() - start
        np.testing.assert_allclose(z, np.clip(c / p, lower, upper), atol=1e-8, rtol=0)
        if run >= WARMUP:
            h = 14695981039346656037
            for bits in np.concatenate((z, y)).view(np.uint64).tolist():
                h = ((h ^ bits) * 1099511628211) % (1 << 64)
            samples.append((ns, f"{h:016x}"))
    return samples


def main():
    compare_cli()
    runs = {k: [] for k in ("rust", "clang", "numpy", "scipy_csr")}
    binaries = [("rust", "target/release/kernel"), ("clang", "target/reference")]
    for batch in range(BATCHES):
        for name, binary in binaries[::1 if batch % 2 == 0 else -1]:
            runs[name].extend(native(binary))
        runs["numpy"].extend(python_runs(False))
        runs["scipy_csr"].extend(python_runs(True))
    checksums = {h for samples in runs.values() for _, h in samples}
    assert len(checksums) == 1, checksums
    medians = {}
    for name, samples in runs.items():
        assert len(samples) == RUNS * BATCHES and all(ns > 0 for ns, _ in samples)
        medians[name] = statistics.median(ns for ns, _ in samples)
    data = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin" else platform.processor() or platform.machine(),
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "clang_flags": "-O3 -ffp-contract=off",
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "kernel": "diagonal box QP scaled ADMM, rho=1",
        "variables": N, "steps": STEPS, "warmups_per_batch": WARMUP,
        "batches": BATCHES, "runs": RUNS * BATCHES,
        "samples_ns": {k: [ns for ns, _ in v] for k, v in runs.items()},
        "median_ns": medians,
        "speedup_vs": {k: v / medians["rust"] for k, v in medians.items() if k != "rust"},
        "checksum_z_dual": {k: v[0][1] for k, v in runs.items()},
    }
    Path("benchmarks/results.json").write_text(json.dumps(data, indent=2) + "\n")
    print(medians, data["speedup_vs"], checksums)


if __name__ == "__main__":
    main()
