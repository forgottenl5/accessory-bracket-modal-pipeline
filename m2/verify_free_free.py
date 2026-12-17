"""
Milestone 2, part A: free-free beam, CalculiX vs Euler-Bernoulli.

- Builds a free-free (unconstrained) C3D20R beam at three mesh densities.
- Skips the six rigid-body modes (near-zero frequency).
- Identifies bending-through-thickness modes from the mode shapes (so torsion,
  width-bending and axial modes are not mixed up with them).
- Compares the first 3 bending modes to the analytic frequencies, where beta_n*L are
  computed from the characteristic equation cos(x)cosh(x)=1.

Usage:  python3 verify_free_free.py
"""
import sys
from pathlib import Path

import beamlib as bl

L, B, H = 200.0, 10.0, 5.0
E, NU, RHO = 71000.0, 0.33, 2.67e-9      # verification case: any consistent values work
N_MODES = 16
N_COMPARE = 3
MESHES = [(20, 2, 1), (40, 2, 1), (80, 4, 2)]
TOL_PCT = 2.0
RIGID_HZ = 1.0                            # modes below this are rigid-body modes
WORK = Path("runs_free_free")


def main():
    WORK.mkdir(exist_ok=True)
    I, A = B * H ** 3 / 12.0, B * H
    betas = bl.free_free_beta_l(N_COMPARE)
    f_an = [bl.eb_freq_hz(b, E, RHO, L, I, A) for b in betas]
    print(f"Free-free beam L={L} b={B} h={H} mm, E={E} MPa, nu={NU}, rho={RHO} t/mm^3")
    print("beta_n L (from cos x cosh x = 1): " + ", ".join(f"{b:.4f}" for b in betas))
    print("Analytic Euler-Bernoulli [Hz]:    " + ", ".join(f"{f:.2f}" for f in f_an))
    print()

    worst = 0.0
    history = []
    for nx, ny, nz in MESHES:
        job = f"ff_{nx}x{ny}x{nz}"
        coords = bl.write_inp(WORK / f"{job}.inp", L, B, H, nx, ny, nz, E, NU, RHO, N_MODES)
        bl.run_ccx(job, WORK)
        freqs = bl.parse_frequencies(WORK / f"{job}.dat")
        shapes = bl.parse_mode_shapes(WORK / f"{job}.dat")

        rigid = [f for _, f in freqs if abs(f) < RIGID_HZ]
        print(f"Mesh {nx}x{ny}x{nz}: {len(coords)} nodes | rigid-body modes found: {len(rigid)} "
              f"(max |f| = {max(abs(f) for f in rigid):.4f} Hz)")
        if len(rigid) != 6:
            print(f"  WARNING: expected 6 rigid-body modes, found {len(rigid)}")

        bend = [(m, f) for m, f in freqs if abs(f) >= RIGID_HZ
                and bl.classify_mode(shapes[m], coords) == "bend_z"]
        if len(bend) < N_COMPARE:
            raise RuntimeError(f"only {len(bend)} thickness-bending modes found in {N_COMPARE}+ expected; "
                               f"increase N_MODES")
        print("  all elastic modes: " + ", ".join(
            f"{f:.1f}({bl.classify_mode(shapes[m], coords)})" for m, f in freqs if abs(f) >= RIGID_HZ))
        errs = []
        for n in range(N_COMPARE):
            m, f = bend[n]
            e = 100 * (f - f_an[n]) / f_an[n]
            if abs(e) > 10.0:   # guard against mode misclassification
                raise RuntimeError(f"bending mode {n+1} = {f:.1f} Hz is >10% from analytic "
                                   f"{f_an[n]:.1f} Hz; mode classification is suspect")
            errs.append(e)
            print(f"  bending n={n+1} (ccx mode {m}): {f:9.2f} Hz  analytic {f_an[n]:9.2f}  err {e:+.2f}%")
        history.append(((nx, ny, nz), 3 * len(coords), errs))
        if (nx, ny, nz) == MESHES[-1]:
            worst = max(abs(e) for e in errs)

    print(f"\nRESULT (finest mesh, worst of first {N_COMPARE} bending modes): {worst:.2f}% "
          f"(tolerance {TOL_PCT}%) -> {'PASS' if worst <= TOL_PCT else 'FAIL'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for n in range(N_COMPARE):
            ax.plot([h[1] for h in history], [h[2][n] for h in history], "o-", label=f"bending mode {n+1}")
        ax.axhline(0, color="k", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("degrees of freedom (3 x nodes)")
        ax.set_ylabel("error vs Euler-Bernoulli [%]")
        ax.set_title("Free-free beam: CalculiX vs analytic")
        ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig("free_free_convergence.png", dpi=150)
        print("Saved free_free_convergence.png")
    except ImportError:
        print("matplotlib not installed; skipped plot")
    sys.exit(0 if worst <= TOL_PCT else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        sys.exit(2)
