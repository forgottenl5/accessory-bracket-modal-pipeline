"""
Milestone 2, part B: reproduce a published free-free beam experiment.

Source: Krejci, J. & Benes, P. (2020). "A comparison of two modal analysis methods:
An impact hammer versus laser vibrometry." Acta Polytechnica 60(5), 420-427.
https://doi.org/10.14311/AP.2020.60.0420     (Tables 2 and 3, "longitudinal" modes)

Beam as documented in the paper: 400 x 40 x 10 mm, E = 2e11 Pa, rho = 7870 kg/m^3,
free-free (soft foam pad). The paper does NOT state Poisson's ratio or the material
name; nu = 0.30 is OUR assumption (bending frequencies are only weakly sensitive to it).
The paper's 1.8 g accelerometer (0.14% of the ~1.26 kg beam) is not modelled.

PASS CRITERIA (set before running):
  * all 5 bending modes within 2% of the paper's FEM (COMSOL) values, and
  * bending modes 1-3 within 2% of the paper's analytic values.
Comparison with the paper's MEASURED frequencies is reported but is NOT a pass/fail test:
the paper's own analytic and FEM values differ from its measurements by up to ~4%, and
E and rho there are nominal values, not measured on this beam.

Usage:  python3 benchmark_published.py
"""
import sys
from pathlib import Path

import beamlib as bl

L, B, H = 400.0, 40.0, 10.0              # mm
E = 2.0e11 / 1e6                          # Pa -> MPa  (= 200000)
RHO = 7870.0 * 1e-12                      # kg/m^3 -> tonne/mm^3 (= 7.87e-9)
NU = 0.30                                 # assumed, not stated in the paper
N_MODES = 20
MESHES = [(40, 4, 1), (80, 8, 2), (120, 12, 3)]
TOL_PCT = 2.0
RIGID_HZ = 1.0
WORK = Path("runs_benchmark")

# Values as printed in the paper (Hz): "longitudinal" modes 1-5 = transverse bending.
PAPER_ANALYTIC = [324.0, 893.0, 1750.0, 2893.0, 4322.0]       # Table 3, "equation" column
PAPER_FEM      = [323.3, 888.4, 1734.0, 2849.0, 4222.0]       # Table 3, FEM column
PAPER_MEASURED = [336.0, 921.0, 1784.0, 2949.0, 4354.0]       # Table 3, static sensor


def pct(a, b):
    return 100.0 * (a - b) / b


def main():
    WORK.mkdir(exist_ok=True)
    I, A = B * H ** 3 / 12.0, B * H
    betas = bl.free_free_beta_l(5)
    own_analytic = [bl.eb_freq_hz(b, E, RHO, L, I, A) for b in betas]
    print(f"Benchmark beam {L:.0f}x{B:.0f}x{H:.0f} mm, E={E:.0f} MPa, rho={RHO:.3e} t/mm^3, nu={NU} (assumed)")
    print("Our own Euler-Bernoulli check [Hz]: " + ", ".join(f"{f:.1f}" for f in own_analytic))
    print("Paper's analytic values          [Hz]: " + ", ".join(f"{f:.0f}" for f in PAPER_ANALYTIC))
    print()

    final = None
    for nx, ny, nz in MESHES:
        job = f"bm_{nx}x{ny}x{nz}"
        coords = bl.write_inp(WORK / f"{job}.inp", L, B, H, nx, ny, nz, E, NU, RHO, N_MODES)
        bl.run_ccx(job, WORK)
        freqs = bl.parse_frequencies(WORK / f"{job}.dat")
        shapes = bl.parse_mode_shapes(WORK / f"{job}.dat")
        rigid = [f for _, f in freqs if abs(f) < RIGID_HZ]
        bend = [(m, f) for m, f in freqs if abs(f) >= RIGID_HZ
                and bl.classify_mode(shapes[m], coords) == "bend_z"]
        print(f"Mesh {nx}x{ny}x{nz} ({len(coords)} nodes, {3*len(coords)} DOF): "
              f"rigid-body modes = {len(rigid)}, thickness-bending modes found = {len(bend)}")
        if len(bend) < 5:
            raise RuntimeError(f"found only {len(bend)} of 5 needed bending modes; increase N_MODES")
        print("   bend modes [Hz]: " + ", ".join(f"{f:.1f}" for _, f in bend[:5]))
        for n in range(5):   # guard against mode misclassification
            if abs(pct(bend[n][1], own_analytic[n])) > 10.0:
                raise RuntimeError(f"bending mode {n+1} = {bend[n][1]:.1f} Hz is >10% from the analytic "
                                   f"{own_analytic[n]:.1f} Hz; mode classification is suspect")
        final = [f for _, f in bend[:5]]

    print("\nFinest mesh vs the paper (Hz and % difference of OUR result relative to each column):")
    print(f"{'n':>2} {'ours':>8} | {'paper FEM':>9} {'%':>6} | {'paper analytic':>14} {'%':>6} | "
          f"{'paper measured':>14} {'%':>6}")
    ok_fem, ok_an = True, True
    for n in range(5):
        f = final[n]
        d_fem, d_an, d_meas = pct(f, PAPER_FEM[n]), pct(f, PAPER_ANALYTIC[n]), pct(f, PAPER_MEASURED[n])
        ok_fem &= abs(d_fem) <= TOL_PCT
        if n < 3:
            ok_an &= abs(d_an) <= TOL_PCT
        print(f"{n+1:>2} {f:8.1f} | {PAPER_FEM[n]:9.1f} {d_fem:+6.2f} | {PAPER_ANALYTIC[n]:14.0f} {d_an:+6.2f} | "
              f"{PAPER_MEASURED[n]:14.0f} {d_meas:+6.2f}")

    print(f"\nvs paper FEM, modes 1-5, tol {TOL_PCT}%:      {'PASS' if ok_fem else 'FAIL'}")
    print(f"vs paper analytic, modes 1-3, tol {TOL_PCT}%:  {'PASS' if ok_an else 'FAIL'}")
    print("vs paper measured: reported only (see docstring); not a pass/fail criterion.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = range(1, 6)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(x, [pct(f, m) for f, m in zip(final, PAPER_MEASURED)], "o-", label="CalculiX (ours)")
        ax.plot(x, [pct(f, m) for f, m in zip(PAPER_FEM, PAPER_MEASURED)], "s--", label="paper FEM (COMSOL)")
        ax.plot(x, [pct(f, m) for f, m in zip(PAPER_ANALYTIC, PAPER_MEASURED)], "^:", label="paper analytic")
        ax.axhline(0, color="k", lw=1)
        ax.set_xlabel("bending mode number"); ax.set_ylabel("difference vs paper's measured frequency [%]")
        ax.set_title("Free-free steel beam, 400x40x10 mm"); ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig("benchmark_vs_measured.png", dpi=150)
        print("Saved benchmark_vs_measured.png")
    except ImportError:
        print("matplotlib not installed; skipped plot")
    sys.exit(0 if (ok_fem and ok_an) else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        sys.exit(2)
