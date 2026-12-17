"""
Milestone 1, step B: run CalculiX on cantilever beams of increasing mesh density,
parse the .dat eigenvalue table, compare mode 1 to the Euler-Bernoulli result,
and save a mesh-convergence plot.

Usage:   python3 verify_cantilever.py
Needs:   ccx on PATH, numpy, matplotlib
"""
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from make_beam_inp import L, B, H, E, RHO, write_inp

# Cantilever (fixed-free) eigenvalues, beta_n * L. Source: see README citation list
# (Eig-PIELM arXiv:2508.15343; Flutter energy harvester arXiv:2010.04037, Table 11).
BETA_L = [1.8751, 4.6941, 7.8548]
PASS_TOL_PCT = 2.0
MESHES = [(10, 1, 1), (20, 2, 1), (40, 2, 1), (80, 4, 2)]   # (nx, ny, nz)
WORK = Path("runs")


def analytic_hz(beta_l, E, rho, L, b, h):
    """f_n = (beta_n L)^2 / (2 pi L^2) * sqrt(E I / (rho A)). Units mm, MPa, tonne/mm^3 -> Hz."""
    I = b * h**3 / 12.0        # bending about the weak axis (thickness direction)
    A = b * h
    return beta_l**2 / (2 * math.pi * L**2) * math.sqrt(E * I / (rho * A))


def run_ccx(job):
    """Run ccx on WORK/job.inp. Prints and raises on any failure."""
    r = subprocess.run(["ccx", job], cwd=WORK, capture_output=True, text=True)
    if r.returncode != 0 or not (WORK / f"{job}.dat").exists():
        print("---- ccx stdout ----\n" + r.stdout[-2000:])
        print("---- ccx stderr ----\n" + r.stderr[-2000:])
        raise RuntimeError(f"ccx failed for {job} (return code {r.returncode})")


def parse_frequencies(dat_path):
    """Return list of (mode, freq_Hz) from the EIGENVALUE OUTPUT table in a .dat file."""
    text = Path(dat_path).read_text()
    if "E I G E N V A L U E" not in text:
        raise RuntimeError(f"No eigenvalue table in {dat_path}")
    table = text.split("E I G E N V A L U E")[1]
    modes = []
    for line in table.splitlines():
        parts = line.split()
        if len(parts) == 5 and re.fullmatch(r"\d+", parts[0]):
            modes.append((int(parts[0]), float(parts[3])))   # col 4 = cycles/time = Hz
    if not modes:
        raise RuntimeError(f"Eigenvalue table empty/unparseable in {dat_path}")
    return modes


def main():
    WORK.mkdir(exist_ok=True)
    f_theory = [analytic_hz(bl, E, RHO, L, B, H) for bl in BETA_L]
    print(f"Beam: L={L} b={B} h={H} mm | E={E} MPa rho={RHO} t/mm^3")
    print("Analytic Euler-Bernoulli bending frequencies (weak axis): "
          + ", ".join(f"{f:.2f} Hz" for f in f_theory))
    print()
    print(f"{'mesh':>9} {'nodes':>7} {'elems':>6} {'mode1 [Hz]':>11} {'err %':>7}")

    rows = []
    for nx, ny, nz in MESHES:
        job = f"beam_{nx}x{ny}x{nz}"
        nn, ne = write_inp(WORK / f"{job}.inp", nx, ny, nz)
        run_ccx(job)
        f1 = parse_frequencies(WORK / f"{job}.dat")[0][1]
        err = 100 * (f1 - f_theory[0]) / f_theory[0]
        rows.append((nx, ny, nz, nn, ne, f1, err))
        print(f"{nx}x{ny}x{nz:>2} {nn:>7} {ne:>6} {f1:>11.3f} {err:>+7.2f}")

    # first 3 bending modes on the finest mesh (modes are not only bending: torsion/in-plane appear too)
    finest = parse_frequencies(WORK / f"beam_{MESHES[-1][0]}x{MESHES[-1][1]}x{MESHES[-1][2]}.dat")
    print("\nFinest mesh, all computed modes [Hz]: " + ", ".join(f"{f:.1f}" for _, f in finest))
    print("(Only mode 1 is compared. Other modes include in-plane bending and torsion, "
          "which this formula does not cover.)")

    last_err = rows[-1][-1]
    print(f"\nRESULT: finest-mesh error = {last_err:+.2f}% (tolerance ±{PASS_TOL_PCT}%) -> "
          + ("PASS" if abs(last_err) <= PASS_TOL_PCT else "FAIL"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dofs = [3 * r[3] for r in rows]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(dofs, [r[5] for r in rows], "o-", label="CalculiX C3D20R")
        ax.axhline(f_theory[0], color="k", ls="--", label=f"Euler-Bernoulli {f_theory[0]:.2f} Hz")
        ax.set_xscale("log")
        ax.set_xlabel("degrees of freedom (3 x nodes)")
        ax.set_ylabel("mode 1 frequency [Hz]")
        ax.set_title("Cantilever beam: mesh convergence")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("cantilever_convergence.png", dpi=150)
        print("Saved cantilever_convergence.png")
    except ImportError:
        print("matplotlib not installed; skipped plot (pip install matplotlib)")

    sys.exit(0 if abs(last_err) <= PASS_TOL_PCT else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        sys.exit(2)
