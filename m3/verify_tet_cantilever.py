"""
Milestone 3, check 1: verify the TET pipeline (build123d -> STEP -> Gmsh C3D10 -> .inp -> ccx)
on the Milestone 1 cantilever, where the answer is known (Euler-Bernoulli, 104.13 Hz).
Also runs a NEGATIVE CONTROL with the Gmsh->Abaqus node reorder switched off, to show the
reorder matters (if it didn't, the check would prove nothing).

Usage:  python3 verify_tet_cantilever.py
"""
import math
import sys
from pathlib import Path

import pipeline as pl

L, B, H = 200.0, 10.0, 5.0
TOL_PCT = 2.0
SIZES = [8.0, 5.0, 3.0, 2.0]
WORK = Path("runs_tet_cantilever")


def analytic_hz():
    I, A = B * H ** 3 / 12.0, B * H
    return 1.8751 ** 2 / (2 * math.pi * L ** 2) * math.sqrt(pl.E_MPA * I / (pl.RHO * A))


def run(h, swap, verbose=True):
    from build123d import Align, Box
    beam = Box(L, B, H, align=(Align.MIN, Align.CENTER, Align.CENTER))
    tag = f"tet_h{h:g}_{'swap' if swap else 'noswap'}"
    step = WORK / f"{tag}.step"
    pl.export_step(beam, step)
    fixed = [(-0.01, -B, -H, 0.01, B, H)]                      # the x = 0 end face
    info = pl.mesh_step_to_inp(step, WORK / f"{tag}.inp", h, fixed, n_modes=3, curvature=0, swap=swap)
    pl.run_ccx(tag, WORK, verbose=verbose)
    f1 = pl.parse_frequencies(WORK / f"{tag}.dat")[0][1]
    return f1, info


def main():
    WORK.mkdir(exist_ok=True)
    f_an = analytic_hz()
    print(f"Cantilever {L}x{B}x{H} mm, E={pl.E_MPA} nu={pl.NU} rho={pl.RHO}; analytic mode 1 = {f_an:.2f} Hz\n")
    print(f"{'h [mm]':>6} {'tets':>6} {'nodes':>6} {'min SICN':>8} {'ordering ok':>11} {'f1 [Hz]':>9} {'err %':>7}")
    rows = []
    for h in SIZES:
        f1, info = run(h, swap=True)
        err = 100 * (f1 - f_an) / f_an
        rows.append((h, info["n_nodes"], err))
        print(f"{h:6.1f} {info['n_elems']:6d} {info['n_nodes']:6d} {info['min_quality']:8.2f} "
              f"{info['order_match_written']*100:10.0f}% {f1:9.3f} {err:+7.2f}")
    final_err = rows[-1][2]

    print("\nNEGATIVE CONTROL (reorder OFF, h = 3 mm):")
    try:
        f1n, infon = run(3.0, swap=False, verbose=False)
        print(f"  ordering match {infon['order_match_written']*100:.0f}% -> f1 = {f1n:.2f} Hz "
              f"({100*(f1n-f_an)/f_an:+.1f}% vs analytic)")
    except Exception as exc:
        print(f"  ccx rejected the deck: {type(exc).__name__}: {exc}")

    ok = abs(final_err) <= TOL_PCT
    print(f"\nRESULT: finest-mesh tet error = {final_err:+.2f}% (tolerance +/-{TOL_PCT}%) -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        sys.exit(2)
