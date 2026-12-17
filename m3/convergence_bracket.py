"""
Milestone 3, check 2: bracket mesh-convergence study.

Runs the full pipeline (build123d -> STEP -> Gmsh C3D10 -> ccx) at decreasing element sizes for two
designs: the baseline and the thinnest corner of the parameter space (hardest to mesh). Reports mode 1,
and picks the coarsest size whose mode-1 frequency is within CONV_TOL_PCT of the finest result.
Convergence is judged WITHOUT comparing the finest mesh to itself: the converged value is estimated by
Richardson extrapolation from the three finest meshes (observed order p solved from the data), and every
mesh is reported as % error against that estimate. If the sequence is not monotone or p is implausible,
the script says so and falls back to 'difference vs finest' only, flagged as such.

Usage:  python3 convergence_bracket.py
"""
import sys
import time
from pathlib import Path

import pipeline as pl

import csv
import math

DESIGNS = {
    "baseline": (6.0, 8.0, 22.0),      # rib_h is height ABOVE the base plate (same geometry as before: 8 + 22 = 30)
    "thin_base": (2.0, 4.0, 40.0),     # thinnest rib, thinnest base, tallest rib
}
SIZES = [8.0, 6.0, 4.0, 3.0, 2.5]
TARGET_PCT = 0.5
WORK = Path("runs_convergence")


def richardson(hs, fs):
    """f(h) = f* + C h^p from the three finest meshes. Returns (f_star, p) or None if not applicable."""
    (ha, hb, hc), (fa, fb, fc) = hs[-3:], fs[-3:]
    da, db = fa - fb, fb - fc
    if da * db <= 0 or db == 0:                    # not monotone
        return None
    target = da / db
    g = lambda p: (ha ** p - hb ** p) / (hb ** p - hc ** p) - target
    lo, hi = 0.05, 8.0
    if g(lo) * g(hi) > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if g(lo) * g(mid) <= 0 else (mid, hi)
    p = 0.5 * (lo + hi)
    if not (1.0 <= p <= 4.0):                      # implausible order -> extrapolation is not trustworthy
        return None
    C = (fb - fc) / (hb ** p - hc ** p)
    return fc - C * hc ** p, p


def load_cached():
    with open("bracket_convergence.csv") as f:
        out = []
        for r in csv.DictReader(f):
            for k in ("rib_t", "base_t", "rib_h", "h", "tets", "nodes", "min_sj", "f1", "f2", "mass_g", "seconds"):
                r[k] = float(r[k])
            out.append(r)
    return out


def main():
    WORK.mkdir(exist_ok=True)
    reuse = "--reuse" in sys.argv
    cached = load_cached() if reuse else []
    allrows, summary = [], {}
    for name, (rt, bt, rh) in DESIGNS.items():
        print(f"\n{name} (rib_t={rt:g}, base_t={bt:g}, rib_h={rh:g})")
        if not reuse:
            print(f"{'h [mm]':>6} {'tets':>7} {'nodes':>7} {'minSJ':>6} {'f1 [Hz]':>9} {'f2 [Hz]':>9} {'mass [g]':>8} {'time [s]':>8}")
        rows = [dict(r) for r in cached if r['design'] == name]
        for h in ([] if reuse else SIZES):
            t0 = time.time()
            r = pl.solve_bracket(rt, bt, rh, h, WORK)
            dt = time.time() - t0
            if abs(r["mass_g"] - r["cad_mass_g"]) / r["cad_mass_g"] > 1e-3:
                raise RuntimeError("Gmsh volume and CAD volume disagree by >0.1%: geometry import problem")
            rows.append(dict(design=name, rib_t=rt, base_t=bt, rib_h=rh, h=h, tets=r["n_elems"], nodes=r["n_nodes"],
                             min_sj=r["min_sj"], f1=r["f1_hz"], f2=r["freqs"][1], mass_g=r["mass_g"], seconds=dt))
            print(f"{h:6.1f} {r['n_elems']:7d} {r['n_nodes']:7d} {r['min_sj']:6.2f} {r['f1_hz']:9.2f} "
                  f"{r['freqs'][1]:9.2f} {r['mass_g']:8.1f} {dt:8.1f}")
        hs, fs = [r["h"] for r in rows], [r["f1"] for r in rows]
        rich = richardson(hs, fs)
        if rich is None:
            print("  Richardson NOT applicable (not monotone, or observed order outside 1-4). "
                  "Falling back to difference vs finest mesh (this is NOT an error estimate).")
            ref, label = fs[-1], "diff vs finest"
        else:
            ref, p = rich
            label = "error vs extrapolated"
            print(f"  Richardson: observed order p = {p:.2f}, extrapolated f1 = {ref:.2f} Hz")
        errs = [100 * (f - ref) / ref for f in fs]
        for r, e in zip(rows, errs):
            r["err_pct"] = e
            r["err_kind"] = label
        print(f"  {label}: " + ", ".join(f"h={h:g}: {e:+.2f}%" for h, e in zip(hs, errs)))
        ok = [h for h, e in zip(hs, errs) if abs(e) <= TARGET_PCT]
        summary[name] = (max(ok) if ok else None, rich is not None)
        allrows += rows

    with open("bracket_convergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
        w.writeheader(); w.writerows(allrows)
    print("\nSaved bracket_convergence.csv")
    print("\nSUMMARY: coarsest h with |error| <= %.1f%% per design:" % TARGET_PCT)
    for n, (h, rich) in summary.items():
        print(f"  {n:9s}: {('h = %g mm' % h) if h else 'none of the tested sizes'}  "
              f"({'extrapolated reference' if rich else 'FALLBACK: finest-mesh reference, weak evidence'})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        for n in DESIGNS:
            rr = [r for r in allrows if r["design"] == n]
            ax.plot([3 * r["nodes"] for r in rr], [r["err_pct"] for r in rr], "o-", label=n)
        ax.axhspan(-TARGET_PCT, TARGET_PCT, color="0.88", label=f"+/-{TARGET_PCT}% band")
        ax.set_xscale("log"); ax.set_xlabel("degrees of freedom (3 x nodes)")
        kinds = {r["err_kind"] for r in allrows}
        ax.set_ylabel("mode 1 error vs extrapolated value [%]" if kinds == {"error vs extrapolated"} else "mode 1 difference vs finest mesh [%]")
        if kinds != {"error vs extrapolated"}:
            ax.set_title("Bracket mesh convergence (C3D10)\ndifference vs finest mesh: an indicator, not an error bound", fontsize=10)
        ax.set_title("Bracket mesh convergence (C3D10)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig("bracket_convergence.png", dpi=150)
        print("Saved bracket_convergence.png")
    except ImportError:
        print("matplotlib not installed; skipped plot")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        sys.exit(2)
