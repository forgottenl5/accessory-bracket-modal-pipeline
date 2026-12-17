"""
Milestone 3, check 3: convergence screen at all 8 corners of the parameter space.
For each corner it solves at a production-candidate size (H_COARSE) and a finer size (H_FINE) and reports the
change in mode 1. A small change means the design is mesh-converged at H_COARSE to about that level;
a large change means the corner needs a finer mesh or a narrower parameter range.
NOTE: a change between two sizes is an INDICATOR, not an error bound.

Usage:  python3 corner_screen.py
"""
import csv
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import pipeline as pl

H_COARSE, H_MID, H_FINE = 4.0, 3.0, 2.5
WORK = Path("runs_corner_screen")


def job(args):
    rt, bt, rh, h = args
    try:
        r = pl.solve_bracket(rt, bt, rh, h, WORK, job=f"c_r{rt:g}_b{bt:g}_h{rh:g}_m{h:g}")
        return (rt, bt, rh, h, r["f1_hz"], r["n_elems"], r["min_sj"], "")
    except Exception as exc:
        return (rt, bt, rh, h, float("nan"), 0, float("nan"), f"{type(exc).__name__}: {exc}")


def main():
    WORK.mkdir(exist_ok=True)
    corners = list(itertools.product(pl.RANGES["rib_t"], pl.RANGES["base_t"], pl.RANGES["rib_h"]))
    tasks = [(rt, bt, rh, h) for rt, bt, rh in corners for h in (H_COARSE, H_MID, H_FINE)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        out = pool.map(job, tasks, chunksize=1)
    res = {(r[0], r[1], r[2], r[3]): r for r in out}
    print(f"{'rib_t':>5} {'base_t':>6} {'rib_h':>5} | {'f1@%g'%H_COARSE:>9} {'f1@%g'%H_MID:>9} {'f1@%g'%H_FINE:>9} {'chg 4->2.5':>10} {'chg 3->2.5':>10} | status")
    rows = []
    for rt, bt, rh in corners:
        a, m, b = res[(rt, bt, rh, H_COARSE)], res[(rt, bt, rh, H_MID)], res[(rt, bt, rh, H_FINE)]
        if a[7] or m[7] or b[7]:
            print(f"{rt:5g} {bt:6g} {rh:5g} | FAILED: {a[7] or m[7] or b[7]}")
            rows.append((rt, bt, rh, "", "", "", "", "", a[7] or m[7] or b[7]))
            continue
        ch = 100 * (a[4] - b[4]) / b[4]
        ch2 = 100 * (m[4] - b[4]) / b[4]
        flag = "ok" if abs(ch) <= 0.5 else "SLOW at h=4"
        print(f"{rt:5g} {bt:6g} {rh:5g} | {a[4]:9.2f} {m[4]:9.2f} {b[4]:9.2f} {ch:+10.2f} {ch2:+10.2f} | {flag}")
        rows.append((rt, bt, rh, a[4], m[4], b[4], ch, ch2, flag))
    with open("corner_screen.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rib_t", "base_t", "rib_h_above_base", f"f1_h{H_COARSE:g}", f"f1_h{H_MID:g}", f"f1_h{H_FINE:g}", "chg_4_to_2.5_pct", "chg_3_to_2.5_pct", "status"])
        w.writerows(rows)
    print("Saved corner_screen.csv")


if __name__ == "__main__":
    main()
