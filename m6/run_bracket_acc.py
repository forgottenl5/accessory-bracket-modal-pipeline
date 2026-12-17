#!/usr/bin/env python3
"""Single-design run WITH the lumped accessory (Milestone 6).

Usage: python3 run_bracket_acc.py RIB_T BASE_T RIB_H H [--mass KG] [--none]
  --mass KG  accessory mass in kg (default: pipeline.ACCESSORY, 5 kg); inertia scales with mass
  --none     bare bracket (no accessory), for comparison
Example: python3 run_bracket_acc.py 6 8 22 3
"""
import argparse
import copy
import sys
import time

import pipeline as pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rib_t", type=float)
    ap.add_argument("base_t", type=float)
    ap.add_argument("rib_h", type=float)
    ap.add_argument("h", type=float)
    ap.add_argument("--mass", type=float, default=None)
    ap.add_argument("--none", action="store_true")
    ap.add_argument("--work", default="work_single")
    a = ap.parse_args()

    acc = None
    if not a.none:
        acc = copy.deepcopy(pl.ACCESSORY)
        if a.mass is not None:
            s = a.mass / acc["mass_kg"]
            acc["mass_kg"] = a.mass
            acc["inertia_tmm2"] = tuple(v * s for v in acc["inertia_tmm2"])
    t0 = time.time()
    r = pl.solve_bracket(a.rib_t, a.base_t, a.rib_h, a.h, a.work, job="single_acc" if acc else "single_bare",
                         verbose=True, accessory=acc)
    print(f"bracket mass     : {r['mass_g']:.1f} g (CAD {r['cad_mass_g']:.1f} g)")
    if acc:
        print(f"accessory        : {acc['mass_kg']} kg at CG {acc['cg']}, {r['n_patch_nodes']} patch nodes rigidly tied")
    print("first modes (Hz) :", ", ".join(f"{f:.2f}" for f in r["freqs"]))
    print(f"MODE 1           : {r['f1_hz']:.2f} Hz   ({r['n_elems']} tets, min SJ {r['min_sj']:.2f}, {time.time()-t0:.0f} s)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERR:", repr(e))
        sys.exit(1)
