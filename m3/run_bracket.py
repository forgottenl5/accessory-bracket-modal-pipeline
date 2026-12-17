"""
Solve ONE bracket design end to end and print the result.

Usage:  python3 run_bracket.py RIB_T BASE_T RIB_H [H]
        RIB_T 2-12 mm, BASE_T 4-12 mm, RIB_H 5-40 mm (height above the base plate), H = mesh size (default 3)
Example: python3 run_bracket.py 6 8 22 3
"""
import sys
import time

import pipeline as pl

if len(sys.argv) < 4:
    sys.exit(__doc__)
rt, bt, rh = (float(a) for a in sys.argv[1:4])
h = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
try:
    t0 = time.time()
    r = pl.solve_bracket(rt, bt, rh, h, "runs_single")
    print(f"design rib_t={rt:g} base_t={bt:g} rib_h={rh:g} | mesh h={h:g} mm: {r['n_elems']} tets, {r['n_nodes']} nodes, "
          f"{r['n_fixed']} fixed bore nodes, min scaled Jacobian {r['min_sj']:.2f}")
    print(f"mass = {r['mass_g']:.1f} g (CAD {r['cad_mass_g']:.1f} g)")
    print(f"mode 1 = {r['f1_hz']:.2f} Hz, mode 2 = {r['freqs'][1]:.2f} Hz   [{time.time()-t0:.0f} s]")
except Exception as exc:
    print(f"ERROR: {type(exc).__name__}: {exc}")
    sys.exit(2)
