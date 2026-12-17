#!/usr/bin/env python3
"""Milestone 6/7 add-on: how much does mode 1 of the optimized bracket move across the quoted A356-T6 property range?

Runs real FEA (same mesh/pipeline, 0.5 kg accessory) on the optimum design with different E and density.
Usage: python3 material_sensitivity.py [--workers 2]     Output: results/material_sensitivity.csv
Design is read from results/optimum.json.
"""
import argparse
import copy
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CCX_NPROC_EQUATION_SOLVER"] = "1"
import pandas as pd

import pipeline as pl

HERE = Path(__file__).resolve().parent
H = 3.0
# (label, E in MPa, density in tonne/mm^3). Ranges quoted by secondary sources: E 70-80 GPa, density 2.65-2.71 g/cm3.
CASES = [("baseline (used in all runs)", 71000.0, 2.67e-9),
         ("E = 70 GPa", 70000.0, 2.67e-9),
         ("E = 72.4 GPa", 72400.0, 2.67e-9),
         ("E = 75 GPa", 75000.0, 2.67e-9),
         ("E = 80 GPa", 80000.0, 2.67e-9),
         ("density = 2.65 g/cm3", 71000.0, 2.65e-9),
         ("density = 2.71 g/cm3", 71000.0, 2.71e-9),
         ("worst low: E 70 GPa, density 2.71", 70000.0, 2.71e-9),
         ("worst high: E 80 GPa, density 2.65", 80000.0, 2.65e-9)]


def run(task):
    i, label, E, rho, rt, bt, rh = task
    from build123d import Align  # noqa: F401  (import check)
    wd = HERE / "work_sens" / f"c{i}"
    wd.mkdir(parents=True, exist_ok=True)
    acc = copy.deepcopy(pl.ACCESSORY)
    s = 0.5 / acc["mass_kg"]
    acc["mass_kg"] = 0.5
    acc["inertia_tmm2"] = tuple(v * s for v in acc["inertia_tmm2"])
    job = f"s{i}"
    try:
        part = pl.make_bracket(rt, bt, rh)
        step = wd / f"{job}.step"
        pl.export_step(part, step)
        pl.mesh_step_to_inp(step, wd / f"{job}.inp", H, pl.hole_boxes(bt), n_modes=3, accessory=acc, E=E, rho=rho)
        pl.run_ccx(job, wd, verbose=False)
        f1 = pl.parse_frequencies(wd / f"{job}.dat")[0][1]
        err = ""
    except Exception as exc:
        f1, err = float("nan"), f"{type(exc).__name__}: {exc}"[:200]
    for p in wd.glob(f"{job}.*"):
        p.unlink()
    return i, label, E, rho, f1, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    d = json.load(open(HERE / "results" / "optimum.json"))
    rt, bt, rh = d["rib_t"], d["base_t"], d["rib_h"]
    print(f"Design: rib_t {rt}, base_t {bt}, rib_h {rh}; {len(CASES)} cases, h = {H} mm", flush=True)
    t0 = time.time()
    tasks = [(i, l, E, r, rt, bt, rh) for i, (l, E, r) in enumerate(CASES)]
    with Pool(a.workers) as p:
        res = sorted(p.map(run, tasks))
    df = pd.DataFrame(res, columns=["i", "case", "E_MPa", "rho_t_mm3", "f1_hz", "error"]).drop(columns="i")
    base = df.f1_hz.iloc[0]
    df["change_pct"] = (df.f1_hz / base - 1) * 100
    df["meets_200Hz"] = df.f1_hz >= 200.0
    df.to_csv(HERE / "results" / "material_sensitivity.csv", index=False)
    print(df[["case", "f1_hz", "change_pct", "meets_200Hz", "error"]].round(2).to_string(index=False))
    print(f"\n({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERR:", repr(e))
        raise
