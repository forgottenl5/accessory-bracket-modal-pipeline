"""
Milestone 6: data factory WITH the lumped accessory (0.5 kg generic mass, rigid patch on the mounting face).
Same 256 Sobol designs as Milestone 4, so results compare design-by-design with the bare bracket.

* 256 designs (Sobol, scrambled, fixed seed; 2^8 for balance), mesh size h = 3 mm (Milestone 3 choice).
* RESUMABLE: re-run the same command and it skips designs already in data/dataset.csv or data/failures.csv.
* Failures (bad mesh, ccx error, CAD error) are LOGGED to data/failures.csv, never crash the sweep.
* Big solver files are deleted after each run (a run's .inp/.dat/.frd are tens of MB).

Usage:   python3 data_factory.py [--limit N] [--workers W] [--retry-failed]
  --limit N       run only the first N designs of the 256 (use e.g. 8 for a quick test)
  --workers W     parallel runs (use 3 on your PC: ~1.6 GB RAM per run at h=3)
Outputs: data/dataset.csv, data/failures.csv
"""
import argparse
import copy
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"          # one thread per ccx so parallel workers do not fight
os.environ["CCX_NPROC_EQUATION_SOLVER"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import qmc

import pipeline as pl

H_MESH = 3.0
ACC_KG = 0.5                                   # generic accessory mass (assumption, see README)
SEED = 20261008
M_BASE2 = 8                                   # 2**8 = 256 designs
KEYS = ["rib_t", "base_t", "rib_h"]
OUT = Path("data")
WORK = OUT / "work"
FIELDS = ["id", "rib_t", "base_t", "rib_h", "f1_hz", "f2_hz", "mass_g", "n_tets", "n_nodes", "min_sj", "seconds"]
FAIL_FIELDS = ["id", "rib_t", "base_t", "rib_h", "error", "seconds"]


def design_points():
    """All 256 Sobol designs, scaled to the parameter ranges, rounded to 0.001 mm."""
    u = qmc.Sobol(d=3, scramble=True, seed=SEED).random_base2(M_BASE2)
    lo = np.array([pl.RANGES[k][0] for k in KEYS])
    hi = np.array([pl.RANGES[k][1] for k in KEYS])
    return np.round(lo + u * (hi - lo), 3)


def accessory():
    acc = copy.deepcopy(pl.ACCESSORY)
    s = ACC_KG / acc["mass_kg"]
    acc["mass_kg"] = ACC_KG
    acc["inertia_tmm2"] = tuple(v * s for v in acc["inertia_tmm2"])
    return acc


def work(task):
    i, rt, bt, rh = task
    wd = WORK / f"w{os.getpid()}"
    wd.mkdir(parents=True, exist_ok=True)
    job = f"d{i:04d}"
    t0 = time.time()
    row, err = None, ""
    try:
        r = pl.solve_bracket(rt, bt, rh, H_MESH, wd, job=job, verbose=False, accessory=accessory())
        if abs(r["mass_g"] - r["cad_mass_g"]) / r["cad_mass_g"] > 1e-3:
            raise RuntimeError("Gmsh volume and CAD volume disagree by >0.1%")
        if r["n_patch_nodes"] < 50:
            raise RuntimeError(f"accessory patch has only {r['n_patch_nodes']} nodes")
        if not (r["f1_hz"] > 1.0):
            raise RuntimeError(f"implausible mode 1 = {r['f1_hz']} Hz")
        row = dict(id=i, rib_t=rt, base_t=bt, rib_h=rh, f1_hz=round(r["f1_hz"], 4), f2_hz=round(r["freqs"][1], 4),
                   mass_g=round(r["mass_g"], 4), n_tets=r["n_elems"], n_nodes=r["n_nodes"],
                   min_sj=round(r["min_sj"], 4), seconds=round(time.time() - t0, 1))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]
    finally:
        for p in wd.glob(f"{job}.*"):
            try:
                p.unlink()
            except OSError:
                pass
    return i, rt, bt, rh, row, err, round(time.time() - t0, 1)


def read_ids(path):
    if not path.exists():
        return set()
    with open(path) as f:
        return {int(r["id"]) for r in csv.DictReader(f)}


def append(path, fields, rowdict):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(rowdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2 ** M_BASE2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    ds, fl = OUT / "dataset.csv", OUT / "failures.csv"
    done = read_ids(ds) | (set() if a.retry_failed else read_ids(fl))
    X = design_points()
    tasks = [(i, *map(float, X[i])) for i in range(min(a.limit, len(X))) if i not in done]
    total = min(a.limit, len(X))
    print(f"{total} designs requested, {len(done & set(range(total)))} already done, {len(tasks)} to run, "
          f"{a.workers} worker(s), h = {H_MESH} mm", flush=True)
    t_start, n_ok, n_fail = time.time(), 0, 0
    with Pool(a.workers) as pool:
        for k, (i, rt, bt, rh, row, err, dt) in enumerate(pool.imap_unordered(work, tasks), start=1):
            if row:
                append(ds, FIELDS, row)
                n_ok += 1
                msg = f"f1={row['f1_hz']:.1f} Hz mass={row['mass_g']:.1f} g"
            else:
                append(fl, FAIL_FIELDS, dict(id=i, rib_t=rt, base_t=bt, rib_h=rh, error=err, seconds=dt))
                n_fail += 1
                msg = f"FAILED: {err[:90]}"
            el = time.time() - t_start
            eta = el / k * (len(tasks) - k)
            print(f"[{k}/{len(tasks)}] id={i:3d} rib_t={rt:5.2f} base_t={base_t_fmt(bt)} rib_h={rh:5.2f} | {msg} "
                  f"| {dt:.0f}s | elapsed {el/60:.1f} min, ETA {eta/60:.1f} min", flush=True)
    print(f"\nDone this session: {n_ok} ok, {n_fail} failed. Totals on disk: "
          f"{len(read_ids(ds))} ok, {len(read_ids(fl))} failed. Files: {ds}, {fl}")


def base_t_fmt(v):
    return f"{v:5.2f}"


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume.")
        sys.exit(130)
