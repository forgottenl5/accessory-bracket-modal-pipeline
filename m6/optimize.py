#!/usr/bin/env python3
"""Milestone 6: lightest bracket whose mode 1 (with the 0.5 kg accessory) is above the target, on the surrogate.

Method: evaluate the trained surrogate on a 0.1 mm grid over the training box (2.9 M designs), take the lowest
bracket mass (exact closed form) among designs with predicted mode 1 >= target * (1 + margin). Using a grid
(not a gradient optimizer) guarantees the global optimum on that grid and stays inside the training range.

Usage: python3 optimize.py [--target 200] [--margin 0.02]
Needs: results/best_model.joblib (from train_surrogates.py), data/dataset.csv
Outputs: results/optimum.json, results/mass_vs_frequency.csv, results/mass_vs_frequency.png
"""
import argparse
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RANGES = {"rib_t": (2.0, 12.0), "base_t": (4.0, 12.0), "rib_h": (5.0, 40.0)}
RHO = 2.67e-3                                   # g/mm^3 (2.67e-9 tonne/mm^3)


def mass_g(rib_t, base_t, rib_h):
    """Exact bracket mass from the geometry (verified against all 256 FEA runs to 0.000%)."""
    return (38400.0 + 8802.9 * base_t + 102.0 * rib_t * rib_h) * RHO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=200.0)
    ap.add_argument("--margin", type=float, default=0.02)
    a = ap.parse_args()
    thr = a.target * (1 + a.margin)

    model = joblib.load(os.path.join(RES, "best_model.joblib"))
    meta = json.load(open(os.path.join(RES, "surrogate_meta.json")))
    data = pd.read_csv(os.path.join(HERE, "data", "dataset.csv"))

    rt = np.round(np.arange(2.0, 12.0 + 1e-9, 0.1), 1)
    bt = np.round(np.arange(4.0, 12.0 + 1e-9, 0.1), 1)
    rh = np.round(np.arange(5.0, 40.0 + 1e-9, 0.1), 1)
    R, B, H = np.meshgrid(rt, bt, rh, indexing="ij")
    X = np.column_stack([R.ravel(), B.ravel(), H.ravel()])
    print(f"Evaluating {meta['best_model']} surrogate on {len(X):,} designs (0.1 mm grid) ...")
    mu = np.empty(len(X))
    for i in range(0, len(X), 200_000):
        mu[i:i + 200_000] = model.predict(X[i:i + 200_000])
    m = mass_g(X[:, 0], X[:, 1], X[:, 2])

    ok = mu >= thr
    print(f"target {a.target:g} Hz, margin {a.margin*100:g}% -> required predicted mode 1 >= {thr:.1f} Hz")
    print(f"feasible designs on grid: {ok.sum():,} of {len(X):,} ({100*ok.mean():.1f}%)")
    if not ok.any():
        print("No feasible design inside the training range.")
        sys.exit(1)
    idx = np.where(ok)[0][np.argsort(m[ok])]
    best = idx[0]
    x = X[best]

    # uncertainty (GP only): predictive std at the optimum
    sd = None
    try:
        _, s = model.predict(x.reshape(1, -1), return_std=True)
        sd = float(s[0])
    except Exception:
        pass

    # sanity: best design already in the dataset that meets the same requirement
    d_ok = data[data.f1_hz >= thr].sort_values("mass_g")
    print("\nOPTIMUM (surrogate):")
    print(f"  rib_t = {x[0]:.1f} mm, base_t = {x[1]:.1f} mm, rib_h = {x[2]:.1f} mm above base")
    print(f"  bracket mass = {m[best]:.1f} g | predicted mode 1 = {mu[best]:.1f} Hz"
          + (f" (surrogate 1-sigma = {sd:.2f} Hz)" if sd is not None else ""))
    if len(d_ok):
        r0 = d_ok.iloc[0]
        print(f"  lightest of the 256 FEA runs meeting it: {r0.mass_g:.1f} g (id {int(r0.id)}, f1 = {r0.f1_hz:.1f} Hz)"
              f" -> optimizer saves {r0.mass_g - m[best]:.1f} g ({100*(r0.mass_g - m[best])/r0.mass_g:.1f}%)")
    stiffest = data.sort_values("f1_hz").iloc[-1]
    print(f"  for reference, stiffest FEA run: {stiffest.mass_g:.1f} g at {stiffest.f1_hz:.1f} Hz")
    near = [i for i in idx[:2000] if np.abs(X[i] - x).max() > 0.5][:0]   # (kept simple: no alternates)

    out = dict(target_hz=a.target, margin=a.margin, required_pred_hz=thr, model=meta["best_model"],
               rib_t=float(x[0]), base_t=float(x[1]), rib_h=float(x[2]), mass_g=float(m[best]),
               pred_f1_hz=float(mu[best]), pred_sigma_hz=sd, accessory_kg=meta["accessory_kg"])
    json.dump(out, open(os.path.join(RES, "optimum.json"), "w"), indent=2)

    # trade-off curve: lightest feasible mass vs required mode 1
    thrs = np.arange(100, 301, 5.0)
    rows = []
    for t in thrs:
        k = mu >= t
        rows.append((t, m[k].min() if k.any() else np.nan))
    cur = pd.DataFrame(rows, columns=["required_f1_hz", "lightest_mass_g"])
    cur.to_csv(os.path.join(RES, "mass_vs_frequency.csv"), index=False)

    # plot
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.scatter(data.f1_hz, data.mass_g, s=12, color="#898781", alpha=0.5, edgecolor="none",
               label="256 FEA runs (training data)")
    ax.plot(cur.required_f1_hz, cur.lightest_mass_g, color="#2a78d6", lw=2,
            label="Lightest feasible bracket (surrogate)")
    ax.axvline(a.target, color="#c3c2b7", lw=1, ls="--")
    ax.scatter([mu[best]], [m[best]], s=70, marker="D", color="#eb6834", edgecolor="#fcfcfb", linewidth=1.2, zorder=5,
               label=f"Optimum: {m[best]:.0f} g at {mu[best]:.0f} Hz")
    ax.annotate(f"{a.target:g} Hz target\n(2nd order, 6,000 RPM)", xy=(a.target, ax.get_ylim()[0]),
                xytext=(a.target + 3, ax.get_ylim()[0] + 8), fontsize=8.5, color=INK2)
    ax.set_xlabel("Mode 1 with 0.5 kg accessory (Hz)", color=INK2)
    ax.set_ylabel("Bracket mass (g)", color=INK2)
    ax.set_title("Mass needed to reach a given first-mode frequency", loc="left", fontsize=10.5, color=INK)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "mass_vs_frequency.png"), dpi=150)
    print("\nWrote results/optimum.json, mass_vs_frequency.csv, mass_vs_frequency.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERR:", repr(e))
        raise
