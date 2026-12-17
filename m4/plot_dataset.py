"""
Summarise data/dataset.csv and plot the trends: mode 1 vs each parameter and vs mass.
Usage: python3 plot_dataset.py
"""
import sys

import numpy as np
import pandas as pd

try:
    df = pd.read_csv("data/dataset.csv")
except FileNotFoundError:
    sys.exit("data/dataset.csv not found: run data_factory.py first")
try:
    nfail = len(pd.read_csv("data/failures.csv"))
except FileNotFoundError:
    nfail = 0
print(f"{len(df)} successful runs, {nfail} failed")
print(df[["rib_t", "base_t", "rib_h", "f1_hz", "mass_g", "seconds"]].describe().loc[["min", "mean", "max"]].round(2))
print("\nSpearman rank correlation with mode 1 (f1):")
for c in ["rib_t", "base_t", "rib_h", "mass_g"]:
    print(f"  {c:7s} {df[c].corr(df['f1_hz'], method='spearman'):+.2f}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 2, figsize=(9, 7))
for ax, c, lab in zip(axs.ravel(), ["rib_t", "base_t", "rib_h", "mass_g"],
                      ["rib thickness [mm]", "base thickness [mm]", "rib height above base [mm]", "mass [g]"]):
    sc = ax.scatter(df[c], df["f1_hz"], c=df["base_t"], cmap="viridis", s=18)
    ax.set_xlabel(lab); ax.set_ylabel("mode 1 [Hz]"); ax.grid(alpha=0.3)
fig.colorbar(sc, ax=axs, label="base thickness [mm]", shrink=0.8)
fig.suptitle(f"Bracket dataset: {len(df)} Sobol designs, CalculiX mode 1")
fig.savefig("dataset_trends.png", dpi=150, bbox_inches="tight")
print("Saved dataset_trends.png")
