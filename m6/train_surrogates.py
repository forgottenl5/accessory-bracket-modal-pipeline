#!/usr/bin/env python3
"""Milestone 6: surrogate models for bracket mode-1 frequency WITH the 0.5 kg lumped accessory.
(Same comparison as Milestone 5: quadratic vs Gaussian process vs XGBoost, tuned on training data only.)

Compares: quadratic polynomial (baseline), Gaussian process (Matern ARD), XGBoost.
Everything is tuned using TRAINING data only. Test designs are never seen in fitting/tuning.

Run:  python3 train_surrogates.py
Outputs (results/): metrics_table.csv, corner_test.csv, learning_curve.csv,
                    parity.png, learning_curve.png, corner_test.png,
                    surrogate_meta.json, best_model.joblib
"""
import json
import os
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "dataset.csv")
CORNERS = os.path.join(HERE, "data", "corner_acc.csv")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

FEATS = ["rib_t", "base_t", "rib_h"]
TARGET = "f1_hz"
RANGES = {"rib_t": (2.0, 12.0), "base_t": (4.0, 12.0), "rib_h": (5.0, 40.0)}
FEA_SECONDS = 65.0  # typical per-run FEA time from dataset (mean of `seconds` is printed below)
SEED = 0

# Colors: validated categorical slots 1-3 (light surface)
COL = {"Quadratic": "#2a78d6", "Gaussian process": "#eb6834", "XGBoost": "#1baf7a"}
MARK = {"Quadratic": "o", "Gaussian process": "s", "XGBoost": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


# ---------------------------------------------------------------- models
def make_quadratic():
    return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LinearRegression())


def make_gp():
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=[1.0] * 3, length_scale_bounds=(1e-2, 1e2), nu=2.5) \
        + WhiteKernel(1e-4, (1e-8, 1e-1))
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=5, random_state=SEED)
    return make_pipeline(StandardScaler(), gp)


XGB_GRID = [
    dict(max_depth=d, learning_rate=lr, n_estimators=n, min_child_weight=1, subsample=0.9)
    for d in (2, 3, 4) for lr in (0.05, 0.1) for n in (300, 800)
]


def make_xgb(p):
    return XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=1, random_state=SEED,
                        colsample_bytree=1.0, **p)


def tune_xgb(X, y):
    """Pick XGB params by 5-fold CV on the training set only (minimize MAE)."""
    kf = KFold(5, shuffle=True, random_state=SEED)
    best, best_mae = None, np.inf
    for p in XGB_GRID:
        errs = []
        for tr, va in kf.split(X):
            m = make_xgb(p).fit(X[tr], y[tr])
            errs.append(np.mean(np.abs(m.predict(X[va]) - y[va])))
        e = float(np.mean(errs))
        if e < best_mae:
            best, best_mae = p, e
    return best


def fit_all(X, y):
    """Fit all three models on (X, y). Returns dict name -> fitted model."""
    models = {"Quadratic": make_quadratic().fit(X, y),
              "Gaussian process": make_gp().fit(X, y)}
    p = tune_xgb(X, y)
    models["XGBoost"] = make_xgb(p).fit(X, y)
    models["XGBoost"]._chosen = p
    return models


def metrics(y, yp):
    err = yp - y
    pct = np.abs(err) / y * 100
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y - y.mean()) ** 2)
    return dict(MAE_hz=np.mean(np.abs(err)), MAPE_pct=pct.mean(), P95_pct=np.percentile(pct, 95),
                max_pct=pct.max(), R2=1 - ss_res / ss_tot)


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} rows from {DATA}")
    assert df[FEATS + [TARGET]].notna().all().all(), "NaN in dataset"
    for f in FEATS:
        lo, hi = RANGES[f]
        assert df[f].between(lo, hi).all(), f"{f} outside declared range"
    X, y = df[FEATS].to_numpy(float), df[TARGET].to_numpy(float)
    print(f"f1 range: {y.min():.1f} .. {y.max():.1f} Hz; mean FEA time {df.seconds.mean():.0f} s/run")

    # ---- mass closed form check (exact geometry, no ML needed)
    mass_cf = (38400 + 8802.9 * df.base_t + 102 * df.rib_t * df.rib_h) * 2.67e-3
    mass_err = (mass_cf - df.mass_g) / df.mass_g * 100
    print(f"Mass closed form vs FEA-reported mass: mean {mass_err.mean():+.3f}%, max |err| {mass_err.abs().max():.3f}%")

    # ---- repeated 80/20 held-out splits
    ss = ShuffleSplit(n_splits=10, test_size=0.2, random_state=SEED)
    rows, pooled = [], {k: [] for k in COL}
    pooled_y, chosen = [], []
    for i, (tr, te) in enumerate(ss.split(X)):
        t0 = time.time()
        models = fit_all(X[tr], y[tr])
        chosen.append(models["XGBoost"]._chosen)
        pooled_y.append(y[te])
        for name, m in models.items():
            yp = m.predict(X[te])
            pooled[name].append(yp)
            rows.append(dict(split=i, model=name, **metrics(y[te], yp)))
        print(f"  split {i}: " + "  ".join(f"{r['model']} MAE={r['MAE_hz']:.2f}"
              for r in rows[-3:]) + f"   ({time.time()-t0:.0f}s)")
    res = pd.DataFrame(rows)
    summ = res.groupby("model").agg(
        MAE_hz=("MAE_hz", "mean"), MAE_sd=("MAE_hz", "std"), MAPE_pct=("MAPE_pct", "mean"),
        P95_pct=("P95_pct", "mean"), worst_pct=("max_pct", "max"), R2=("R2", "mean")).round(4)
    summ = summ.loc[["Quadratic", "Gaussian process", "XGBoost"]]
    summ.to_csv(os.path.join(OUT, "metrics_table.csv"))
    print("\nHeld-out metrics, mean over 10 random 80/20 splits (205 train / 51 test):")
    print(summ.to_string())

    # ---- learning curve (fixed test sets = same 10 splits, subsample train)
    lc_rows = []
    rng = np.random.default_rng(SEED)
    for n in (32, 64, 128, 205):
        for i, (tr, te) in enumerate(ss.split(X)):
            if i >= 5:
                break
            sub = rng.choice(tr, size=n, replace=False) if n < len(tr) else tr
            models = fit_all(X[sub], y[sub])
            for name, m in models.items():
                lc_rows.append(dict(n_train=n, split=i, model=name,
                                    MAE_hz=np.mean(np.abs(m.predict(X[te]) - y[te]))))
    lc = pd.DataFrame(lc_rows).groupby(["n_train", "model"]).MAE_hz.mean().unstack()[list(COL)].round(3)
    lc.to_csv(os.path.join(OUT, "learning_curve.csv"))
    print("\nLearning curve (mean held-out MAE, Hz):")
    print(lc.to_string())

    # ---- final fit on all data
    print("\nFitting final models on all 256 designs ...")
    final = fit_all(X, y)
    print("  XGBoost params chosen:", final["XGBoost"]._chosen)
    print("  GP kernel:", final["Gaussian process"][-1].kernel_)

    # ---- corner stress test (true FEA at the 8 box corners, h=3 mm, 0.5 kg accessory)
    cdf = pd.read_csv(CORNERS)
    cdf = cdf[cdf.f1_h3.notna()].copy()  # status may say SLOW at h=4, but h=3 value is valid
    Xc, yc = cdf[["rib_t", "base_t", "rib_h_above_base"]].to_numpy(float), cdf["f1_h3"].to_numpy(float)
    crow = cdf[["rib_t", "base_t", "rib_h_above_base"]].copy()
    crow["fea_hz"] = yc
    for name, m in final.items():
        crow[name + "_pct"] = (m.predict(Xc) - yc) / yc * 100
    crow.round(3).to_csv(os.path.join(OUT, "corner_test.csv"), index=False)
    print("\nCorner stress test (signed % error vs FEA; corners are extremes of the sampled box):")
    print(crow.round(2).to_string(index=False))

    # ---- latency
    lat = {}
    x1 = np.array([[6.0, 8.0, 22.0]])
    for name, m in final.items():
        t0 = time.perf_counter()
        for _ in range(200):
            m.predict(x1)
        lat[name] = (time.perf_counter() - t0) / 200 * 1000
    print("\nSingle-design prediction latency (ms): " + ", ".join(f"{k} {v:.2f}" for k, v in lat.items())
          + f"  vs FEA ~{df.seconds.mean():.0f} s")

    # ---- pick best on MAPE (tie -> simpler)
    best = summ.MAPE_pct.idxmin()
    print(f"\nBest by held-out MAPE: {best}")

    meta = dict(
        best_model=best, features=FEATS, target=TARGET, units=dict(rib_t="mm", base_t="mm", rib_h="mm above base top", f1="Hz"),
        valid_ranges=RANGES, n_train=len(df), mesh_h_mm=3.0, accessory_kg=0.5,
        accessory_note="generic lumped mass, CG 50 mm outboard of mounting face, rigid 25 mm-radius patch",
        heldout_mape_pct=float(summ.loc[best, "MAPE_pct"]), heldout_mae_hz=float(summ.loc[best, "MAE_hz"]),
        note="Trained on simulated CalculiX data only. Valid only inside valid_ranges. Not validated against physical test.")
    json.dump(meta, open(os.path.join(OUT, "surrogate_meta.json"), "w"), indent=2)
    joblib.dump(final[best], os.path.join(OUT, "best_model.joblib"))

    # ---------------------------------------------------------------- plots
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

    def style(ax):
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # parity: pooled held-out predictions, one panel per model (identical axes)
    yt = np.concatenate(pooled_y)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True, facecolor="#fcfcfb")
    lim = (yt.min() * 0.95, yt.max() * 1.03)
    for ax, name in zip(axs, COL):
        yp = np.concatenate(pooled[name])
        style(ax)
        ax.plot(lim, lim, color="#898781", lw=1, ls="--", label="perfect")
        ax.scatter(yt, yp, s=14, color=COL[name], marker=MARK[name], edgecolor="#fcfcfb", linewidth=0.5,
                   alpha=0.85, label=f"{name} (held-out)")
        mape = np.mean(np.abs(yp - yt) / yt) * 100
        ax.set_title(f"{name}: MAPE {mape:.2f}%", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("FEA mode 1 (Hz)")
        ax.legend(frameon=False, loc="upper left", fontsize=8.5)
        ax.set_xlim(lim); ax.set_ylim(lim)
    axs[0].set_ylabel("Surrogate prediction (Hz)")
    fig.suptitle("Held-out predictions, 10 random 80/20 splits (each point is a design not used in training)",
                 x=0.01, ha="left", fontsize=10.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "parity.png"), dpi=150)
    plt.close(fig)

    # learning curve
    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor="#fcfcfb")
    style(ax)
    for name in COL:
        ax.plot(lc.index, lc[name], color=COL[name], marker=MARK[name], ms=7, lw=2, label=name,
                markeredgecolor="#fcfcfb")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(list(lc.index)); ax.set_xticklabels(list(lc.index))
    ax.set_xlabel("Training designs"); ax.set_ylabel("Held-out MAE (Hz, log scale)")
    ax.set_title("Error vs training-set size", loc="left", fontsize=10.5)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "learning_curve.png"), dpi=150); plt.close(fig)

    # corner test
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="#fcfcfb")
    style(ax)
    xs = np.arange(len(crow)); w = 0.26
    for j, name in enumerate(COL):
        ax.bar(xs + (j - 1) * w, crow[name + "_pct"], width=w - 0.02, color=COL[name], label=name)
    ax.axhline(0, color="#c3c2b7", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"rib_t {r.rib_t:g}\nbase {r.base_t:g}\nrib_h {r.rib_h_above_base:g}"
                        for r in crow.itertuples()], fontsize=8)
    ax.set_ylabel("Surrogate error vs FEA (%)")
    ax.set_title("Corner stress test: extremes of the design box", loc="left", fontsize=10.5)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "corner_test.png"), dpi=150); plt.close(fig)
    print("\nWrote results to", OUT)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # print the real error first
        print("ERR:", repr(e))
        raise
