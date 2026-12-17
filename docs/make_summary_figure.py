#!/usr/bin/env python3
"""One-glance summary figure for the README: docs/img/summary.png.
Reads only files committed in the repo (run from the repo root):  python3 docs/make_summary_figure.py
Verification errors are the finest-mesh results printed by the M1-M3 and M6 check scripts (see README table)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY, INK = "#2a6fdb", "#e8833a", "#9aa3ad", "#333333"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

fig, ax = plt.subplots(2, 2, figsize=(11.6, 7.2))

# 1. verification
checks = [("Cantilever (hex)", 0.27), ("Cantilever (tet, bracket mesher)", 0.24), ("Free-free beam", 1.18),
          ("Published benchmark vs paper FEM", 0.04), ("Tip-mass (accessory method)", 0.49)]
a = ax[0, 0]
a.barh([c[0] for c in checks][::-1], [c[1] for c in checks][::-1], color=BLUE, height=0.55)
a.axvline(2.0, color=ORANGE, lw=1.5, ls="--"); a.text(1.95, 4.45, "pass limit 2 %", color=ORANGE, ha="right", va="center")
for i, (_, v) in enumerate(checks[::-1]):
    a.text(v + 0.04, i, f"{v:.2f} %", va="center", color=INK)
a.set_xlim(0, 2.3); a.set_xlabel("error vs known answer (%)")
a.set_title("1. Check the solver first: all 5 checks pass", loc="left", fontweight="bold")

# 2. design space
d = pd.read_csv("m6/data/dataset.csv"); opt = json.load(open("m6/results/optimum.json"))
a = ax[0, 1]
ok = d.f1_hz >= 200
a.scatter(d.mass_g[~ok], d.f1_hz[~ok], s=12, color=GREY, label="fails 200 Hz")
a.scatter(d.mass_g[ok], d.f1_hz[ok], s=12, color=BLUE, label="meets 200 Hz")
a.axhline(200, color=ORANGE, lw=1.5, ls="--")
a.scatter([opt["mass_g"]], [204.44], marker="*", s=220, color=ORANGE, edgecolor=INK, zorder=5, label="optimum (FEA 204.4 Hz)")
a.set_xlabel("bracket mass (g)"); a.set_ylabel("1st natural frequency (Hz)")
a.legend(frameon=False, loc="lower right")
a.set_title("2. 256 simulated designs (0.5 kg accessory)", loc="left", fontweight="bold")

# 3. surrogate accuracy
m = pd.read_csv("m6/results/metrics_table.csv")
a = ax[1, 0]
cols = [BLUE if "Gaussian" in n else GREY for n in m.model]
a.bar(m.model, m.MAPE_pct, color=cols, width=0.55)
for i, v in enumerate(m.MAPE_pct):
    a.text(i, v * 1.15, f"{v:.2f} %", ha="center", color=INK)
a.set_yscale("log"); a.set_ylim(0.03, 8); a.set_ylabel("mean error on unseen designs (%, log)")
a.set_title("3. Fast predictor: ~0.2 ms instead of ~1 min per design", loc="left", fontweight="bold")

# 4. material sensitivity
s = pd.read_csv("m6/results/material_sensitivity.csv")
s = s[s.case.str.startswith(("baseline", "E =", "worst"))]
a = ax[1, 1]
labels = [c.replace(" (used in all runs)", "").replace("worst low: ", "worst: ").replace("worst high: ", "best: ") for c in s.case]
y = list(range(len(s)))[::-1]
a.scatter(s.f1_hz, y, s=40, color=BLUE, zorder=3)
for yi, v in zip(y, s.f1_hz):
    a.text(v + 0.8, yi, f"{v:.1f}", va="center", color=INK)
a.set_yticks(y); a.set_yticklabels(labels)
a.axvline(200, color=ORANGE, lw=1.5, ls="--"); a.text(199.6, len(s) - 0.4, "200 Hz target", color=ORANGE, ha="right")
a.set_xlim(190, 222); a.set_ylim(-0.6, len(s) - 0.2); a.set_xlabel("optimum design, 1st frequency (Hz)")
a.set_title("4. Optimum passes at every material value tried", loc="left", fontweight="bold")

fig.suptitle("Accessory bracket: verify → simulate 256 designs → learn → optimise → confirm with FEA",
             fontsize=12, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("docs/img/summary.png", dpi=130, facecolor="white")
# also each panel on its own (used by the GitHub Pages walkthrough)
fig.canvas.draw()
r = fig.canvas.get_renderer()
for a, name in zip(ax.flat, ["verification", "designs", "predictor", "material"]):
    bb = a.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted()).expanded(1.03, 1.05)
    fig.savefig(f"docs/img/panel_{name}.png", dpi=130, facecolor="white", bbox_inches=bb)
print("wrote docs/img/summary.png and 4 panel images")
