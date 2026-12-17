# Accessory bracket: CAD → mesh → FEA → ML surrogate → optimised design

**The question:** what is the lightest cast-aluminium bracket that holds an engine accessory without resonating?
A 4-cylinder engine shakes hardest at 200 Hz at 6000 rpm, so the bracket's first natural frequency must stay above 200 Hz.

**The answer:** a 351 g bracket at **204.4 Hz**. A fast ML predictor found it among 2.9 million candidates, and a full FEA run then confirmed it.

<p align="center">
  <img src="docs/img/optimum_mode1.gif" width="560" alt="Animated first vibration mode of the optimised bracket with its accessory, 204.4 Hz">
</p>

> **Verified, not validated.** Every number comes from simulation that was first checked against textbook and published answers. Nothing was physically tested. [Limitations](#limitations-read-before-using-any-number-here)

📄 **Visual walkthrough:** [open the one-page explainer](https://forgottenl5.github.io/accessory-bracket-modal-pipeline/) (GitHub Pages)

## How it works, in 6 steps

```mermaid
flowchart LR
    A["1 · Check the solver<br/>beams with known answers<br/>5/5 within 2 %"] --> B["2 · Build the bracket in code<br/>3 sizes vary<br/>build123d → Gmsh → CalculiX"]
    B --> C["3 · Simulate 256 designs<br/>Sobol sampling<br/>~1 min each"]
    C --> D["4 · Train a fast predictor<br/>Gaussian process<br/>0.08 % error, 0.2 ms"]
    D --> E["5 · Search 2.9 M designs<br/>lightest one ≥ 204 Hz"]
    E --> F["6 · Confirm with real FEA<br/>204.4 Hz ✔"]
```

| The part | What it does at 204 Hz |
|---|---|
| <img src="docs/img/bracket_geometry.png" width="360" alt="Bracket geometry with fixed bolt bores and schematic accessory"> | <img src="docs/img/optimum_mode1.png" width="360" alt="First mode shape of the optimum bracket"> |
| Base plate bolted at two holes (red). The accessory (orange, drawn schematically) is modelled as a 0.5 kg lumped mass on the vertical face. | The base plate bends and the face tips the accessory back and forth. Yellow parts move most and purple parts barely move. |

## Results at a glance

<p align="center"><img src="docs/img/summary.png" width="900" alt="Four-panel summary: verification errors, 256 designs mass vs frequency, surrogate accuracy, material sensitivity"></p>

---

<details>
<summary><b>Full details: numbers, verification tables, method, limitations, citations</b> (click to expand)</summary>

## Result in one paragraph

With a generic 0.5 kg accessory lumped at the mounting face, 256 Sobol-sampled designs span mode 1 from 53.5 to 299.6 Hz (72 of 256 meet ≥ 200 Hz).
A Gaussian-process surrogate predicts held-out designs with **0.085 % mean absolute error (0.095 Hz)**, against the same-mesh FEA, in about 0.3 ms instead of about 50 s per solve.
The lightest design the surrogate finds that clears 200 Hz with a 2 % margin is **rib 2.6 mm, base 9.4 mm, rib height 39.5 mm, 351.4 g**.
Re-solved with FEA it gives **204.4 Hz (h = 3 mm) and 204.2 Hz (h = 2 mm)**. That is 13.9 g (3.8 %) lighter than the lightest sampled design meeting the same 204 Hz requirement, and 5.2 g (1.5 %) lighter than the lightest sampled design that clears 200 Hz with no margin (356.6 g, 201.2 Hz). The gain over brute-force sampling is modest; the value is in reaching the optimum without running more FEA.

## Pipeline

| Stage | Folder | What it does |
|---|---|---|
| M1 | `m1/` | Cantilever beam in CalculiX vs Euler–Bernoulli analytic frequency |
| M2 | `m2/` | Free-free beam vs analytic; reproduction of a published experimental benchmark |
| M3 | `m3/` | Parametric bracket: build123d → STEP → Gmsh C3D10 → CalculiX → parsed `.dat`; tet-mesh cantilever check; mesh convergence |
| M4 | `m4/` | Data factory: 256 Sobol designs, resumable, multiprocessing, failures logged |
| M5 | `m5/` | Surrogates (quadratic, Gaussian process, XGBoost) on the bare bracket |
| M6 | `m6/` | Lumped accessory (rigid-body tie), tip-mass verification, surrogates, optimization, FEA confirmation, material sensitivity |

Parameters: `rib_t` 2–12 mm, `base_t` 4–12 mm, `rib_h` 5–40 mm (rib height above the base plate). Units: mm, N, tonne, s.
Fixed geometry: 120 × 80 mm base, 8 mm × 60 mm vertical face, two Ø10 bolt holes. Outputs per run: 1st natural frequency (Hz) and mass (g).

## Verification

Matching an analytic or published result is **verification** (the solver and setup solve the equations correctly). It is not **validation** (the model represents a physical part).

| Check | Reference | Result |
|---|---|---|
| Cantilever 200×10×5 mm, C3D20R hex, mode 1 | Euler–Bernoulli, βL = 1.8751 [1]: 104.13 Hz | 104.41 Hz, **+0.27 %** (converges from +1.43 % at the coarsest mesh) |
| Free-free beam, bending modes 1–3 (6 rigid-body modes found and excluded) | Euler–Bernoulli, βL = 4.7300 / 7.8532 / 10.9956 [1] | −0.22 / −0.61 / **−1.18 %** (worst) |
| Published benchmark: 400×40×10 mm steel beam, free-free, modes 1–5 | Krejčí & Beneš [2] FEM and analytic values | vs paper FEM ≤ 0.04 %; vs paper analytic ≤ 2.34 % (modes 1–3 ≤ 0.94 %); vs paper **measured** −2.8 to −3.8 % (reported, not a pass criterion: the paper's own FEM differs from its measurements by a similar amount). ν not stated in the paper; 0.30 assumed |
| Cantilever, Gmsh C3D10 tets (same mesher as the bracket) | Euler–Bernoulli 104.13 Hz | **+0.24 %** at h = 2 mm. Negative control: without the Gmsh→CalculiX mid-node reorder, ccx rejects every element (nonpositive Jacobian) |
| Tip-mass cantilever (tests the lumped-mass path) | Rayleigh estimate | within 0.5 % (worst 0.49 % at h = 2 mm). The rotary-inertia path is only weakly exercised (≈0.17 % effect) |
| Mesh convergence, bracket | h = 3 mm → 2 mm → finer | mode 1 is 0.1–0.7 % high at h = 3 mm relative to finer meshes. **This is the accuracy floor for every surrogate error quoted below** |
| Mass | closed form `mass_g = (38400 + 8802.9·base_t + 102·rib_t·rib_h)·2.67e-3` | matches CAD mass to 0.000 % |

## Surrogate results (held-out designs, 10 repeated 80/20 splits)

Bare bracket (256 runs, mode 1 205.0–857.7 Hz):

| Model | MAE (Hz) | MAPE (%) |
|---|---|---|
| Gaussian process (Matérn ARD) | 0.26 | 0.066 |
| Quadratic polynomial | 5.66 | 1.318 |
| XGBoost | 9.58 | 2.017 |

With 0.5 kg accessory (256 runs, mode 1 53.5–299.6 Hz):

| Model | MAE (Hz) | MAPE (%) | P95 (%) | worst single (%) |
|---|---|---|---|---|
| Gaussian process | 0.095 | 0.085 | 0.357 | 2.199 |
| Quadratic polynomial | 2.213 | 1.701 | 5.506 | 13.822 |
| XGBoost | 4.517 | 3.040 | 7.755 | 16.558 |

Corner stress test (the 8 corners of the design box, where interpolation is hardest): GP error ≤ 2.33 % at all eight; quadratic up to 17.5 %; XGBoost up to 29.9 %.
XGBoost does worst because 256 points in 3-D is too little data for trees and the response is smooth, which suits a GP.
These errors are relative to the **h = 3 mm FEA**, not to real physics (see mesh floor above).

## Optimization and confirmation

Lightest bracket with surrogate-predicted mode 1 ≥ 204 Hz (200 Hz target + 2 % margin), searched exhaustively on a 0.1 mm grid (2.9 M designs) inside the training box:

| Quantity | Value |
|---|---|
| rib_t / base_t / rib_h | 2.6 / 9.4 / 39.5 mm |
| mass | 351.4 g |
| surrogate prediction | 204.05 Hz (σ ≈ 0.10 Hz) |
| FEA, h = 3 mm | 204.44 Hz |
| FEA, h = 2 mm | 204.24 Hz |

`rib_h` sits at the upper box edge (40 mm): the design box, not the physics, limits this optimum.

### Why 200 Hz
A 4-cylinder engine's dominant excitation is 2nd order: 2 × 6000 rpm / 60 = 200 Hz at 6000 rpm. The requirement is set from that.

### Material sensitivity
The optimum re-solved with E and density varied across quoted ranges (baseline E = 71 GPa, ρ = 2.67 g/cm³ → 204.44 Hz):

| Case | Mode 1 (Hz) | Change |
|---|---|---|
| E = 70 GPa | 203.00 | −0.7 % |
| E = 72.4 GPa | 206.45 | +1.0 % |
| E = 75 GPa | 210.12 | +2.8 % |
| E = 80 GPa | 217.01 | +6.2 % |
| ρ = 2.65 / 2.71 g/cm³ | 204.52 / 204.29 | +0.04 / −0.07 % |
| worst low (E 70, ρ 2.71) | 202.85 | −0.8 % |

The design clears 200 Hz across the whole range tested. Mode 1 scales roughly with √E, so material uncertainty matters far more than density.

## What this demonstrates

| Skill | Where |
|---|---|
| Solver verification against closed-form and published results | M1–M3, M6 |
| Parametric CAD and automated meshing with failure guards (min scaled Jacobian, curvature refinement) | M3 |
| Mesh-convergence discipline and stating the error floor | M3, this README |
| Modal analysis with a payload (rigid-body tie, lumped mass and inertia) | M6 |
| Design of experiments (scrambled Sobol) and resumable, failure-logged batch runs | M4 |
| Surrogate modeling with honest held-out and corner testing | M5, M6 |
| Optimization with an independent FEA check, and material sensitivity | M6 |

## Limitations, full list

- Linear modal analysis only.
- Idealized boundary conditions: bolt-hole surfaces fully fixed in all DOF. Real joints are compliant; this overstates stiffness.
- No damping, casting porosity, residual stress or temperature effects.
- Single geometry family; the surrogate is valid only inside the training ranges (rib_t 2–12, base_t 4–12, rib_h 5–40 mm, 0.5 kg accessory). Do not extrapolate.
- **The 0.5 kg accessory is an assumption, not a measured or datasheet value.** Mode 1 depends strongly on it (corner range at 0.5 kg: 40–314 Hz; at 5 kg: 13–106 Hz). Its inertia is modeled as six point masses; it is a stand-in, not a real alternator or compressor.
- Training data is simulated. Surrogate error is measured against the same FEA model, not against test data.
- Material values are starting values; see Citations. Not validated against physical test data.

</details>

## Limitations (read before using any number here)
Linear modal analysis only · bolt holes idealised as fully fixed · no damping, porosity or temperature · one geometry family · predictor valid only inside the training ranges · **the 0.5 kg accessory is an assumed value** · simulated data, not validated against physical tests. Full list in the details above.

## Reproduce

```bash
sudo apt install -y calculix-ccx libglu1-mesa      # Ubuntu / WSL2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh quick     # ~20-30 min: verifications, surrogates from committed datasets, optimum + FEA confirmation
bash run_all.sh full      # several hours: also regenerates both 256-run sweeps and mesh convergence
```

Regenerate the visuals in `docs/img/`:
```bash
python3 docs/make_summary_figure.py
# mode-shape images: add "*NODE FILE" / "U" before "*END STEP" in the optimum's .inp, run ccx on it, then
python3 docs/render_mode_shape.py JOB.inp JOB.frd docs/img/optimum --mode 1
```

Each stage is a headless script that logs to the terminal; `run_all.sh` writes `logs/`.
The sweeps use 3 workers (about 1.6 GB RAM per solve). Trained model files are not committed; they are regenerated by the training scripts.

## Citations

Items marked **TO VERIFY** are still being checked against primary sources. Until they are closed, treat those values as provisional (the material-sensitivity check above shows how much E matters).

1. Euler–Bernoulli beam eigenvalue constants (βL). Currently sourced in the code from secondary papers (arXiv:2508.15343; arXiv:2010.04037, Table 11). **TO VERIFY**: replace with a primary textbook (e.g. Blevins, *Formulas for Natural Frequency and Mode Shape*) with page/table.
2. Krejčí, J. & Beneš, P. (2020). A comparison of two modal analysis methods: an impact hammer versus laser vibrometry. *Acta Polytechnica* 60(5), 420–427. https://doi.org/10.14311/AP.2020.60.0420 (Tables 2 and 3). **TO VERIFY**: check the values used in `m2/benchmark_published.py` against the PDF tables.
3. Material: cast aluminum A356-T6, E ≈ 71 GPa, ν ≈ 0.33, ρ ≈ 2.67 g/cm³. **TO VERIFY** against a primary source (ASM Handbook Vol. 2, Aluminum Association data, MMPDS, or a foundry datasheet). Secondary web sources quote E from 70 to 80 GPa; see Material sensitivity.
4. Geuzaine, C. & Remacle, J.-F., Gmsh: a 3-D finite element mesh generator with built-in pre- and post-processing facilities, *Int. J. Numer. Meth. Engng* 79(11), 2009. **TO VERIFY** details.
5. Dhondt, G., CalculiX CrunchiX (ccx). **TO VERIFY** version and citation form (ccx 2.21 used).
6. build123d, scikit-learn, XGBoost, SciPy (`scipy.stats.qmc` Sobol).

## License
MIT. Contains no employer data or geometry; all geometry is generic and defined in `m3/pipeline.py`.
