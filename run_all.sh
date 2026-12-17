#!/usr/bin/env bash
# One driver for every stage.  Usage:  bash run_all.sh [quick|full]
#   quick (default, ~15-25 min): verifications, one bracket solve, surrogate training and optimization from the
#                                committed datasets, and the FEA confirmation of the optimum.
#   full  (several hours):       quick + mesh convergence, corner screen, and BOTH 256-run sweeps regenerated.
# All output is also written to logs/run_all_<mode>.log. The script stops at the first failing stage.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODE="${1:-quick}"
case "$MODE" in quick|full) ;; *) echo "ERR: mode must be quick or full"; exit 2;; esac
command -v ccx >/dev/null || { echo "ERR: CalculiX (ccx) not found. Install: sudo apt install calculix-ccx"; exit 1; }
mkdir -p logs
LOG="logs/run_all_${MODE}.log"; : > "$LOG"
export OMP_NUM_THREADS=1 CCX_NPROC_EQUATION_SOLVER=1
stage() { echo; echo "=================== $1 ===================" | tee -a "$LOG"; }
run() { local dir="$1"; shift; echo "\$ (cd $dir && $*)" | tee -a "$LOG"; ( cd "$dir" && "$@" ) 2>&1 | tee -a "$LOG"; }

stage "M1  cantilever vs Euler-Bernoulli (hex mesh)";            run m1 python3 verify_cantilever.py
stage "M2  free-free beam vs analytic";                          run m2 python3 verify_free_free.py
stage "M2  published benchmark";                                 run m2 python3 benchmark_published.py
stage "M3  cantilever vs Euler-Bernoulli (tet mesh, same mesher as the bracket)"; run m3 python3 verify_tet_cantilever.py
stage "M3  one bracket solve (6, 8, 22 mm; h = 3 mm)";            run m3 python3 run_bracket.py 6 8 22 3
stage "M6  lumped-mass check against tip-mass cantilever";       run m6 python3 verify_tip_mass.py

if [ "$MODE" = full ]; then
  stage "M3  mesh convergence";                                  run m3 python3 convergence_bracket.py
  stage "M3  corner screen";                                     run m3 python3 corner_screen.py
  stage "M4  data factory (bare bracket, 256 runs)";             run m4 python3 data_factory.py --workers 3
  stage "M4  dataset plots";                                     run m4 python3 plot_dataset.py
  stage "M6  data factory (with accessory, 256 runs)";           run m6 python3 data_factory.py --workers 3
fi

stage "M5  surrogates, bare bracket";                            run m5 python3 train_surrogates.py
stage "M6  surrogates, with 0.5 kg accessory";                   run m6 python3 train_surrogates.py
stage "M6  lightest bracket above target (surrogate)";           run m6 python3 optimize.py --target 200 --margin 0.02
stage "M6  confirm the optimum with one real FEA run";
OPT=$(python3 -c "import json;d=json.load(open('m6/results/optimum.json'));print(d['rib_t'],d['base_t'],d['rib_h'])")
run m6 python3 run_bracket_acc.py $OPT 3 --mass 0.5 --work work_confirm
stage "done ($MODE)"
echo "Logs: $LOG"
