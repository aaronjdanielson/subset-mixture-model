#!/usr/bin/env bash
# =============================================================================
#  run_all.sh — master, manifest-first reproduction script for the SMM paper.
#
#  Every table/figure/number is generated into results_manifest/ from ONE
#  interpreter, and the consistency gate (final stage) fails the build if prose,
#  captions, and source data disagree. Single interpreter: the ARM env now has
#  torch AND lightgbm/ngboost/catboost/mapie. OMP is pinned to 1 thread to avoid
#  the torch+libomp segfault/deadlock (see experiments/ompfix.py).
#
#  Usage:
#     experiments/run_all.sh                 # full pipeline (ends at the gate)
#     experiments/run_all.sh main            # one stage
#     PY=/path/to/python experiments/run_all.sh
#
#  Stages: preflight data main multiseed mechanism ablations continuous
#          synthetic uncertainty figures tables check
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-/Users/aarondanielson/miniconda3/bin/python}"
STAGE="${1:-all}"

mkdir -p results/tables results/figures results_manifest

hr() { printf '\n\033[1m==== %s ====\033[0m\n' "$*"; }
run() { echo "+ $*"; "$@"; }
opt() { [ -f "$1" ] && run "$PY" "$@" || echo "  (skip: $1 not present)"; }

preflight() {
  hr "preflight"
  [ -x "$PY" ] || { echo "ERROR: PY=$PY not executable"; exit 1; }
  "$PY" - <<'PYCHECK'
import importlib, sys
need = ["torch","numpy","pandas","scipy","sklearn","matplotlib",
        "lightgbm","ngboost","catboost","smm"]
miss = [m for m in need if importlib.util.find_spec(m) is None]
print("  python", sys.version.split()[0], "| smm:", importlib.util.find_spec("smm") is not None)
print("  MISSING:", miss) if miss else print("  all core deps present")
sys.exit(1 if miss else 0)
PYCHECK
}

stage_data()       { hr "1. datasets";                run "$PY" experiments/download_data.py; }
stage_main()       { hr "2. main benchmark + weights"; run "$PY" experiments/run_experiments.py; }
stage_multiseed()  { hr "3. multi-seed (9 methods)";   run "$PY" experiments/run_multiseed.py; }
stage_mechanism()  { hr "4. mechanism baselines";      run "$PY" experiments/mechanism_baselines.py; }
stage_ablations() {
  hr "5. ablations (order-k / prior / cell-model / prior-sensitivity)"
  run "$PY" experiments/ablation_kway.py
  run "$PY" experiments/ablation_alpha.py
  run "$PY" experiments/shrinkage_ablation.py
  run "$PY" experiments/prior_sensitivity.py
}
stage_continuous() { hr "6. continuous-feature ablation"; opt experiments/continuous_ablation.py; }
stage_synthetic()  { hr "7. synthetic recovery";          run "$PY" experiments/synthetic_recovery.py; }
stage_uncertainty(){ hr "8. uncertainty decomposition + strata"; run "$PY" experiments/uncertainty_analysis.py; }
stage_figures()    { hr "9. figures (from manifest)";     run "$PY" experiments/generate_figures.py; }
stage_tables()     { hr "10. LaTeX tables (from manifest)"; run "$PY" experiments/make_tables.py; }
stage_check()      { hr "11. consistency gate (BLOCKING)"; run "$PY" experiments/check_consistency.py; }

stage_all() {
  preflight
  stage_data; stage_main; stage_multiseed; stage_mechanism
  stage_ablations; stage_continuous; stage_synthetic; stage_uncertainty
  stage_figures; stage_tables
  stage_check
}

case "$STAGE" in
  preflight) preflight ;;    data) stage_data ;;         main) stage_main ;;
  multiseed) stage_multiseed ;; mechanism) stage_mechanism ;;
  ablations) stage_ablations ;; continuous) stage_continuous ;;
  synthetic) stage_synthetic ;; uncertainty) stage_uncertainty ;;
  figures) stage_figures ;; tables) stage_tables ;; check) stage_check ;;
  all) stage_all ;;
  *) echo "usage: $0 [preflight|data|main|multiseed|mechanism|ablations|continuous|synthetic|uncertainty|figures|tables|check|all]"; exit 1 ;;
esac

hr "done (stage=$STAGE)"
