#!/usr/bin/env bash
# Runs the whole experiment, one method after another, at original image resolution.
#   caffeinate -i ./overnight.sh 2>&1 | tee overnight.log
# Safe to stop and start again: finished steps are skipped, interrupted training / evaluation continues.
#
# Change the number of epochs per method like this:   EPOCHS_VPRED=8 EPOCHS_X0=15 ./overnight.sh
# Run only some methods:                               ONLY="dcp residual" ./overnight.sh
set -u
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1

EPOCHS_RESIDUAL=${EPOCHS_RESIDUAL:-15}
EPOCHS_X0=${EPOCHS_X0:-15}
EPOCHS_VPRED=${EPOCHS_VPRED:-15}
# the v-prediction variant is not part of the default run; add "vpred" to ONLY to include it
ONLY=${ONLY:-"dcp residual x0"}

want() { [[ " $ONLY " == *" $1 "* ]]; }
stamp() { echo; echo "######## $(date '+%H:%M:%S')  $*"; }
RESULTS=""

run_method() {   # name  script  epochs
  local name=$1 script=$2 epochs=$3
  want "$name" || return 0
  stamp "$name: training ($epochs epochs)"
  python3 "$script" train --epochs "$epochs" || { echo "!! $name training failed - moving on"; return 0; }
  stamp "$name: evaluating on the full test set"
  python3 "$script" eval || echo "!! $name evaluation failed - moving on"
}

if want dcp; then
  if [[ -f results_dcp_full/summary.csv ]]; then
    stamp "DCP already done, skipping"
  else
    stamp "DCP baseline"
    python3 dcp.py --hazy_dir RESIDE-6K/test/hazy --gt_dir RESIDE-6K/test/GT --out_dir results_dcp_full \
        --tune_patches 7 15 25 35 --lpips --n_vis 0
  fi
fi

run_method residual     ddpm_residual.py  "$EPOCHS_RESIDUAL"
run_method x0           ddpm_x0.py        "$EPOCHS_X0"
run_method vpred        ddpm_vpred.py     "$EPOCHS_VPRED"

stamp "comparison table"
runs=()
[[ -f results_dcp_full/summary.csv ]] && runs+=("DCP=results_dcp_full")
[[ -f results_residual/summary.csv ]] && runs+=("DDPM-residual=results_residual")
[[ -f results_x0/summary.csv ]] && runs+=("DDPM-x0=results_x0")
[[ -f results_vpred/summary.csv ]] && runs+=("DDPM-v-pred=results_vpred")
python3 compare_results.py --runs "${runs[@]}" --out comparison.csv

stamp "side-by-side strips (v-pred vs DCP, plus the other DDPMs)"
if [[ -d results_vpred/dehazed && -d results_dcp_full/dehazed ]]; then
  python3 make_strips.py --hazy_dir RESIDE-6K/test/hazy --gt_dir RESIDE-6K/test/GT \
      --a results_vpred --label_a "DDPM v-pred" --b results_dcp_full --label_b "DCP" \
      $( [[ -d results_residual/dehazed ]] && echo --extra "Residual=results_residual" ) \
      $( [[ -d results_x0/dehazed ]] && echo --extra "x0=results_x0" ) \
      --out showcase_full || echo "!! strips failed"
fi
stamp "ALL DONE"
