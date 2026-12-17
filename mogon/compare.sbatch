#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
# DEBUG runs against AUTHOR and the 12-07 DEBUG runs (V10), then the acceptance check against the
# finished debug runs behind the report (DONE_RUNS).
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
lim_cpu_env
lim_check_code
args=()
for spec in "${PREV_RUNS[@]}"; do
    name=${spec%%=*}; rest=${spec#*=}
    if [[ -e ${rest%%:*}/SUMMARY_DONE ]]; then
        args+=(--run "$spec")
    else
        echo "skipping $name (no SUMMARY_DONE in ${rest%%:*})" >&2
    fi
done
for i in "${!CONFIGS[@]}"; do
    lim_config "$i"
    if [[ -e $OUT/SUMMARY_DONE ]]; then
        # E11 changed tgt_token_ids (subword positions) of zh/ja rows: match rows through V10's identities
        args+=(--run "$NAME=$OUT:$FEATURES" --row-keys "$NAME=$V10" --versus "$NAME=DEBUG-V10/${NAME#*/}")
    else
        echo "skipping $NAME (no SUMMARY_DONE)" >&2
    fi
done
python "$PKG/compare_runs.py" "${args[@]}" --translog "$TRANSLOG" --out "$RUNS/comparison"
for s in paired full; do python "$PKG/check_results.py" "$RUNS/DEBUG_$s" "$DONE_RUNS/DEBUG_$s"; done
touch "$RUNS/ACCEPTED"
