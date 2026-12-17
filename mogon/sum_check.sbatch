#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
# Refits with summed surprisal (make_sum_check_inputs.py): target-side cases, pooled and per language pair.
# Array element e runs tasks e, e + SUM_JOBS, ... of the list below. Finished tasks are skipped.
set -uo pipefail
source "${PKG:?}/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
source "$PKG/mogon/sum_check_common.sh"
lim_cpu_env || exit 1
lim_check_code || exit 1
ja_check_code || exit 1
sum_check_code || exit 1
failed=0
for ((i = ${SLURM_ARRAY_TASK_ID:?}; i < SUM_TOTAL; i += ${SUM_JOBS:?})); do
    sum_task "$i"
    marker=$SUM_OUT/tasks/DONE_$(printf %03d "$SUM_CV")
    if [[ -e $marker ]]; then echo "ALREADY DONE $SUM_NAME task $SUM_CV"; continue; fi
    echo "RUN $SUM_NAME task $SUM_CV"
    if python "$PKG/run_notebook.py" --notebook "$PKG/notebooks/result-analysis.debug.ipynb" --mode cv --task "$SUM_CV" \
        --features "$SUMC/features/$SUM_COND" --reference "$SUMC/reference/$SUM_NAME" --sample paired \
        --translog "$TRANSLOG" --out "$SUM_OUT"; then
        mkdir -p "$SUM_OUT/tasks" && touch "$marker"
    else
        echo "FAILED $SUM_NAME task $SUM_CV" >&2; failed=$((failed + 1))
    fi
done
[[ $failed -eq 0 ]] || { echo "$failed tasks failed" >&2; exit 1; }
echo "ALL TASKS DONE"
