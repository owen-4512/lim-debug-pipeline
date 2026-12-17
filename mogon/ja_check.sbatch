#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
# Diagnostic refits (make_ja_check_inputs.py): the target-side cases of the pooled models only.
# Array element e runs tasks e, e + JA_JOBS, ... of the list below. Finished tasks are skipped.
set -uo pipefail
source "${PKG:?}/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
lim_cpu_env || exit 1
lim_check_code || exit 1
ja_check_code || exit 1
failed=0
for ((i = ${SLURM_ARRAY_TASK_ID:?}; i < JA_TOTAL; i += ${JA_JOBS:?})); do
    ja_task "$i"
    marker=$JA_OUT/tasks/DONE_$(printf %03d "$JA_CV")
    if [[ -e $marker ]]; then echo "ALREADY DONE $JA_NAME task $JA_CV"; continue; fi
    echo "RUN $JA_NAME task $JA_CV"
    if python "$PKG/run_notebook.py" --notebook "$PKG/notebooks/result-analysis.debug.ipynb" --mode cv --task "$JA_CV" \
        --features "$JA/features/$JA_COND" --reference "$JA/reference/$JA_NAME" --sample paired \
        --translog "$TRANSLOG" --out "$JA_OUT"; then
        mkdir -p "$JA_OUT/tasks" && touch "$marker"
    else
        echo "FAILED $JA_NAME task $JA_CV" >&2; failed=$((failed + 1))
    fi
done
[[ $failed -eq 0 ]] || { echo "$failed tasks failed" >&2; exit 1; }
echo "ALL TASKS DONE"
