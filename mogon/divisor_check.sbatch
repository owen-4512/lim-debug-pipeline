#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
# Refits with only the numerator or only the divisor of E11 (make_divisor_check_inputs.py): pooled target-side models.
# Array element e runs tasks e, e + DIV_JOBS, ... of the list below. Finished tasks are skipped.
set -uo pipefail
source "${PKG:?}/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
source "$PKG/mogon/divisor_check_common.sh"
lim_cpu_env || exit 1
lim_check_code || exit 1
ja_check_code || exit 1
divisor_check_code || exit 1
failed=0
for ((i = ${SLURM_ARRAY_TASK_ID:?}; i < DIV_TOTAL; i += ${DIV_JOBS:?})); do
    div_task "$i"
    marker=$DIV_OUT/tasks/DONE_$(printf %03d "$DIV_CV")
    if [[ -e $marker ]]; then echo "ALREADY DONE $DIV_NAME task $DIV_CV"; continue; fi
    echo "RUN $DIV_NAME task $DIV_CV"
    if python "$PKG/run_notebook.py" --notebook "$PKG/notebooks/result-analysis.debug.ipynb" --mode cv --task "$DIV_CV" \
        --features "$DIVC/features/$DIV_COND" --reference "$DIVC/reference/$DIV_NAME" --sample paired \
        --translog "$TRANSLOG" --out "$DIV_OUT"; then
        mkdir -p "$DIV_OUT/tasks" && touch "$marker"
    else
        echo "FAILED $DIV_NAME task $DIV_CV" >&2; failed=$((failed + 1))
    fi
done
[[ $failed -eq 0 ]] || { echo "$failed tasks failed" >&2; exit 1; }
echo "ALL TASKS DONE"
