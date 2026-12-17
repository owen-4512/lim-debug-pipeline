#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=12:00:00
# Summary of one run configuration: merges the 240 task results, runs the notebook's tests,
# multiplicity adjustment (debug), comparisons.tsv and the figure cells. Array index = position in CONFIG_IDS.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
lim_cpu_env
lim_check_code
read -r -a ids <<< "${CONFIG_IDS:?}"
lim_config "${ids[${SLURM_ARRAY_TASK_ID:?}]}"
done=$(find "$OUT/tasks" -maxdepth 1 -name 'DONE_*' | wc -l)
[[ $done -eq $N_TASKS ]] || { echo "$NAME: $done of $N_TASKS tasks done" >&2; exit 1; }
python "$PKG/run_notebook.py" "${RUN_ARGS[@]}" --mode summary
test -e "$OUT/SUMMARY_DONE"
