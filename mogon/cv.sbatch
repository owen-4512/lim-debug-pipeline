#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
# One CV task (result set x case x fold) of one run configuration.
# CONFIG_IDS lists config indices (mogon/common.sh); array index = position * 240 + task.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
lim_cpu_env
lim_check_code
read -r -a ids <<< "${CONFIG_IDS:?}"
index=${SLURM_ARRAY_TASK_ID:?}
lim_config "${ids[$((index / N_TASKS))]}"
task=$((index % N_TASKS))
marker=$OUT/tasks/DONE_$(printf %03d "$task")
if [[ $FEATURES == "$V11" ]]; then test -e "$V11/GATE_PASSED"; fi
if [[ -e $marker ]]; then echo "ALREADY DONE $NAME task $task"; exit 0; fi
echo "RUN $NAME task $task"
python "$PKG/run_notebook.py" "${RUN_ARGS[@]}" --mode cv --task "$task"
mkdir -p "$OUT/tasks"
touch "$marker"
