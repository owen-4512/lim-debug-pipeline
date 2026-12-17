#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
# Several CV tasks one after another in one job, for when the cluster's MaxJobCount leaves no room
# for the 480-task array. Each task runs the unchanged cv.sbatch in its own process, so the
# computation is the same. Array element e runs tasks e, e + PACKED_JOBS, e + 2 * PACKED_JOBS, ...
# A failed task does not stop the others; the job then ends with an error.
set -uo pipefail
: "${PKG:?}" "${PACKED_JOBS:?}" "${PACKED_TOTAL:?}"
failed=()
for ((t = ${SLURM_ARRAY_TASK_ID:?}; t < PACKED_TOTAL; t += PACKED_JOBS)); do
    SLURM_ARRAY_TASK_ID=$t bash "$PKG/mogon/cv.sbatch" || { failed+=("$t"); echo "FAILED array index $t" >&2; }
done
[[ ${#failed[@]} -eq 0 ]] || { echo "FAILED indices: ${failed[*]}" >&2; exit 1; }
echo "ALL TASKS DONE"
