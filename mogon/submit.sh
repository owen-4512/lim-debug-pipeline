#!/bin/bash
# The whole debug pipeline with Slurm dependencies:
#   extract (GPU, 3 grains) -> gate -> CV (2 x 240 tasks in 24 jobs) -> summary -> compare
# Safe to rerun: finished steps are skipped, jobs of this package still in the queue are not submitted twice.
#   bash mogon/submit.sh            PACKED_JOBS=12 bash mogon/submit.sh   (fewer, longer CV jobs)
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
test -s "$PKG/mogon/deps.env" || { echo "Run mogon/setup_env.sh first" >&2; exit 1; }
lim_check_code
lim_check_v10
for f in "$DONE_RUNS"/{V11/SHA256SUMS,DEBUG_paired/comparisons.tsv,DEBUG_full/comparisons.tsv}; do
    test -s "$f" || { echo "Missing reference of the acceptance checks: $f (set LIM_DONE_RUNS)" >&2; exit 1; }
done
[[ ! -e $RUNS/ACCEPTED ]] || { echo "everything is finished"; exit 0; }
todo=()
for i in "${!CONFIGS[@]}"; do
    lim_config "$i"
    if [[ -e $OUT/SUMMARY_DONE ]]; then echo "$NAME: finished, skipped"; else todo+=("$i"); fi
done
export PACKED_JOBS=${PACKED_JOBS:-24}
export PACKED_TOTAL=$(( ${#todo[@]} * N_TASKS ))
[[ $PACKED_JOBS =~ ^[1-9][0-9]*$ && $PACKED_JOBS -le $N_TASKS ]] || { echo "bad PACKED_JOBS: $PACKED_JOBS" >&2; exit 1; }
mkdir -p "$RUNS/logs"
jobs=$RUNS/jobs.tsv
[[ -e $jobs ]] || printf 'stage\tjob_id\tconfigs\n' > "$jobs"
queued=$(squeue -h -u "$USER" -o %F)   # array job ids; stop here if the queue cannot be read
cd "$RUNS"
DEP=()

submit() {   # submit STAGE CONFIG_IDS [sbatch options...] SCRIPT -> sets JOB, and DEP for the next stage
    local stage=$1 ids=$2 last; shift 2
    last=$(awk -F'\t' -v s="$stage" '$1 == s {id = $2} END {print id}' "$jobs")
    if [[ -n $last ]] && grep -qx "$last" <<< "$queued"; then
        JOB=$last; echo "$stage: job $JOB is still in the queue, reused"
    else
        JOB=$(CONFIG_IDS="$ids" sbatch --parsable --kill-on-invalid-dep=yes --export=ALL --job-name="lim_$stage" \
              --output="$RUNS/logs/%x_%A_%a.out" --error="$RUNS/logs/%x_%A_%a.err" ${DEP[@]+"${DEP[@]}"} "$@") || JOB=
        JOB=${JOB%%;*}
        if [[ ! $JOB =~ ^[0-9]+$ ]]; then
            echo "NOT SUBMITTED: $stage. Run this script again later; stages already in the queue are reused." >&2
            exit 1
        fi
        printf '%s\t%s\t%s\n' "$stage" "$JOB" "$ids" >> "$jobs"
        echo "$stage: submitted job $JOB"
    fi
    DEP=(--dependency=afterok:"$JOB")
}

if [[ ! -e $V11/GATE_PASSED ]]; then
    submit extract - "$PKG/mogon/extract.sbatch"
    submit gate - "$PKG/mogon/gate.sbatch"
fi
if [[ ${#todo[@]} -gt 0 ]]; then
    ids="${todo[*]}"
    submit cv "$ids" --array=0-$((PACKED_JOBS - 1)) "$PKG/mogon/cv_packed.sbatch"
    submit summary "$ids" --array=0-$(( ${#todo[@]} - 1 )) "$PKG/mogon/summary.sbatch"
fi
submit compare - "$PKG/mogon/compare.sbatch"
echo "ALL STAGES SUBMITTED"
