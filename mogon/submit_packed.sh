#!/bin/bash
# CV -> summary -> compare with few Slurm jobs (default 24 + 2 + 1 instead of 480 + 2 + 1), for when
# "Resource temporarily unavailable" means that the cluster is close to MaxJobCount.
# Needs V11/GATE_PASSED. Safe to rerun: finished configurations (SUMMARY_DONE) and tasks are skipped, and a
# stage of this package that is still queued or running is reused, not submitted again.
#   bash mogon/submit_packed.sh            PACKED_JOBS=12 bash mogon/submit_packed.sh
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
test -s "$PKG/mogon/deps.env" || { echo "Run mogon/setup_env.sh first" >&2; exit 1; }
test -e "$V11/GATE_PASSED" || { echo "V11 has not passed the gate" >&2; exit 1; }
(cd "$PKG" && sha256sum --check --quiet mogon/CODE_SHA256SUMS)
lim_check_v10
lim_paired_reference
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

submit() {   # submit STAGE CONFIG_IDS [sbatch options...] SCRIPT -> sets JOB
    local stage=$1 ids=$2 last; shift 2
    last=$(awk -F'\t' -v s="$stage" '$1 == s {id = $2} END {print id}' "$jobs")
    if [[ -n $last ]] && grep -qx "$last" <<< "$queued"; then
        JOB=$last; echo "$stage: job $JOB is still in the queue, reused"; return
    fi
    JOB=$(CONFIG_IDS="$ids" sbatch --parsable --kill-on-invalid-dep=yes --export=ALL --job-name="lim_$stage" \
          --output="$RUNS/logs/%x_%A_%a.out" --error="$RUNS/logs/%x_%A_%a.err" "$@") || JOB=
    JOB=${JOB%%;*}
    if [[ ! $JOB =~ ^[0-9]+$ ]]; then
        echo "NOT SUBMITTED: $stage. Run this script again later; stages already in the queue are reused." >&2
        exit 1
    fi
    printf '%s\t%s\t%s\n' "$stage" "$JOB" "$ids" >> "$jobs"
    echo "$stage: submitted job $JOB"
}

if [[ ${#todo[@]} -eq 0 ]]; then
    if [[ -e $RUNS/comparison/counts.tsv ]]; then echo "everything is finished"; else submit compare - "$PKG/mogon/compare.sbatch"; fi
    exit 0
fi
ids="${todo[*]}"
submit cv "$ids" --array=0-$((PACKED_JOBS - 1)) "$PKG/mogon/cv_packed.sbatch"
submit summary "$ids" --dependency=afterok:"$JOB" --array=0-$(( ${#todo[@]} - 1 )) "$PKG/mogon/summary.sbatch"
submit compare - --dependency=afterok:"$JOB" "$PKG/mogon/compare.sbatch"
echo "ALL THREE STAGES SUBMITTED"
