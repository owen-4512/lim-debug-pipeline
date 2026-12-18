#!/bin/bash
# Sum check: inputs (login node, a few minutes) -> refits (24 jobs) -> summary and report archive (1 job).
# Needs the finished ja/zh diagnostic (runs/ja_check). Writes only to runs/sum_check.
# Safe to rerun after a failure: finished tasks are skipped.
#   bash mogon/submit_sum_check.sh
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
source "$PKG/mogon/sum_check_common.sh"
export SUM_JOBS=${SUM_JOBS:-24}
lim_check_code
ja_check_code
sum_check_code
lim_check_v10
test -e "$V11/GATE_PASSED"
test -e "$JA/SUMMARY_DONE" || { echo "runs/ja_check is not finished" >&2; exit 1; }
(cd "$V11" && sha256sum --check --quiet SHA256SUMS)
mkdir -p "$SUMC/logs"
if [[ -s $SUMC/jobs.txt ]] && squeue -h -u "$USER" -o %F | grep -qxFf "$SUMC/jobs.txt"; then
    echo "sum_check jobs are still in the queue: $(tr '\n' ' ' < "$SUMC/jobs.txt")" >&2; exit 1
fi
if [[ ! -e $SUMC/INPUTS_DONE ]]; then
    (lim_cpu_env && python "$PKG/diagnostics/make_sum_check_inputs.py" "$V10" "$V11" "$REFERENCE" "$SUMC")
    touch "$SUMC/INPUTS_DONE"
fi
opts=(--parsable --kill-on-invalid-dep=yes --export=ALL)
cd "$SUMC"
cv=$(sbatch "${opts[@]}" --job-name=lim_sum_cv --array=0-$((SUM_JOBS - 1)) --output="$SUMC/logs/%x_%A_%a.out" \
     --error="$SUMC/logs/%x_%A_%a.err" "$PKG/mogon/sum_check.sbatch"); cv=${cv%%;*}
echo "$cv" > "$SUMC/jobs.txt"
sm=$(sbatch "${opts[@]}" --job-name=lim_sum_summary --dependency=afterok:"$cv" --output="$SUMC/logs/%x_%j.out" \
     --error="$SUMC/logs/%x_%j.err" "$PKG/mogon/sum_check_summary.sbatch"); sm=${sm%%;*}
echo "$sm" >> "$SUMC/jobs.txt"
echo "SUBMITTED: refits $cv ($SUM_TOTAL tasks in $SUM_JOBS jobs), summary $sm"
