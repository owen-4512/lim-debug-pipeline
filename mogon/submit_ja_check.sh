#!/bin/bash
# ja/zh diagnostic: inputs (login node, about a minute) -> refits (24 jobs) -> summary (1 job).
# Writes only to runs/ja_check. Safe to rerun after a failure: finished tasks are skipped.
#   bash mogon/submit_ja_check.sh
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
export JA_JOBS=${JA_JOBS:-24}
lim_check_code
ja_check_code
lim_check_v10
test -e "$V11/GATE_PASSED"
(cd "$V11" && sha256sum --check --quiet SHA256SUMS)
mkdir -p "$JA/logs"
if [[ -s $JA/jobs.txt ]] && squeue -h -u "$USER" -o %F | grep -qxFf "$JA/jobs.txt"; then
    echo "ja_check jobs are still in the queue: $(tr '\n' ' ' < "$JA/jobs.txt")" >&2; exit 1
fi
if [[ ! -e $JA/INPUTS_DONE ]]; then
    (lim_cpu_env && python "$PKG/diagnostics/make_ja_check_inputs.py" "$V10" "$V11" "$REFERENCE" "$JA")
    touch "$JA/INPUTS_DONE"
fi
opts=(--parsable --kill-on-invalid-dep=yes --export=ALL)
cd "$JA"
cv=$(sbatch "${opts[@]}" --job-name=lim_ja_cv --array=0-$((JA_JOBS - 1)) --output="$JA/logs/%x_%A_%a.out" \
     --error="$JA/logs/%x_%A_%a.err" "$PKG/mogon/ja_check.sbatch"); cv=${cv%%;*}
echo "$cv" > "$JA/jobs.txt"
sm=$(sbatch "${opts[@]}" --job-name=lim_ja_summary --dependency=afterok:"$cv" --output="$JA/logs/%x_%j.out" \
     --error="$JA/logs/%x_%j.err" "$PKG/mogon/ja_check_summary.sbatch"); sm=${sm%%;*}
echo "$sm" >> "$JA/jobs.txt"
echo "SUBMITTED: refits $cv ($JA_TOTAL tasks in $JA_JOBS jobs), summary $sm"
