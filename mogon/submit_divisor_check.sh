#!/bin/bash
# Divisor check: inputs (login node, a few minutes) -> refits (8 jobs) -> summary (1 job).
# Needs the finished ja/zh diagnostic (runs/ja_check). Writes only to runs/divisor_check.
# Safe to rerun after a failure: finished tasks are skipped.
#   bash mogon/submit_divisor_check.sh
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
source "$PKG/mogon/divisor_check_common.sh"
export DIV_JOBS=${DIV_JOBS:-8}
lim_check_code
ja_check_code
divisor_check_code
lim_check_v10
test -e "$V11/GATE_PASSED"
(cd "$V11" && sha256sum --check --quiet SHA256SUMS)
test -e "$JA/SUMMARY_DONE" || { echo "runs/ja_check is not finished" >&2; exit 1; }
for s in "${DIV_SAMPLES[@]}"; do   # the finished corners of the design
    test -s "$JA/runs/v10len_$s/run_manifest.json"
    test -s "$PREV/runs/DEBUG_$s/run_manifest.json"
done
test -s "$JA/features/v10len/nllb-features-segment-token.tsv"
mkdir -p "$DIVC/logs"
if [[ -s $DIVC/jobs.txt ]]; then
    # the ki partitions belong to the cluster mogonki; stop if the queue cannot be read
    queued=$(squeue -M mogonki -h -u "$USER" -o %F) || { echo "squeue failed; not submitting" >&2; exit 1; }
    if grep -qxFf "$DIVC/jobs.txt" <<< "$queued"; then
        echo "divisor_check jobs are still in the queue: $(tr '\n' ' ' < "$DIVC/jobs.txt")" >&2; exit 1
    fi
fi
if [[ ! -e $DIVC/INPUTS_DONE ]]; then
    (lim_cpu_env && python "$PKG/diagnostics/make_divisor_check_inputs.py" "$V10" "$V11" "$REFERENCE" "$DIVC")
    touch "$DIVC/INPUTS_DONE"
fi
opts=(--parsable --kill-on-invalid-dep=yes --export=ALL)
cd "$DIVC"
cv=$(sbatch "${opts[@]}" --job-name=lim_div_cv --array=0-$((DIV_JOBS - 1)) --output="$DIVC/logs/%x_%A_%a.out" \
     --error="$DIVC/logs/%x_%A_%a.err" "$PKG/mogon/divisor_check.sbatch"); cv=${cv%%;*}
echo "$cv" > "$DIVC/jobs.txt"
sm=$(sbatch "${opts[@]}" --job-name=lim_div_summary --dependency=afterok:"$cv" --output="$DIVC/logs/%x_%j.out" \
     --error="$DIVC/logs/%x_%j.err" "$PKG/mogon/divisor_check_summary.sbatch"); sm=${sm%%;*}
echo "$sm" >> "$DIVC/jobs.txt"
echo "SUBMITTED: refits $cv ($DIV_TOTAL tasks in $DIV_JOBS jobs), summary $sm"
