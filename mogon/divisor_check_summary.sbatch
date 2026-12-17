#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Tests of the divisor check; V10 and v10len (ja/zh diagnostic) are the two finished corners of the design.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
source "$PKG/mogon/divisor_check_common.sh"
lim_cpu_env
lim_check_code
ja_check_code
divisor_check_code
args=()
for s in "${DIV_SAMPLES[@]}"; do
    args+=(--run "V10/$s=$PREV/runs/DEBUG_$s:$V10" --run "v10len/$s=$JA/runs/v10len_$s:$JA/features/v10len")
    for c in "${DIV_CONDITIONS[@]}"; do
        done=$(find "$DIVC/runs/${c}_$s/tasks" -maxdepth 1 -name 'DONE_*' | wc -l)
        [[ $done -eq ${#DIV_CV_TASKS[@]} ]] || { echo "${c}_$s: $done of ${#DIV_CV_TASKS[@]} tasks done" >&2; exit 1; }
        args+=(--run "$c/$s=$DIVC/runs/${c}_$s:$DIVC/features/$c")
    done
done
python "$PKG/contrast_divisor.py" --translog "$TRANSLOG" --out "$DIVC/summary" "${args[@]}"
cp "$DIVC/divisor_by_language.tsv" "$DIVC/summary/"
tar czf "$DIVC/divisor_check_summary.tgz.part" -C "$DIVC" summary
mv "$DIVC/divisor_check_summary.tgz.part" "$DIVC/divisor_check_summary.tgz"
(cd "$DIVC" && sha256sum divisor_check_summary.tgz > divisor_check_summary.tgz.sha256)
touch "$DIVC/SUMMARY_DONE"
