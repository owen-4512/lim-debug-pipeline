#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Split the pooled target-side effects of the main runs and of the diagnostic refits by language.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
lim_cpu_env
lim_check_code
ja_check_code
args=()
for s in "${JA_SAMPLES[@]}"; do
    args+=(--run "V10/$s=$PREV/runs/DEBUG_$s:$V10" --run "V11/$s=$RUNS/DEBUG_$s:$V11")
    for c in "${JA_CONDITIONS[@]}"; do
        done=$(find "$JA/runs/${c}_$s/tasks" -maxdepth 1 -name 'DONE_*' | wc -l)
        [[ $done -eq ${#JA_CV_TASKS[@]} ]] || { echo "${c}_$s: $done of ${#JA_CV_TASKS[@]} tasks done" >&2; exit 1; }
        args+=(--run "$c/$s=$JA/runs/${c}_$s:$JA/features/$c")
    done
done
python "$PKG/split_by_language.py" --translog "$TRANSLOG" --side tgt --out "$JA/summary" "${args[@]}"
cp "$JA/surprisal_shift.tsv" "$JA/summary/"
tar czf "$JA/ja_check_summary.tgz" -C "$JA" summary
touch "$JA/SUMMARY_DONE"
