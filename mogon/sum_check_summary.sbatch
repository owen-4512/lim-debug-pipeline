#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
# Per-language split and tests between conditions, then one archive with everything the report needs.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
source "$PKG/mogon/ja_check_common.sh"
source "$PKG/mogon/sum_check_common.sh"
lim_cpu_env
lim_check_code
ja_check_code
sum_check_code
split=() contrast=()
for s in "${SUM_SAMPLES[@]}"; do
    contrast+=(--run "V10/$s=$PREV/runs/DEBUG_$s:$V10" --run "V11/$s=$RUNS/DEBUG_$s:$V11")
    for c in zh_only ja_only v10len; do
        contrast+=(--run "$c/$s=$JA/runs/${c}_$s:$JA/features/$c")
    done
    for c in "${SUM_CONDITIONS[@]}"; do
        done=$(find "$SUMC/runs/${c}_$s/tasks" -maxdepth 1 -name 'DONE_*' | wc -l)
        [[ $done -eq ${#SUM_CV_TASKS[@]} ]] || { echo "${c}_$s: $done of ${#SUM_CV_TASKS[@]} tasks done" >&2; exit 1; }
        split+=(--run "$c/$s=$SUMC/runs/${c}_$s:$SUMC/features/$c")
    done
done
contrast+=("${split[@]}")
python "$PKG/split_by_language.py" --translog "$TRANSLOG" --side tgt --out "$SUMC/summary" "${split[@]}"
python "$PKG/contrast_conditions.py" --translog "$TRANSLOG" --out "$SUMC/summary/contrasts.tsv" "${contrast[@]}"
cp "$SUMC/sum_by_language.tsv" "$SUMC/summary/"
# Report inputs: the sum check, the V11 features and the per-row outputs of the V11 main runs.
tar czf "$SUMC/report_inputs.tgz.part" -C "$RUNS" sum_check/summary DEBUG_paired/tasks DEBUG_full/tasks \
    V11/nllb-features-token-segment.tsv V11/nllb-features-segment-token.tsv V11/nllb-features-sentence-sentence.tsv V11/SHA256SUMS
mv "$SUMC/report_inputs.tgz.part" "$SUMC/report_inputs.tgz"
(cd "$SUMC" && sha256sum report_inputs.tgz > report_inputs.tgz.sha256)
touch "$SUMC/SUMMARY_DONE"
