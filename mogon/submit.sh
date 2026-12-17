#!/bin/bash
# Submit the E11 + pooled-N3 rerun with Slurm dependencies. Safe to rerun: finished steps are
# skipped through their DONE markers. MAX_PARALLEL limits running CV tasks (default 100).
#
#   extract zh/ja (GPU, 3 grains) -> splice + gate (V11) -> CV DEBUG/paired, DEBUG/full (2 x 240)
#   -> summaries -> compare (with AUTHOR/paired and DEBUG-V10 of the previous package)
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
test -s "$PKG/mogon/deps.env" || { echo "Run mogon/setup_env.sh first" >&2; exit 1; }
(cd "$PKG" && sha256sum --check --quiet mogon/CODE_SHA256SUMS)
lim_check_v10
for spec in "${PREV_RUNS[@]}"; do
    dir=${spec#*=}; dir=${dir%%:*}
    [[ -e $dir/SUMMARY_DONE ]] || echo "warning: $dir has no SUMMARY_DONE; the comparison will skip it" >&2
done
mkdir -p "$RUNS/logs"
cd "$RUNS"
parallel=${MAX_PARALLEL:-100}
jobs=$RUNS/jobs.tsv
[[ -e $jobs ]] || printf 'stage\tjob_id\tconfigs\n' > "$jobs"

sb() {   # sb STAGE CONFIG_IDS [sbatch options...] SCRIPT
    local stage=$1 ids=$2; shift 2
    local id
    id=$(CONFIG_IDS="$ids" sbatch --parsable --kill-on-invalid-dep=yes --export=ALL --job-name="lim_$stage" \
         --output="$RUNS/logs/%x_%A_%a.out" --error="$RUNS/logs/%x_%A_%a.err" "$@")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || { echo "sbatch failed: $id" >&2; exit 1; }
    printf '%s\t%s\t%s\n' "$stage" "$id" "$ids" >> "$jobs"
    echo "$id"
}
after() { [[ -n $1 ]] && echo "--dependency=afterok:$1" || true; }

gate=
if [[ ! -e $V11/GATE_PASSED ]]; then
    extract=$(sb extract - "$PKG/mogon/extract.sbatch")
    gate=$(sb gate - --dependency=afterok:"$extract" "$PKG/mogon/gate.sbatch")
else
    lim_paired_reference
fi
ids=$(seq -s ' ' 0 $(( ${#CONFIGS[@]} - 1 )))
n_cv=$(( ${#CONFIGS[@]} * N_TASKS - 1 ))
cv=$(sb cv "$ids" $(after "$gate") --array=0-$n_cv%$parallel "$PKG/mogon/cv.sbatch")
sum=$(sb summary "$ids" --dependency=afterok:"$cv" --array=0-$(( ${#CONFIGS[@]} - 1 )) "$PKG/mogon/summary.sbatch")
cmp=$(sb compare - --dependency=afterok:"$sum" "$PKG/mogon/compare.sbatch")
column -t "$jobs"
