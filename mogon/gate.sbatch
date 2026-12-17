#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
# Check the extracted features against those behind the reported results, freeze them by hash and
# write the list of rows in the paired sample. The CV jobs depend on this job.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
lim_cpu_env
lim_check_code
for grain in token-segment segment-token sentence-sentence; do test -e "$V11/$grain.DONE"; done
(cd "$DONE_RUNS/V11" && sha256sum --check --quiet SHA256SUMS)
python "$PKG/check_extraction.py" "$V11" "$DONE_RUNS/V11" "$V11/check.json"
(cd "$V11" && sha256sum nllb-features-*.tsv > SHA256SUMS)
python "$PKG/make_paired_reference.py" "$V11" "$REFERENCE" "$PAIRED_REF"
touch "$V11/GATE_PASSED"
