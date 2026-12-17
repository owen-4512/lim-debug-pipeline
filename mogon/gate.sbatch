#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=ki-smallcpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
# Splice the zh/ja re-extraction into V10 (-> V11), regression gate of V11 against V10, then freeze
# V11 by hash. The DEBUG runs depend on this job.
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
lim_cpu_env
lim_check_code
lim_check_v10
for grain in token-segment segment-token sentence-sentence; do test -e "$PART/$grain.DONE"; done
python "$PKG/splice_extraction.py" "$PART" "$V10" "$V11" $E11_LANGS
python "$PKG/check_extraction.py" "$V11" "$V10" "$V11/regression_gate.json" $E11_LANGS
(cd "$V11" && sha256sum nllb-features-*.tsv > SHA256SUMS)
touch "$V11/GATE_PASSED"
lim_paired_reference
