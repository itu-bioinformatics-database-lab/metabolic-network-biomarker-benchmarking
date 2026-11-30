#!/usr/bin/env bash
# Runs the complete benchmark: transcriptome arm, proteome arm, their comparison, the statistical comparison of the
# algorithms, and the cohort-specific tissue models.
# Usage: bash scripts/run_benchmark.sh [DATA_DIR] [N_JOBS]
#   DATA_DIR  folder with geneData_<name>.csv / metabData_<name>.csv pairs (default: data/datasets)
#   N_JOBS    parallel processes (default: all cores)
# Set PYTHON to use a specific interpreter (default: python3). Add --quick through GEMBENCH_EXTRA for a fast test run.
set -u
cd "$(dirname "$0")/.."
DATA="${1:-data/datasets}"
NJ="${2:-$(nproc 2>/dev/null || echo 4)}"
PY="${PYTHON:-python3}"
EXTRA="${GEMBENCH_EXTRA:-}"
rc=0
[ -d "$DATA" ] || { echo "Data folder $DATA not found (see data/README.md)."; exit 1; }
[ -s resources/models/genes.tsv ] || { echo "Resources missing: run 'bash scripts/download_resources.sh' first."; exit 1; }
echo "== RefMet standardisation of metabolite names (cached in resources/refmet_cache.json)"
"$PY" -m gembench.refmet --datasets "$DATA" --cache resources/refmet_cache.json --threads 4 || echo "RefMet: some queries failed; rerun later to complete the cache."
for ARM in transcriptome proteome; do
  echo "== $ARM arm"
  if [ "$ARM" = proteome ] && [ -d work/transcriptome/maxsec ] && [ ! -e work/proteome/maxsec ]; then
    mkdir -p work/proteome && ln -s "$PWD/work/transcriptome/maxsec" work/proteome/maxsec
  fi
  "$PY" -m gembench.run --datasets "$DATA" --project "$PWD" --external resources --work "work/$ARM" --out "results/$ARM" \
      --arm "$ARM" --no-zip --n-jobs "$NJ" $EXTRA || rc=$?
done
echo "== transcriptome vs proteome, statistical comparison of the algorithms"
"$PY" -m gembench.armcompare results/transcriptome results/proteome results/arm_comparison || rc=$?
"$PY" -m gembench.algcompare results/transcriptome results/proteome "$DATA" results/algorithm_comparison || rc=$?
echo "== cohort-specific tissue models (FASTCORE)"
"$PY" -m gembench.tissuerun build --datasets "$DATA" --external resources --work work --n-jobs "$NJ" || rc=$?
for D in resources_tissue/*/; do
  [ -d "$D" ] || continue
  CK=$(basename "$D"); TN=$(cat "$D/tissue_model_name.txt" 2>/dev/null) || continue
  echo "== tissue model: $CK"
  "$PY" -m gembench.run --datasets "$DATA" --project "$PWD" --external "resources_tissue/$CK" --models "$TN" --primary "$TN" \
      --cohorts "$CK" --skip paired,flow,groups,degeneracy,verification,information --work "work/tissue/$CK" \
      --out "results/tissue/$CK" --no-zip --n-jobs "$NJ" $EXTRA || rc=$?
done
cp -f work/tissue/tissue_models.csv results/ 2>/dev/null
"$PY" -m gembench.tissuerun compare --generic results/transcriptome --tissue results/tissue --out results/tissue_comparison || rc=$?
echo "Finished with exit code $rc. Results are in results/."
exit $rc
