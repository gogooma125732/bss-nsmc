#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PY=${PYTHON:-python3}
mkdir -p logs runs results reports figures data/conditions

if [[ ! -s data/ratings_train.txt || ! -s data/ratings_test.txt ]]; then
  bash scripts/download_official_data.sh 2>&1 | tee -a logs/data_download.log
fi
if [[ ! -s data/conditions/manifest.json ]]; then
  "$PY" src/prepare_conditions.py --raw data/ratings_train.txt --out data/conditions \
    2>&1 | tee -a logs/data_preparation.log
fi

for seed in 0 1 2; do
  for condition in C0_raw C1_new_clean C2_size_matched; do
    out="runs/${condition}_seed${seed}"
    if [[ ! -s "$out/finished.json" ]]; then
      "$PY" src/train.py --train "data/conditions/${condition}.tsv" \
        --validation data/conditions/validation.tsv --out "$out" \
        --condition "$condition" --seed "$seed" --max-updates 8212 \
        --eval-every 4106 --save-every 500 2>&1 | tee -a "logs/train_${condition}_seed${seed}.log"
    fi
    if [[ ! -s "results/${condition}_seed${seed}.json" ]]; then
      "$PY" src/semantic_diagnostics.py --checkpoint "$out" \
        --test data/ratings_test.txt --raw-train data/conditions/C0_raw.tsv \
        --out "results/${condition}_seed${seed}.json" \
        --predictions "results/predictions_${condition}_seed${seed}.csv" \
        2>&1 | tee -a "logs/evaluate_${condition}_seed${seed}.log"
    fi
  done
done

if [[ ! -s results/tfidf_baseline.json ]]; then
  "$PY" src/tfidf_baseline.py --train data/conditions/C0_raw.tsv \
    --test data/ratings_test.txt --out results --checkpoint runs/tfidf.joblib \
    2>&1 | tee -a logs/tfidf.log
fi
"$PY" src/summarize_controls.py --results results --runs runs --figures figures \
  --out reports/04_cleaning_controls.md 2>&1 | tee -a logs/cleaning_controls.log
"$PY" src/failure_discovery.py --test data/ratings_test.txt --predictions results \
  --out results --figures figures --report reports/01_failure_discovery.md \
  2>&1 | tee -a logs/failure_discovery.log
"$PY" src/evaluate_pairs.py --pairs data/diagnostics/pilot_pairs_v2.csv \
  --runs runs --tfidf runs/tfidf.joblib --out results/pilot_v2 \
  --figures figures/pilot_v2 --report reports/03_shortcut_analysis_v2.md \
  2>&1 | tee -a logs/pair_evaluation.log
"$PY" src/natural_shortcut.py --test data/ratings_test.txt \
  --raw-train data/conditions/C0_raw.tsv --predictions results \
  --tfidf-predictions results/tfidf_test_predictions.csv \
  --out results --figures figures --report reports/03a_natural_shortcut.md \
  2>&1 | tee -a logs/natural_shortcut.log
date -u '+INDEPENDENT_STUDY_DONE %FT%TZ' | tee -a logs/main.log
