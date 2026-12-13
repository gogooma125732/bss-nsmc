# Cleaning-control evaluation

The official NSMC test contains 49,997 evaluated rows. Checkpoints were selected by validation macro-F1 across seeds 0, 1, and 2. Exact train-text overlap affects 1,395 test rows; 11,009 rows contain a negation marker and 7,052 contain a contrast marker.

| Condition | Test accuracy, mean ± seed SD | Macro-F1, mean ± SD | Accuracy excluding exact train-text overlap | Negation-marker accuracy | Contrast-marker accuracy |
|---|---:|---:|---:|---:|---:|
| C0_raw | 91.08 ± 0.04% | 91.08 ± 0.04% | 91.18 ± 0.03% | 93.36 ± 0.11% | 93.01 ± 0.17% |
| C1_new_clean | 90.65 ± 0.43% | 90.65 ± 0.44% | 90.89 ± 0.45% | 93.23 ± 0.26% | 92.77 ± 0.21% |
| C2_size_matched | 91.11 ± 0.03% | 91.11 ± 0.03% | 91.19 ± 0.02% | 93.30 ± 0.03% | 92.92 ± 0.12% |

## Paired comparisons

- C1 − C0_raw: mean −0.43 pp; paired test-row bootstrap 95% CI [−0.52, −0.32] pp; seed-specific differences −0.20, −0.94, and −0.14 pp.
- C1 − C2_size_matched: mean −0.45 pp; paired test-row bootstrap 95% CI [−0.55, −0.35] pp; seed-specific differences −0.31, −0.92, and −0.14 pp.

## C0–C1 error transitions

| Seed | Correct only with C1 | Correct only with C0 | Correct with both | Wrong with both |
|---:|---:|---:|---:|---:|
| 0 | 704 | 804 | 44,711 | 3,778 |
| 1 | 968 | 1,438 | 44,110 | 3,481 |
| 2 | 706 | 776 | 44,773 | 3,742 |

Across all three seeds, 30 rows were correct only with C1 and 26 only with C0. Row-level texts, labels, and seed-specific correctness are retained locally in `results/consensus_error_cases.csv` and are not included in the public repository. These cases have not received phenomenon-specific human validation.

## Interpretation and limitations

- C1 applies a newly specified policy: remove exact-text groups with conflicting labels, then deduplicate remaining exact texts. It does not reproduce a historical cleaning pipeline.
- Bootstrap intervals reflect test-row sampling conditional on the three trained seeds; they do not fully capture uncertainty across new training seeds.
- Negation and contrast subsets are identified by regular-expression markers, without semantic gold-label validation.
- Separate diagnostic pairs remain provisional and are excluded from gold-label quantitative metrics.
- The script `src/summarize_controls.py` generates `figures/test_performance`, `figures/paired_accuracy_difference`, and `figures/validation_trajectory` with Matplotlib/SciencePlots in PNG, PDF, and SVG formats.
