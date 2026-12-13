# Negation and contrast failure discovery

Public release note: row-level NSMC text, review queue, and per-row predictions are excluded from this repository. The scripts regenerate them locally from the official dataset.

C0 and C1 checkpoints were freshly trained in this independent repository and evaluated on the official NSMC test. Model selection used validation only.

## C0 baseline

| Seed | Accuracy | Macro-F1 | TN | FP | FN | TP | Negative precision/recall | Positive precision/recall | Wrong with confidence ≥ .9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 91.04% | 91.03% | 22,471 | 2,355 | 2,127 | 23,044 | 0.914/0.905 | 0.907/0.915 | 1,806 |
| 1 | 91.10% | 91.10% | 22,562 | 2,264 | 2,185 | 22,986 | 0.912/0.909 | 0.910/0.913 | 1,989 |
| 2 | 91.10% | 91.10% | 22,499 | 2,327 | 2,121 | 23,050 | 0.914/0.906 | 0.908/0.916 | 1,808 |

## Natural marker slices

Marker rules detect text patterns, not verified negation scope, discourse function, or gold-label validity.

| Marker | Test n | C0 accuracy mean ± seed SD | C1 accuracy mean ± seed SD | C0 error-rate difference vs class/length matched non-marker |
|---|---:|---:|---:|---:|
| short_an | 312 | 90.17 ± 1.03% | 91.24 ± 0.19% | +2.37 pp |
| long_ji_anh | 1,670 | 92.69 ± 0.16% | 92.51 ± 0.22% | +0.04 pp |
| inability_mot | 557 | 93.06 ± 0.37% | 92.64 ± 1.08% | -0.24 pp |
| lexical_negation | 8,619 | 93.46 ± 0.11% | 93.38 ± 0.26% | -2.08 pp |
| contrast_jiman | 3,074 | 92.52 ± 0.25% | 92.44 ± 0.49% | +0.30 pp |
| contrast_neunde | 4,078 | 93.62 ± 0.11% | 93.24 ± 0.50% | -0.98 pp |
| contrast_connective | 989 | 90.53 ± 0.52% | 90.12 ± 0.33% | +2.46 pp |
| multiple_negation_markers | 1,811 | 94.79 ± 0.06% | 94.85 ± 0.08% | -1.41 pp |
| lexical_cue_conflicts_gold | 2,439 | 85.12 ± 0.11% | 83.75 ± 1.91% | +7.68 pp |

## Review queue and interpretation

- 839 marker-containing rows were wrong in all three C0 seeds. Top 120 high-confidence cases are in `results/error_review_queue.csv` with IDs and text; this is a review queue, not a prevalence estimate.
- `results/error_taxonomy.csv` assigns only provisional text-pattern tags. Negation scope failure, contrast integration failure, semantic ambiguity, and annotation noise are not inferred automatically.
- Differences between marker and class/length matched non-marker errors are descriptive. Lexical cue lists are small and hand chosen; they cannot validate a shortcut mechanism.
- The 80 synthetic candidate pairs are not independently adjudicated; 60 were marked ambiguous in the first review. Gate 1 requires manual review of natural errors before declaring systematic semantic failures.

Figures: `baseline_confusion`, `marker_accuracy`, `confidence_calibration` as Matplotlib/SciencePlots PNG, PDF, and SVG.
