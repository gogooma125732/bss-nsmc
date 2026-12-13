# Natural NSMC shortcut-sensitive comparison

C0/C1 KcELECTRA (three seeds) and a fixed character TF-IDF model evaluated on identical official-test rows. No test-based model tuning was performed.

| Slice | n | C0 accuracy mean ± seed SD | C1 accuracy mean ± seed SD | TF-IDF accuracy | C0−TF-IDF test-row 95% CI |
|---|---:|---:|---:|---:|---:|
| all | 49,997 | 91.08 ± 0.04% | 90.65 ± 0.43% | 86.62% | [+4.16, +4.73] pp |
| any_negation_marker | 10,591 | 93.20 ± 0.13% | 93.12 ± 0.28% | 87.67% | [+4.96, +6.12] pp |
| any_contrast_marker | 7,052 | 93.01 ± 0.17% | 92.77 ± 0.21% | 87.10% | [+5.23, +6.69] pp |
| lexical_cue_conflicts_gold | 2,439 | 85.12 ± 0.11% | 83.75 ± 1.91% | 69.45% | [+14.09, +17.25] pp |

## Lexical-cue conflict heuristic

The hand-written lexicon disagrees with the NSMC label on 2,439 rows. Prediction following this cue: C0 14.88%, C1 16.25%, TF-IDF 30.55%.
This subset is selected by a small, hand-written lexicon. Some official labels are plausibly ambiguous or inconsistent, and model agreement with the lexicon is not proof of a shortcut. Confidence intervals resample test rows conditional on the trained seeds; they do not cover training-seed uncertainty.

Figure `natural_shortcut_comparison` was generated with Matplotlib/SciencePlots as PNG/PDF/SVG.
