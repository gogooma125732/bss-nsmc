# Shortcut-sensitive pilot evaluation

Public release note: pair-level prediction records are omitted; this report contains aggregate descriptive statistics. Run `src/evaluate_pairs.py` to regenerate local records.

The 40 pilot-dev pairs were evaluated on freshly trained C0/C1 KcELECTRA checkpoints (three seeds each) and a separately fitted TF-IDF baseline. The 40 reserved-final pairs were not evaluated.

**All pair labels remain provisional. No gold-label accuracy, pair accuracy, or semantic success claim is reported.**

| Phenomenon | Dev pairs | C0 flip rate mean ± seed SD | C1 flip rate mean ± seed SD | TF-IDF flip rate |
|---|---:|---:|---:|---:|
| negation_presence | 10 | 93.3 ± 5.8% | 93.3 ± 5.8% | 50.0% |
| negation_scope | 10 | 3.3 ± 5.8% | 13.3 ± 15.3% | 20.0% |
| contrast_clause_order | 10 | 33.3 ± 20.8% | 26.7 ± 20.8% | 0.0% |
| contrast_relation | 10 | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0% |

Flip rate alone has no direction of correctness. Candidate original/paired labels, text, logits, and margins are in `results/pilot_dev_predictions.csv`. Validated-only metric CSV is intentionally empty until independent label review.

The template and lexical groups differ between pilot-dev and reserved-final. This pilot is small and synthetic; its behavior cannot establish a natural-language composition failure.

Figure `pilot_flip_rates` is generated with Matplotlib and SciencePlots, as PNG/PDF/SVG.
