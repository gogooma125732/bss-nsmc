# Beyond Surface Sentiment: Analyzing Semantic Failures in Korean Sentiment Classification

[Project page](https://gogooma125732.github.io/bss-nsmc/) · The page summarizes the supplied final report and its broader three-backbone experiments. Its static source and generated figures are in [`docs/`](docs/), with figure code in [`scripts/plot_project_figures.py`](scripts/plot_project_figures.py) and [`scripts/plot_project_results.py`](scripts/plot_project_results.py).

This repository contains the **KcELECTRA/NSMC diagnostic component** of Beyond Surface Sentiment: reproducible code and aggregate results for negation, contrast, lexical-cue, and data-cleaning controls. The broader project also studies sarcasm and targeted augmentation; its full three-backbone pipeline is not contained in this repository. This component fine-tunes [Beomi's KcELECTRA-base](https://huggingface.co/beomi/KcELECTRA-base) from pretrained weights on the official [NSMC](https://github.com/e9t/nsmc). It does not load fine-tuned checkpoints or test predictions from the earlier data-cleaning project.

## Method figures from the final report

![Four sequential stages of the report's back-translation example: Korean input, Japanese, English, and Korean output](docs/assets/backtranslation-method.png)

*Figure 1. Actual four-stage DeepL back-translation example from Appendix D, Case D3.*

![Training conditions and inference architecture: three seeds per backbone, seed-mean probability vectors, validation-weighted combination, and final class probabilities](docs/assets/rdrop-ensemble-method.png)

*Figure 2. Fixed-budget training conditions and cross-backbone ensemble inference architecture.*

## Research question

Do KcELECTRA's NSMC errors reveal a reproducible failure to interpret negation or contrast, after accounting for lexical cues, ambiguous labels, and the effect of training-data cleaning? The answer from this preliminary study is **not established**: marker-based slices and provisional synthetic pairs cannot isolate a semantic mechanism without independently adjudicated labels.

## Main findings

| Evaluation | Result |
|---|---:|
| Official NSMC test, C0 raw, 3 seeds | 91.08 ± 0.04% accuracy |
| Official NSMC test, C1 exact-conflict removal + dedup, 3 seeds | 90.65 ± 0.43% accuracy |
| Official NSMC test, C2 size/label-matched random subset, 3 seeds | 91.11 ± 0.03% accuracy |
| Character TF-IDF + logistic regression baseline | 86.62% accuracy |
| C0 on broad negation-marker rows | 93.20 ± 0.13% accuracy; n=10,591 |
| C0 on broad contrast-marker rows | 93.01 ± 0.17% accuracy; n=7,052 |

C1 − C0 was −0.43 percentage points on average; a paired test-row bootstrap interval conditional on these three seeds was [−0.52, −0.32] points. This cleaning rule was newly declared and does **not** reconstruct a historical manual cleaning pipeline. Full aggregate tables are in [`reports/`](reports/) and [`results/`](results/). Figures are generated in Python with Matplotlib and SciencePlots, with PNG/PDF/SVG outputs in [`figures/`](figures/).

The 80 author-constructed diagnostic pairs are provisional. The first review marked 60 pairs ambiguous; its individual annotations are **not** published here. Only 40 development pairs were evaluated for descriptive prediction flips. The 40 reserved-final pairs have not been scored, and no diagnostic-pair gold accuracy is claimed. Natural NSMC error records and per-row test predictions are also omitted from this public repository.

## Reproduce

Requires a CUDA GPU supporting BF16, Python, `tmux`, and disk space for nine KcELECTRA runs. The recorded run used one RTX 3090, batch size 32, max length 128, 8,212 optimizer updates per run, and seeds 0/1/2. Model and dataset revisions are pinned in [`configs/independent_full.json`](configs/independent_full.json). See [`reports/02_diagnostic_dataset.md`](reports/02_diagnostic_dataset.md) for diagnostic validity limits.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
PYTHON=.venv/bin/python bash scripts/run_all.sh
```

For a detached run, activate the environment and run `bash scripts/start_tmux.sh`. Follow progress with `tail -f logs/main.log`. Training saves `resume.pt` every 500 updates, including model, optimizer, scheduler, and RNG states; rerunning the script resumes incomplete conditions. The official NSMC files are downloaded and checked against pinned SHA-256 hashes. The official test is never used for checkpoint selection.

Checkpoint files, row-level predictions, raw NSMC data, review workbooks, and infrastructure-specific backup scripts are excluded. The source is public for inspection and reproduction; no software license has been selected yet.
