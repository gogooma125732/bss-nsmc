# Focused novelty check

This is a limited scan of primary ACL Anthology sources, not a systematic literature review.

- [Thunder-KoNUBench (Findings ACL 2026)](https://aclanthology.org/2026.findings-acl.324/) already provides a corpus-aligned benchmark for Korean negation understanding and evaluates many LLMs. A broad claim that Korean negation evaluation is new would be untenable. Our proposed niche would need a specific *fine-tuned KcELECTRA/NSMC sentiment* failure with controlled labels and a mechanism test.
- [KoBEST (COLING 2022)](https://aclanthology.org/2022.coling-1.325/) shows that Korean language-specific evaluation benchmarks predate this study. Dataset design and label validation, rather than language alone, must carry the contribution.
- [Sentiment Classification Considering Negation and Contrast Transition (PACLIC 2009)](https://aclanthology.org/Y09-1033/) explicitly studies negation and contrast transitions in sentiment classification. A generic relation-aware sentiment component is therefore not a novel research direction by itself.
- [Robustifying Sentiment Classification by Maximally Exploiting Few Counterfactuals (EMNLP 2022)](https://aclanthology.org/2022.emnlp-main.783/) already addresses spurious patterns and human-annotated counterfactuals in sentiment classification. A counterfactual method needs a distinct Korean phenomenon or stronger causal evidence.

The final research decision should distinguish dataset-specific evidence from novelty. No architectural novelty is claimed at this stage.
