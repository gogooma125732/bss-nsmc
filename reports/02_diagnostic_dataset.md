# Semantic diagnostic dataset protocol

The official NSMC test remains separate. `data/diagnostics/pilot_pairs_v2.csv` contains 80 author-constructed candidate pairs: 20 each for negation presence, negation-scope movement, contrast clause-order swap, and additive-to-adversative connective change. Within each phenomenon, 10 `pilot_dev` pairs are available for exploratory scoring and 10 `reserved_final` pairs are held out. Lexical groups and sentence templates differ across those splits.

The pair file and its `manifest_v2.json` were carried over as **annotation materials**, not as model checkpoints or test predictions. A first human review was completed privately; its individual workbook is not published. All 80 rows had judgments, but reviewer identity and independence could not be verified. The review marked 60/80 pairs ambiguous: all negation-scope and contrast pairs. Only the 20 negation-presence pairs were judged unambiguous. Candidate labels in the pair CSV are not adjudicated gold labels.

The new study trains KcELECTRA afresh and scores only the 40 pilot-development pairs descriptively. No reserved-final model predictions are produced until the inclusion rules and labels are frozen. For any semantic accuracy claim, two independent reviewers must agree on both sentence labels, relation validity, and lack of ambiguity; disagreements require adjudication. The negation-scope and contrast templates need revision before a meaningful final diagnostic evaluation, given the first review's ambiguity assessment.

Main risks: shared templates within each phenomenon, a small number of lexical frames, and NSMC binary sentiment labels that do not cleanly resolve mixed-aspect reviews. Prediction flips alone do not establish correct semantic interpretation.
