# MathMentor 15,000-example broad SFT dataset

The target corpus totals **15,000 examples**: 5,000 general-conversation examples and 10,000 subject examples. The existing baseline contributes 1,000 conversation and 3,000 subject examples. This expansion adds 4,000 conversation examples across 50 interaction patterns and 7,000 subject examples across 140 additional topic labels in 14 domains.

The new conversation records use three messages (system, user, assistant); the baseline conversation data may contain multi-turn examples. Subject records use three messages (system, user, assistant). The new subject set contributes 500 examples per domain.

## Validation and limitations

Run `training/validate_sft_expansion.py` with the four additional conversation files and four additional subject files. It checks record structure, metadata, counts, domain balance, answer length, and exact normalized primary-prompt uniqueness across the new files.

These are synthetic training drafts. Automated validation does **not** prove semantic uniqueness, factual accuracy, or teaching quality. Human review and held-out model evaluation remain necessary. Health, legal, civic, and current-information entries are educational and general, not individualized professional advice.

**Dataset preparation is not model training.** The live MathMentor model has not learned these examples merely because they are committed. Fine-tuning, evaluation, and deployment remain separate steps.
