# MathMentor broad SFT pack — 4,000 examples

This is an additional training-data source. It does not train or update the live browser model by itself.

- `data/general_conversation_sft_1000_part1.jsonl` and `part2.jsonl`: 1,000 multi-turn conversations.
- `data/subject_sft_3000_part1.jsonl` through `part6.jsonl`: 3,000 subject-focused examples.

## Subject distribution
Mathematics 500; science and technology 400; history and geography 300; computer science 300; language and literature 300; writing and creativity 250; everyday practical knowledge 250; education and learning 200; critical thinking and logic 150; arts and culture 150; business and economics 100; health and wellbeing education 100.

## Validation
```bash
python training/validate_broad_sft.py --conversation training/data/general_conversation_sft_1000_part1.jsonl training/data/general_conversation_sft_1000_part2.jsonl --subject training/data/subject_sft_3000_part1.jsonl training/data/subject_sft_3000_part2.jsonl training/data/subject_sft_3000_part3.jsonl training/data/subject_sft_3000_part4.jsonl training/data/subject_sft_3000_part5.jsonl training/data/subject_sft_3000_part6.jsonl
```

The examples are original synthetic material. Exact normalized user-turn duplicates are checked. That does not prove semantic uniqueness or expert review of every factual answer. The validator checks structure, roles, counts, metadata, answer length, and duplicates; human factual review and held-out evaluation are still required.

Adding these files to GitHub does not make the live AI learn them. A separate fine-tuning run on a suitable pretrained instruction model, followed by evaluation and deployment, is required. Do not replace the live runtime based only on structural validation.
