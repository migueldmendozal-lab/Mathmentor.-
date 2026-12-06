# MathMentor GPT — approximately 1B parameters

> **CURRENT STATUS:** The pretraining, seed-SFT, and QLoRA instructions in this file describe historical experiments. They are not the active MathMentor workflow. The active app generates responses from a pretrained instruction model, uses deterministic math/physics tools, and supplies retrieved knowledge as context. Do not run the historical SFT/QLoRA steps for the active app. See [README_KAGGLE.md](README_KAGGLE.md) for inference-only Kaggle use.


This folder is a separate research/training project. It does not change the live, single-file MathMentor website, and it does not include a pretrained checkpoint.

## Model specification

The default decoder-only transformer has **1,006,696,320 trainable parameters** (1.0067B):

| Component | Setting |
|---|---:|
| Vocabulary | 32,768 ByteLevel BPE tokens |
| Transformer blocks | 16 |
| Hidden width | 1,920 |
| Attention heads | 32 (head width 60) |
| MLP | SwiGLU, 4x expansion |
| Context length | 2,048 tokens |
| Position encoding | Rotary (RoPE) |
| Normalization | RMSNorm |
| Attention | PyTorch scaled dot-product causal attention |
| Output | Tied input embedding / language-model head |

The parameter total is calculated from the actual model and checked against a formula. It is not a label or a count of inactive placeholder weights.

## Important: the model is not trained yet

Adding architecture and training code does **not** create learned weights. A successful pretraining run needs all of the following:

1. A large, high-quality, legally usable text corpus with substantial mathematics, worked solutions, explanations, science and general language.
2. A tokenizer trained on the training split and saved with the model.
3. Multi-GPU compute with enough memory for sharded parameters, gradients, optimizer state and activations.
4. A long training run, validation monitoring and independent math-reasoning evaluation.

A 1.0067B model stores about 4.03 GB of FP32 weights or 2.01 GB of BF16 weights before gradients, optimizer state, activations and temporary buffers. Standard AdamW training needs substantially more memory than the weights alone. The supplied trainer uses PyTorch FSDP full sharding and BF16 mixed precision; it is designed for a multi-GPU CUDA environment, not an ordinary phone or a typical single laptop.

A small dataset or a two-step smoke test does not meaningfully train a 1B model. For a serious from-scratch run, plan for billions to tens of billions of good tokens and significant GPU time. No accuracy score is promised in advance.

## 1. Set up the environment

Use a Linux machine with a compatible CUDA-enabled PyTorch build and multiple GPUs. Install the PyTorch version appropriate for that machine first, then install the remaining packages:

    pip install -r training/requirements.txt

The training script uses torchrun, NCCL, FSDP and BF16. Check that torch.cuda.is_available() is true and that torch.cuda.is_bf16_supported() is true on the selected hardware.

## 2. Prepare a licensed corpus

Put UTF-8 plain-text .txt files in training/data/raw/. Only use material you have permission to use. Do not include private student data, personal information, passwords, or copyrighted books/textbooks without appropriate rights.

The preparation script trains a 32,768-token ByteLevel BPE tokenizer and writes train.bin, val.bin, tokenizer.json and a dataset summary:

    python training/prepare_data.py

The validation split is deterministic. Inspect training/data/processed/dataset_summary.json and verify the corpus has enough variety and volume before starting expensive training.

## 3. Prepare supervised conversation examples

The user-provided starter dataset is stored at `training/data/sft_seed_examples.jsonl`. It contains five chat examples covering casual Q&A, factual Q&A, creative writing, coding, and practical advice. Validate and normalize it with:

    python training/prepare_conversation_data.py

This writes `training/data/processed/sft_ready.jsonl` and reports its domain/tone counts. The validator checks roles, message order, and content, and flags health-adjacent or other high-stakes advice for human review. It does not train model weights.

The five examples are a seed set, not enough data to teach broad language ability or make the 1B model ChatGPT-like. The uploaded examples do not include license/provenance details, so confirm you have permission to use and redistribute their content before combining them with a larger public training corpus. The from-scratch pretraining loop remains separate from supervised fine-tuning. A practical QLoRA SFT path for a pretrained Qwen3-0.6B model is implemented separately; see `training/README_LORA.md`.


### Supplementary unique math-tutoring batch

A second, original SFT source is stored as `training/data/math_tutoring_unique_100.jsonl.gz` to keep the repository compact. It contains **100 curated examples**, **93 topic labels**, and a difficulty mix of 32 beginner, 48 intermediate, and 20 advanced examples. The user prompts are unique within this batch and were checked for exact normalized prompt overlap against the previously uploaded 4,596-example maths corpus.

Validate it in CI, or prepare a local SFT-ready copy with:

    gzip -dc training/data/math_tutoring_unique_100.jsonl.gz > /tmp/mathmentor_math_unique_100.jsonl
    python training/validate_math_sft.py --input /tmp/mathmentor_math_unique_100.jsonl --expected-count 100
    python training/prepare_conversation_data.py --input /tmp/mathmentor_math_unique_100.jsonl --output training/data/processed/math_tutoring_unique_100_ready.jsonl

The arithmetic checker evaluates the declared verification expressions and checks accepted final answers; it does not prove that every explanation is pedagogically complete. This is prepared training data, **not trained model weights**. The repository's custom 1B trainer remains a from-scratch text pretrainer. The separate QLoRA path in `training/README_LORA.md` fine-tunes a pretrained Qwen3-0.6B base model; it does not train the custom 1B architecture.

## 4. Run a pipeline smoke test

A smoke test swaps in a tiny 2-layer, 128-wide model and checks the data/training/checkpoint path. It is **not** a 1B run and its loss is not a quality result:

    python training/train.py --smoke-test --data-dir training/data/processed --checkpoint-dir training/smoke-checkpoints

The smoke-test data still needs to contain more than 2,049 tokens in both splits. If your raw sample is smaller, add a few lines of harmless sample text.

## 5. Launch real 1B pretraining

Example for an 8-GPU host:

    torchrun --standalone --nproc_per_node=8 training/train.py --data-dir training/data/processed --config training/config.json --checkpoint-dir training/checkpoints

The defaults are intentionally conservative: one sequence per micro-batch, 16 gradient accumulation steps, 2,048 tokens per sequence, BF16 mixed precision and FSDP full sharding. Tune these only after measuring memory use and throughput. Training for the configured 100,000 steps is a long-running job; do not start it until the corpus, GPU budget and checkpoint storage are ready.

The script evaluates held-out token loss and saves the best full model checkpoint. Token loss/perplexity measures language-model fit; it does **not** establish mathematical correctness. Add a separately curated, held-out maths benchmark before making claims about tutor quality.

## 6. Generate a completion from a saved checkpoint

    python training/generate.py --checkpoint training/checkpoints/mathmentor-1b-step-000001000.pt --tokenizer training/checkpoints/tokenizer.json --prompt "Explain why the derivative of x squared is 2x."

The tokenizer and checkpoint must come from the same run. The script loads a full state-dict checkpoint on one device; inference memory and speed still depend on the available GPU/CPU. This is not integrated into the static website.

## Files

- model.py — transformer architecture, parameter accounting and autoregressive generation.
- prepare_data.py — tokenizer training and corpus tokenization.
- prepare_conversation_data.py — validates and normalizes ChatML-style SFT seed examples.
- test_conversation_data.py — standard-library tests for uploaded conversation data.
- train.py — FSDP/BF16 pretraining loop, evaluation and checkpointing.
- generate.py — checkpoint inference.
- config.json — model/training defaults.
- data/raw/ — place licensed source text here.
- data/processed/ — generated token streams and tokenizer.
- checkpoints/ — generated model weights; excluded from Git.

## Honest status

The code defines a real approximately 1B-parameter model architecture and a from-scratch training pipeline. No full 1B pretraining has been performed by this repository change, and there is currently no trained 1B checkpoint. Do not describe it as trained until a real run completes and held-out tests have been reported.


**Conversation dataset note:** The five-example JSONL file is separate from raw text pretraining and is not automatically passed to the 1B trainer. Run `python training/prepare_conversation_data.py` to validate and export it for a future supervised fine-tuning stage. Health-adjacent examples are flagged for human review. This does not create model weights.\n\n## 7. Single-GPU T4 experiment (small model, not the 1B model)

For a Colab T4, use the separate `config.t4.json` profile. It defines a roughly 30-million-parameter experiment (8,192-token vocabulary, width 512, 6 layers, 8 heads and 512-token context). This is useful for testing the training loop and learning from a small corpus; it is **not** the 1B model and cannot be presented as a trained 1B checkpoint.

Prepare the tokenizer with the matching vocabulary size:

    python training/prepare_data.py --vocab-size 8192

Then run the single-GPU profile:

    python training/train.py --allow-single-process --config training/config.t4.json --data-dir training/data/processed --checkpoint-dir training/t4-checkpoints

Keep the corpus legally usable and sufficiently varied. The preparation script currently requires more than 2,049 tokens in both splits. A tiny or repetitive corpus only tests the pipeline and will not produce a capable tutor. Start with a short run and monitor GPU RAM before increasing steps or context length. Colab sessions can disconnect, so download or separately back up any checkpoint you want to keep.

This profile does not alter the default 1B configuration, does not update the live website, and does not mean the 1B model has been trained.


## 8. Run the connected SFT data pipeline

The three SFT data tools are connected by one command. From the repository root:

    python training/run_sft_data_pipeline.py

To include datasets stored elsewhere, repeat `--extra`:

    python training/run_sft_data_pipeline.py --extra /path/to/math_data.jsonl.gz --extra /path/to/general_chat.jsonl

The command runs these stages in order:

1. `audit_sft_quality.py` writes aggregate source diagnostics to `source_quality_audit.json`.
2. `prepare_all_sft.py` validates ChatML records, removes exact conversation duplicates, and creates deterministic train/validation/test splits.
3. `validate_sft_splits.py` checks the generated splits and detects repeated first-user prompts crossing split boundaries.

Useful options include `--repo-data`, `--output-dir`, `--seed`, `--validation-ratio`, `--test-ratio`, and `--min-train`. Run `python training/run_sft_data_pipeline.py --help` for the full list.

The pipeline stops if preparation or split validation fails. The source audit is diagnostic: short answers and missing metadata are review flags, not automatic proof that an example is bad. All source files remain unchanged. Inspect `source_quality_audit.json` and the generated `manifest.json` before using the splits.

These tools perform structural checks and split isolation only. They do not verify factual correctness, licensing, semantic quality, or model performance, and they do not start model training.

### Pipeline integration test

Run the end-to-end test locally with Python 3.11 or newer:

    python -m unittest training.test_sft_data_pipeline -v

It creates a temporary 120-example dataset, includes one intentional duplicate, runs all three pipeline stages, and checks that the duplicate is removed and all three splits are produced. It does not use or modify your real training data. GitHub Actions also runs this test when training files or the workflow change.

## 9. Practical assistant fine-tuning with QLoRA

For the current broad-assistant training goal, use the separate pretrained-model workflow rather than trying to create a capable assistant from scratch with the custom 1B architecture:

- Base model: `Qwen/Qwen3-0.6B`.
- Method: 4-bit QLoRA with assistant-only loss masking.
- Dataset: committed broad SFT sources (15,060 raw JSONL records across 18 files) plus the separate 100-example compressed math batch. Optional user datasets can be supplied in Colab.
- Data preparation: `run_sft_data_pipeline.py` audits sources, deduplicates, creates train/validation/test splits, and checks prompt leakage.
- Training orchestration: `run_lora_batches.py` carries adapter weights across resumable batches and fingerprints the dataset/settings before resuming.
- Evaluation: `evaluate_lora.py` scores the untouched test split and generates a small qualitative prompt suite.

Open [`run_lora_colab_ready.ipynb`](run_lora_colab_ready.ipynb) in Google Colab, select a CUDA GPU runtime, and run the cells in order. The notebook saves prepared data, progress, and adapter checkpoints to Google Drive. The two extra user-uploaded sources are optional; the committed repository datasets can be trained without them.

Local setup and commands are documented in [`README_LORA.md`](README_LORA.md). A CPU-only CI preflight confirms data structure and prints a full batch dry-run; it does not download the base model, use a GPU, or produce adapter weights.

**Important:** the QLoRA adapter does not replace the existing SmolLM2-135M browser model. Model conversion, browser compatibility, Android memory/speed testing, and app integration remain separate release tasks. Do not describe MathMentor as fine-tuned until a real CUDA run completes and the resulting adapter has been evaluated.
