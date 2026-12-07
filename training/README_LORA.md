# MathMentor QLoRA fine-tuning

> **LEGACY WORKFLOW — DO NOT RUN FOR THE ACTIVE APP.** This document describes supervised fine-tuning on prepared assistant-response records. MathMentor now uses pretrained-model inference, dynamic response composition, local calculation tools, and reference retrieval as context. Use [README_KAGGLE.md](README_KAGGLE.md) for the current inference-only workflow. The SFT corpus and scripts remain in the repository for historical reference only.


This pipeline fine-tunes **Qwen/Qwen3-0.6B** using 4-bit QLoRA. It combines the repository's broad SFT collection, math-tutoring supplements, and optional user-provided datasets.

The repository includes the **15,000-example broad SFT target corpus** as JSONL shards. A source check on the current branch counted **15,060 records across 18 JSONL files**, all with a valid messages-array structure, no malformed JSON, and no exact duplicate full conversations or repeated first prompts within the same domain. The additional 100-example compressed math batch is a separate repository file. These checks are structural; they do not prove factual correctness or semantic uniqueness.

Optional extra uploads:
- `mathmentor_verified_unique_sft.jsonl.gz` — the separately supplied math-tutoring dataset (expected to contain 4,596 records).
- `all_purpose_natural_training_data(1).jsonl` — the separately supplied general-assistant examples.

The duplicate `all_purpose_natural_training_data.jsonl` upload is intentionally not added a second time. The loader also removes exact duplicate full conversations across all sources.

The separate `mathmentor_educational_corpus.txt` is not automatically converted into SFT dialogues because it is unstructured learning prose rather than question/answer conversations; it can be used later for retrieval or converted and reviewed separately.

## What the pipeline does

1. Loads repository `.jsonl` and `.jsonl.gz` conversation datasets plus optional extra uploads.
2. Audits structure, removes exact duplicate conversations, and creates deterministic train/validation/test splits grouped by each conversation's first user prompt.
3. Fine-tunes Qwen3-0.6B with 4-bit QLoRA and assistant-only loss.
4. Saves each batch adapter, carries adapter weights forward to the next batch, and writes a resumable `training_progress.json`.
5. Evaluates up to 200 examples from the untouched held-out test split and generates a small qualitative prompt suite.

No GPU training happens when the data pipeline or dry-run is executed.

## Google Colab

Open [run_lora_colab_ready.ipynb](run_lora_colab_ready.ipynb) in Colab. Choose Runtime → Change runtime type → T4 GPU (or another CUDA GPU), run the notebook cells in order, and upload the two extra source files (individually or as one ZIP) when asked.

The notebook stores prepared splits, adapters, and progress in Google Drive. If a Colab session disconnects, reconnect, rerun the notebook setup and data-preparation cells, then rerun the training cell. The training cell reads `training_progress.json` and resumes from its recorded next batch. If the run reports that a batch adapter already exists, do not delete it blindly; inspect the progress file first.

## Local commands

Install dependencies in a CUDA-enabled Python environment:

    pip install -r training/requirements-lora.txt

Prepare the merged dataset (the repository's JSONL/JSONL.GZ files are discovered automatically):

    python training/prepare_all_sft.py \
      --extra /path/mathmentor_verified_unique_sft.jsonl.gz \
      --extra "/path/all_purpose_natural_training_data(1).jsonl" \
      --output-dir training/data/combined_sft

Before consuming a GPU, inspect the full batch plan without starting training:

    python training/run_lora_batches.py \
      --data-dir training/data/combined_sft \
      --output-dir outputs/mathmentor-qwen3-0.6b-lora \
      --batch-size 500 --dry-run

Start all batches:

    python training/run_lora_batches.py \
      --data-dir training/data/combined_sft \
      --output-dir outputs/mathmentor-qwen3-0.6b-lora \
      --batch-size 500 --num-train-epochs 1 --max-length 512

To continue from a completed adapter batch, use the `next_batch` value in `outputs/mathmentor-qwen3-0.6b-lora/training_progress.json`:

    python training/run_lora_batches.py \
      --data-dir training/data/combined_sft \
      --output-dir outputs/mathmentor-qwen3-0.6b-lora \
      --batch-size 500 --start-batch 1

The preceding batch adapter must remain in the output folder. The orchestrator automatically supplies it as `--resume-adapter`. It stops at the first failed batch and records the failed/next batch. The optimizer state restarts for each batch; adapter weights continue.

Evaluate the finished adapter against held-out data plus qualitative prompts:

    python training/evaluate_lora.py \
      --adapter outputs/mathmentor-qwen3-0.6b-lora/batch_000/final_adapter \
      --test-data training/data/combined_sft/test.jsonl \
      --max-test-examples 200

For a multi-batch run, use the final batch path printed in `training_progress.json`.

## Kaggle (free GPU option)

See [README_KAGGLE.md](README_KAGGLE.md) and open [run_lora_kaggle.ipynb](run_lora_kaggle.ipynb). Attach a private Kaggle Dataset containing the two optional source files, enable the GPU accelerator, and run the notebook cells in order. Free GPU availability and quotas are controlled by Kaggle.

## Important limitations

- A successful run creates a Qwen3-0.6B LoRA adapter, not a new from-scratch model.
- Automated checks do not guarantee factual accuracy, semantic uniqueness, or teaching quality.
- Held-out token loss/perplexity measures next-token fit, not factuality, maths accuracy, safety, or tutoring quality. Human review of model outputs is still required.
- The Qwen3 adapter is **not compatible** with the currently configured SmolLM2-135M browser runtime. Export/conversion to a browser-compatible ONNX model, real Android speed/memory tests, and app integration are still separate release steps. The current website continues using its existing SmolLM2 model until that work is completed and verified.
- Do not describe MathMentor as fine-tuned until the training notebook completes and a final adapter plus evaluation report exist.

References:
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers documentation](https://huggingface.co/docs/transformers/index)
