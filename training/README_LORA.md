# MathMentor QLoRA fine-tuning

This pipeline prepares the repository's 15,000-example broad SFT collection, the smaller math-tutoring supplements already in the repository, and the two uploaded datasets:

- mathmentor_verified_unique_sft.jsonl.gz — 4,596 multi-turn math-tutoring records.
- all_purpose_natural_training_data(1).jsonl — 5 general-assistant records.

The duplicate all_purpose_natural_training_data.jsonl upload is intentionally not added a second time. The loader also removes exact duplicate full conversations across all sources.

The separate mathmentor_educational_corpus.txt is not automatically converted into SFT dialogues because it is unstructured learning prose rather than question/answer conversations; it can be used later for retrieval or converted and reviewed separately.

## What the pipeline does

1. Loads repository .jsonl and .jsonl.gz conversation datasets plus the two extra uploads.
2. Validates chat roles, removes exact duplicate conversations, and creates deterministic train/validation/test splits grouped by each conversation's first user prompt.
3. Fine-tunes Qwen/Qwen3-0.6B with 4-bit QLoRA and LoRA adapters. Loss is computed on assistant messages only.
4. Saves an adapter checkpoint. It does not automatically replace the current MathMentor browser model, export ONNX, or deploy the app.

## Kaggle (free GPU option)

See [README_KAGGLE.md](README_KAGGLE.md) and open [run_lora_kaggle.ipynb](run_lora_kaggle.ipynb). Attach a private Kaggle Dataset containing the two original uploaded files, enable the GPU accelerator, and run the notebook cells in order. The notebook writes prepared data and adapter checkpoints to `/kaggle/working/MathMentor`. Free GPU availability and quotas are controlled by Kaggle; no run is considered successful until the notebook completes and produces the adapter.

## Google Colab

Open run_lora_colab.ipynb in Colab. Choose Runtime → Change runtime type → T4 GPU (or another CUDA GPU), run the notebook cells in order, and upload mathmentor_two_uploaded_sources.zip when prompted. The notebook clones the feature branch, installs the training packages, prepares the combined dataset, trains, and stores outputs in Google Drive.

A GPU is required. The training script deliberately stops if CUDA is unavailable; CPU-only execution is not presented as completed fine-tuning.

## Local commands

    pip install -r training/requirements-lora.txt
    python training/prepare_all_sft.py --extra /path/mathmentor_verified_unique_sft.jsonl.gz --extra "/path/all_purpose_natural_training_data(1).jsonl" --output-dir training/data/combined_sft
    python training/train_lora.py --data-dir training/data/combined_sft --output-dir outputs/mathmentor-qwen3-0.6b-lora
    python training/evaluate_lora.py --adapter outputs/mathmentor-qwen3-0.6b-lora/final_adapter

## Important limitations

- Automated checks do not guarantee factual accuracy, semantic uniqueness, or teaching quality.
- Keep the held-out test set untouched for final evaluation. Evaluation loss is not the same as subject accuracy or safety evaluation.
- Inspect outputs for correctness, response quality, and regressions before considering integration.
- A Qwen3 adapter is not compatible with the currently configured SmolLM2-135M browser runtime. A separate export/conversion, device-speed test, and app integration step is required.

References:
- TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Qwen3-0.6B model: https://huggingface.co/Qwen/Qwen3-0.6B
