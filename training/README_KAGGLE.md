# MathMentor QLoRA on Kaggle

## Setup

1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and create a notebook.
2. In Notebook settings, set **Accelerator = GPU**. Internet access must be enabled to clone the public repository and download the Hugging Face base model.
3. Create a **private Kaggle Dataset** containing either the single supplied `mathmentor_two_uploaded_sources.zip` archive or the two raw files:
   - `mathmentor_verified_unique_sft.jsonl.gz`
   - `all_purpose_natural_training_data(1).jsonl`
4. Attach that dataset to the notebook using **Add Input**.
5. Open `training/run_lora_kaggle.ipynb` from this repository in Kaggle (or import the notebook file), then run cells in order.

The notebook checks CUDA before installing dependencies and again afterward. It searches recursively under `/kaggle/input` for the two exact filenames. If only the ZIP is attached, it safely extracts the archive to the working directory and verifies both files. If either source is missing or duplicated, it stops instead of silently training on incomplete data.

## Outputs

- Combined, deduplicated splits: `/kaggle/working/MathMentor/combined_sft/`
- Checkpoints and final LoRA adapter: `/kaggle/working/MathMentor/checkpoints/qwen3-0.6b-qlora/`

Use **Save Version → Save & Run All** to preserve outputs. Free GPU quotas and session availability are controlled by Kaggle and are not guaranteed.

## Limits

- The notebook does not log into Kaggle or activate the user's GPU account.
- The pipeline performs exact conversation deduplication, not semantic deduplication.
- Training creates a Qwen3-0.6B LoRA adapter; it does not replace or deploy the live MathMentor model.
- The current browser runtime uses SmolLM2-135M. Export/conversion, Android/browser performance testing, and application integration remain separate tasks.
- Automated validation and smoke tests do not prove factual accuracy, subject mastery, or safety.

## Automatic private Kaggle checkpoint backups

The training script now supports uploading the latest adapter after every completed 500-example batch. It uses the existing private Kaggle Dataset created for MathMentor backups.

1. Attach the private credentials dataset to the notebook and configure `~/.kaggle/kaggle.json` as described in the notebook setup. Never print or commit this file.
2. Create the backup dataset once with `kaggle datasets create`, then keep its local `dataset-metadata.json` in `/kaggle/working/mathmentor-checkpoint-backups/`.
3. Pull the latest feature branch. The trainer uses `training/backup_kaggle_adapter.py` to upload each completed adapter as `latest/final_adapter` with a manifest. Each Kaggle dataset version keeps a recoverable snapshot; the current version contains only the latest adapter to avoid accumulating duplicate copies in the active dataset.
4. Pass `--kaggle-backup-dir /kaggle/working/mathmentor-checkpoint-backups` to `training/train_lora.py`. The trainer will stop before the next batch if the upload fails.
5. After a runtime reset, attach the private backup dataset (or use the Kaggle CLI to download its latest version), then run `training/restore_kaggle_adapter.py --dataset-id OWNER/SLUG`. It downloads the latest adapter and prints the next batch index. Resume using that adapter path and batch index.

Example training command (use `--no-4bit` if bitsandbytes is not working):

```bash
python training/train_lora.py \
  --data-dir /kaggle/working/MathMentor/combined_sft \
  --output-dir /kaggle/working/MathMentor/checkpoints/qwen3-0.6b-qlora \
  --batch-size 500 \
  --batch-index 0 \
  --num-train-epochs 1 \
  --max-length 512 \
  --learning-rate 1e-4 \
  --no-4bit \
  --kaggle-backup-dir /kaggle/working/mathmentor-checkpoint-backups
```

Important: backups contain adapter weights and a manifest, not the optimizer state. Optimizer state restarts between batches. Always verify the backup upload reports `BACKUP CONFIRMED` before starting another batch. The first batch must also be backed up before proceeding.
