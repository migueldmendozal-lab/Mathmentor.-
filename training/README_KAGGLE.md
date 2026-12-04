# MathMentor QLoRA on Kaggle

## Open the prepared notebook

1. Open [MathMentor Kaggle notebook](run_lora_kaggle.ipynb) from this branch, or download/import the notebook into [Kaggle Notebooks](https://www.kaggle.com/code).
2. In Notebook Settings, choose **Accelerator = GPU** and enable **Internet**.
3. Run the notebook cells in order. The notebook checks CUDA before training, clones this branch, installs the training dependencies, prepares the repository SFT data, prints a dry-run batch plan, and then runs/resumes the QLoRA batches.
4. Optional: attach a **private Kaggle Dataset** containing both original user-uploaded sources (`mathmentor_verified_unique_sft.jsonl.gz` and `all_purpose_natural_training_data(1).jsonl`), or the archive `mathmentor_two_uploaded_sources.zip`. The repository already contains the main SFT corpus, so these extra files are not required.

Free GPU availability, quotas, session duration, and accelerator type are controlled by Kaggle and are not guaranteed. The notebook uses the project's conservative baseline: Qwen/Qwen3-0.6B, 4-bit QLoRA, one epoch, 512-token context, and sequential 500-example batches.

## Outputs and recovery

- Combined splits: `/kaggle/working/MathMentor/combined_sft/`
- Batch adapters and progress: `/kaggle/working/MathMentor/checkpoints/qwen3-0.6b-qlora/`
- Evaluation report: `/kaggle/working/MathMentor/evaluation/heldout_test_metrics.json`

The batch runner writes `training_progress.json` after each batch and carries adapter weights forward. If a session stops, preserve the notebook outputs with **Save Version** before leaving. After restoring the saved output folder in a later session, rerun setup and data preparation, then rerun the training cell; it reads the next batch from the progress file. The dataset fingerprints and training settings are checked before resuming. Optimizer state restarts between batches, so this is adapter-weight continuation rather than a full optimizer-state checkpoint.

Kaggle working storage is temporary until outputs are saved as a notebook version or copied to a persistent private Kaggle Dataset. Do not assume an unsaved runtime folder will survive a reset.

## Optional persistent private-dataset backups

For longer runs, the repository also includes `training/backup_kaggle_adapter.py` and `training/restore_kaggle_adapter.py`. They can publish each completed adapter to a private Kaggle Dataset and restore it after a runtime reset. This requires you to create the private backup Dataset and configure Kaggle API credentials securely in Kaggle (for example, via Kaggle Secrets). Never paste credentials into notebook cells, commit them, or print them. See the helper scripts' --help output for details.

## Important limitations

- The notebook does not sign in to Kaggle, enable your GPU, create private datasets, or manage your Kaggle account. Those steps require your own Kaggle account.
- The pipeline removes exact duplicate conversations; this does not guarantee semantic uniqueness or factual accuracy.
- Training creates a Qwen3-0.6B LoRA adapter; it does not train the custom 1B architecture from scratch and does not replace or deploy the live MathMentor model.
- The current browser runtime uses SmolLM2-135M. Export/merge, conversion to a browser-compatible ONNX model, Android/browser performance testing, and application integration remain separate tasks.
- Held-out token loss/perplexity and smoke tests do not prove maths accuracy, subject mastery, factuality, or safety. Review outputs before deployment.

## Local GPU training

See [README_LORA.md](README_LORA.md) for the equivalent local commands and the full QLoRA pipeline description.
