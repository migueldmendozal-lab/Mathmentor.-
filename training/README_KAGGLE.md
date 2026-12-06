# MathMentor on Kaggle — inference only

> **The old QLoRA/SFT workflow is retired for the current MathMentor direction. Do not run `run_lora_kaggle.ipynb`, `run_sft_data_pipeline.py`, or `run_lora_batches.py` for the active app.**

MathMentor is moving away from training on prewritten user/assistant answer pairs. The current architecture uses an already-pretrained instruction model to generate each response, with deterministic calculation tools for supported mathematics and physics tasks. Retrieved subject material may support an answer as reference context; it is not returned as a stored answer.

## Use the inference notebook

Open [`mathmentor_reasoning_kaggle.ipynb`](mathmentor_reasoning_kaggle.ipynb) in Kaggle.

1. Select a GPU accelerator and enable Internet.
2. Run the setup and model-loading cells.
3. Enter your own question in the final cell. The notebook performs inference only.
4. No Kaggle Dataset, Q&A JSONL, API token, or training data is required.

The notebook uses the same small instruction-model family as the browser runtime for a GPU-assisted inference check. It does not train weights and it does not deploy or replace the browser model.

## Active app architecture

- **Language generation:** the local instruction model composes a new response for the current conversation.
- **Math and physics:** deterministic solvers calculate supported tasks; their results are supplied to the language model as tool evidence.
- **Subject references:** retrieved notes are injected as supporting context. The chat path does not return stored worked examples or lesson text as the final answer.
- **Conversation:** recent turns are included for context.
- **Honesty:** when the model cannot load, the app reports the failure rather than disguising a stored response as generated output.

## Legacy training files

The repository retains the old SFT/QLoRA scripts and datasets for audit/history, but they are not part of the active workflow. Do not upload the old duplicate general dataset or the optional SFT dataset to continue this new path. Existing Kaggle uploads can remain attached; the new notebook does not read them.

## Limitations

The current browser model is small and runs locally, so its open-domain knowledge and reasoning are limited. The calculation tools only handle the problem types implemented in the app. A retrieval match is not proof that a retrieved statement is correct. The Kaggle notebook checks inference, not mathematical accuracy, and does not build an Android APK or deploy a new model.
