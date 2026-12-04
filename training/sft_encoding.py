"""Dependency-light encoding helpers for assistant-only supervised fine-tuning."""
from __future__ import annotations

from collections.abc import Mapping


def encode_conversation(messages, tokenizer, max_length: int) -> dict:
    """Encode a chat template while masking every non-assistant token from loss."""
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Each record must contain at least a user and assistant message.")
    if max_length < 2:
        raise ValueError("max_length must be at least 2.")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"Message {index} must be an object.")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"Message {index} has an unsupported role.")
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError(f"Message {index} must have non-empty text content.")
        if message["role"] == "system" and index != 0:
            raise ValueError("A system message, when present, must be first.")

    dialogue = [message["role"] for message in messages if message["role"] != "system"]
    if (
        not dialogue
        or dialogue[0] != "user"
        or dialogue[-1] != "assistant"
        or any(
            role != ("user" if index % 2 == 0 else "assistant")
            for index, role in enumerate(dialogue)
        )
    ):
        raise ValueError("Conversation must alternate user/assistant and end with assistant.")

    # Qwen3 can open an implicit thinking block; disable it for both forms so
    # the generated assistant prefix exactly matches the full conversation.
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True,
        enable_thinking=False,
    )
    full_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        enable_thinking=False,
    )
    # Hugging Face returns BatchEncoding (a Mapping), not a plain dict.
    # Iterating it yields field names such as "input_ids", not token IDs.
    if isinstance(prompt_ids, Mapping):
        prompt_ids = prompt_ids["input_ids"]
    if isinstance(full_ids, Mapping):
        full_ids = full_ids["input_ids"]
    prompt_ids = list(prompt_ids)
    full_ids = list(full_ids)

    if not full_ids or full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template did not produce a matching assistant prefix.")

    # Keep the END of the sequence when truncating. This preserves assistant
    # answer tokens even when a long conversation prompt exceeds max_length.
    start = max(0, len(full_ids) - max_length)
    input_ids = full_ids[start:]
    labels = [
        -100 if absolute_index < len(prompt_ids) else token
        for absolute_index, token in enumerate(input_ids, start=start)
    ]
    if not input_ids or all(token == -100 for token in labels):
        raise ValueError("No assistant target tokens remain; increase --max-length.")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }
