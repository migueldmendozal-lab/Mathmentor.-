# MathMentor Local AI Setup

MathMentor is designed to be local-first. It does not require a paid AI API key.

## How answers are produced

The active chat uses five logical agent roles. They share one browser-local language model; they are stages in the same pipeline, not five separate models:

1. **Router Agent** identifies the likely subject and request type, then selects specialists when usable evidence is available.
2. **Knowledge Agent** retrieves relevant curated subject notes as supporting context. It does not return a stored lesson as the final answer.
3. **Math & Physics Agent** calls the existing deterministic local solvers for supported calculations. If no tool produces a usable result, it does not invent one.
4. **Reasoning Agent** uses the on-device language model to compose a fresh response from the user's message, recent conversation, and available evidence.
5. **Verification Agent** checks that the generated response is non-empty and preserves deterministic variable assignments from a local calculation. This is a calculation-consistency check, not an independent fact-check of every sentence.

The Router can skip the Knowledge or Math & Physics Agent when no relevant evidence is found. The Reasoning Agent still generates the response. No separate model is loaded for each role.

Curated knowledge routing is deterministic retrieval, not additional neural-network training. It cannot guarantee an answer for every possible question. The generative model is still small, so complex reasoning and specialist answers need testing and may be incorrect.

## On-device language model

- Runtime: Transformers.js with ONNX Runtime WebAssembly.
- Model: `onnx-community/SmolLM2-135M-Instruct-ONNX`.
- Quantization: 4-bit (q4), approximately 181 MB for the main model file.
- The first load needs an internet connection to download the model and runtime.
- Browser caching is enabled when supported. After the files are cached, text generation runs in the browser on the device.
- WebGPU is attempted when the browser exposes a compatible adapter; model initialization falls back to CPU/WASM if it is unavailable or fails. Older or low-memory phones may be slow or may not have enough memory to load the model.
- Model loading runs in parallel with question routing, so subject and intent analysis do not add a second wait after model initialization.
- Inference is serialized to avoid overlapping model runs and unnecessary memory pressure on phones.
- Generation uses at most the latest 4 chat messages, with each message capped at 450 characters. Retrieved knowledge sent to the model is capped at 1,800 characters.
- Normal replies are capped at 96 new tokens; explicit detailed requests are capped at 160 new tokens.
- A 90-second generation timeout reports a recoverable error instead of leaving the chat in an endless thinking state. If inference times out or a previous run remains active, reload the page before retrying because the underlying browser inference may still be finishing.
- The system prompt is shorter so less of the model's limited context is spent on repeated instructions.
- Prompts and conversation messages are not sent to an AI provider by this local chat path.

## Backend

The Vercel API contains stateless application tools only:

- `GET /api/health` reports the local-first app/backend configuration.
- `POST /api/math` evaluates basic arithmetic expressions with a safe parser (no `eval`).
- `POST /api/chat` is disabled and returns HTTP 410 so older clients cannot silently call a former cloud AI endpoint.

The maths and health endpoints are hosted serverless endpoints and need an internet connection while using the deployed site. The language model and curated local answer routing run in the browser.

## Current limitations

- The current language model has 135 million parameters and will not match ChatGPT or a larger specialist model.
- Subject libraries are curated and pattern-based. They cover many topics but are not an exhaustive encyclopedia of every discipline or question.
- Advanced and research-level answers can be incomplete or wrong. Check important results against reliable textbooks, papers, or qualified professionals.
- This local chat path does not currently browse the web or provide live facts.
- Worksheet-photo understanding is not connected to the local language model yet; the chat should ask the user to type or describe the problem.
- A reminder stored locally can appear in the app, but dependable notifications while the browser is closed require additional platform support and must not be promised until tested.

No paid AI service or API key is required for the local language-model path. The initial model download uses internet data and device storage.

## Controlled model switching

`ai/local-ai.js` now accepts an optional `window.MATHMENTOR_MODEL_CONFIG` object set before the local AI script loads. Supported fields are `id`, `label`, `dtype`, and `downloadSize`; model IDs/labels/size text must be non-empty strings, and `dtype` is restricted to `q4`, `q4f16`, `q8`, `fp16`, or `fp32`. Invalid or missing values fall back to the current SmolLM2 defaults. The selected config is exposed as `window.MathMentorLocalAI.modelConfig` for diagnostics.

A larger optional quality model is available as `onnx-community/SmolLM2-360M-Instruct-ONNX`; its q4f16 ONNX weight file is about 272 MB, compared with the current model's approximately 181 MB. It may need substantially more RAM and can be slower on a phone, so it is not the default and must be benchmarked on the target Android device before use. The current fast default remains `onnx-community/SmolLM2-135M-Instruct-ONNX`.

This is only a controlled configuration hook. It does not convert or load a Hugging Face PEFT adapter by itself. A QLoRA adapter must first be merged/exported into a Transformers.js-compatible ONNX model, then tested for browser support, memory use, generation quality, and Android performance. Keep the default SmolLM2 model active until those checks pass.
