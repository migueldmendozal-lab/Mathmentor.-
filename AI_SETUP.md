# MathMentor Local AI Setup

MathMentor is designed to be local-first. It does not require a paid AI API key.

## How answers are produced

The chat answer path checks several on-device systems before asking the generative model to respond:

1. Natural conversation handling for common greetings, thanks, introductions, and capability questions.
2. Existing built-in mathematics and physics solvers for supported calculations and explanations.
3. Curated subject knowledge libraries already bundled with MathMentor, including structured concepts, application methods, misconceptions, and worked examples.
4. The on-device language model for questions that are not covered by a direct local rule or curated entry.

The knowledge routing is a deterministic retrieval layer. It is not additional neural-network training and it cannot guarantee an answer for every possible question. The generative model is still small, so complex reasoning and specialist answers need testing and may be incorrect.

## On-device language model

- Runtime: Transformers.js with ONNX Runtime WebAssembly.
- Model: `onnx-community/SmolLM2-135M-Instruct-ONNX`.
- Quantization: 4-bit (q4), approximately 181 MB for the main model file.
- The first load needs an internet connection to download the model and runtime.
- Browser caching is enabled when supported. After the files are cached, text generation runs in the browser on the device.
- CPU/WASM mode is selected for compatibility. Older or low-memory phones may be slow or may not have enough memory to load the model.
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

This is only a controlled configuration hook. It does not convert or load a Hugging Face PEFT adapter by itself. A QLoRA adapter must first be merged/exported into a Transformers.js-compatible ONNX model, then tested for browser support, memory use, generation quality, and Android performance. Keep the default SmolLM2 model active until those checks pass.
