# MathMentor Local AI Setup

MathMentor is now local-first. It does not use Vercel AI Gateway or require an AI API key.

## On-device language model

- Runtime: Transformers.js with ONNX Runtime WebAssembly.
- Model: `onnx-community/SmolLM2-135M-Instruct-ONNX`.
- Quantization: 4-bit (q4), approximately 181 MB for the main model file.
- The first load needs an internet connection to download the model and runtime. The browser cache is used when supported.
- After the model is downloaded and cached, text generation runs in the browser on the device. Chat prompts are not sent to an AI provider.
- CPU/WASM mode is selected for compatibility. Older or low-memory phones may be slow or may not have enough memory to load the model.

## Backend

The Vercel API contains stateless application tools only:

- `GET /api/health` reports the local-first app/backend configuration.
- `POST /api/math` evaluates basic arithmetic expressions with a safe parser (no eval).
- `POST /api/chat` is disabled and returns HTTP 410 so older clients cannot silently call the former cloud AI gateway.

The math and health endpoints are hosted serverless endpoints, so those tools need an internet connection while using the deployed site. The language model itself runs in the browser.

## Limitations

The 135M-parameter model is small and will not match ChatGPT. It may make mistakes, especially on complex reasoning. MathMentor's built-in solvers should be preferred for supported calculations. The local model does not browse the web or interpret worksheet photos yet.

No API key, payment method, or paid AI service is required.
