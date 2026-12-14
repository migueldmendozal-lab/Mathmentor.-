# MathMentor Self-Learning Engine

A local-first learning layer for MathMentor / DeepMath. It uses a local Ollama model for generation, SQLite for persistent memory, and explicit user feedback to improve future answers.

## What "self-learning" means here

This first version has two learning levels:

1. **Immediate learning (memory/RAG):** approved corrections and useful answers are saved in SQLite. Relevant notes are retrieved for later questions and supplied to the model as reference context.
2. **Model learning (fine-tuning):** explicitly approved feedback can be exported as chat-format JSONL. You review the export and use it in a separate LoRA training run. The model does not silently rewrite its own weights.

This separation prevents one incorrect answer, malicious prompt, or random conversation from corrupting the model.

## Requirements

- Python 3.10+
- Ollama installed and running
- A local model that fits your device. Default: `qwen3:0.6b`. If that model tag is unavailable in your Ollama library, set `OLLAMA_MODEL` to a model you have installed.

## Run locally

### Windows PowerShell

```powershell
cd self_learning
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull qwen3:0.6b
ollama serve
```

Open a second terminal:

```powershell
cd self_learning
.\.venv\Scripts\Activate.ps1
uvicorn main:app --host 127.0.0.1 --port 8787 --reload
```

### Linux / macOS

```bash
cd self_learning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen3:0.6b
ollama serve
```

In another terminal, run:

```bash
cd self_learning
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8787 --reload
```

After the API is running, import the first approved mathematics knowledge pack once:

```bash
python seed_foundations.py
```

This stores the summarized six-page source in the local SQLite memory database. It does not fine-tune model weights. The source notes mark chapters that were only listed in the screenshots as not yet supplied.

API docs: http://127.0.0.1:8787/docs

## API

- `GET /health` — checks the API process and configured model name.
- `POST /chat` — generates a response with local Ollama and retrieves relevant approved memories.
- `POST /feedback` — records good/bad feedback. Set `approve_for_learning: true` only after reviewing the response or correction.
- `GET /memory` — lists approved knowledge.
- `POST /memory` — manually adds a note you have reviewed.
- `GET /training/export` — returns approved training records as JSON.
- `GET /training/export.jsonl` — downloads approved chat-format JSONL for a later fine-tuning workflow.

Example chat request:

```json
{"message":"Explain why the derivative of x^2 is 2x."}
```

Example correction:

```json
{
  "conversation_id": 1,
  "rating": "bad",
  "correction": "The corrected explanation goes here.",
  "approve_for_learning": true
}
```

## Frontend integration

The MathMentor tutor now tries `http://127.0.0.1:8787/chat` first for persistent memory and approved feedback. If the local backend is not running, it falls back to the existing in-browser model. Start this backend on the same device as the browser to enable persistent learning. For a custom hosted domain, add it to the CORS allowlist in `main.py`.

Send a POST request to `http://127.0.0.1:8787/chat` with JSON `{ "message": "...", "history": [] }`. The response contains `conversation_id`, `answer`, and `model`. Keep the conversation ID so the UI can send feedback later.

Do not put API keys in browser code. This local backend needs no paid API key.

## Important limitations

- This is a learning/memory system, not an autonomous AGI.
- Retrieval uses lightweight token overlap; it is simple and dependency-free, not semantic embeddings yet.
- The backend intentionally returns an error if Ollama is unavailable. It does not pretend to answer using a canned fallback.
- Feedback is not trusted automatically. Only records explicitly approved by the user enter the learning memory or training export.
- Review training data before fine-tuning. Keep backups and evaluate a candidate model before replacing the current model.
- The configured model must fit available RAM/VRAM. A small local model may still make reasoning mistakes.
