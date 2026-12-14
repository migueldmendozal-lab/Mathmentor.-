"""MathMentor self-learning API. Run with: uvicorn main:app --reload --port 8787"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from engine import LocalAI
from store import LearningStore

load_dotenv()
store = LearningStore()
ai = LocalAI(store)

app = FastAPI(title="MathMentor Self-Learning Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5500", "http://127.0.0.1:5500"],
    allow_origin_regex=r"https://[a-zA-Z0-9-]+\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    history: list[dict[str, str]] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    conversation_id: int | None = None
    rating: Literal["good", "bad"]
    correction: str = Field(default="", max_length=12000)
    approve_for_learning: bool = False


class KnowledgeRequest(BaseModel):
    question: str = Field(default="", max_length=4000)
    content: str = Field(min_length=1, max_length=12000)


@app.get("/health")
def health():
    return {"status": "ok", "model": ai.model, "provider": "ollama-local"}


@app.post("/chat")
def chat(body: ChatRequest):
    try:
        answer = ai.chat(body.message.strip(), body.history)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    conversation_id = store.save_conversation(body.message.strip(), answer, ai.model)
    return {"conversation_id": conversation_id, "answer": answer, "model": ai.model}


@app.post("/feedback")
def feedback(body: FeedbackRequest):
    if body.approve_for_learning and body.rating == "bad" and not body.correction.strip():
        raise HTTPException(status_code=422, detail="Provide a correction before approving a bad answer.")
    feedback_id = store.save_feedback(
        body.conversation_id, body.rating, body.correction,
        approved=body.approve_for_learning,
    )
    return {"feedback_id": feedback_id, "saved": True, "learned_from_feedback": bool(body.approve_for_learning)}


@app.get("/memory")
def memory():
    return {"items": store.list_knowledge()}


@app.post("/memory")
def add_memory(body: KnowledgeRequest):
    item_id = store.add_knowledge(body.content, body.question, source="manual-approved")
    return {"id": item_id, "saved": True}


@app.get("/training/export.jsonl")
def export_training_jsonl():
    records = store.export_approved()
    body = "\\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    if body:
        body += "\\n"
    return Response(
        content=body,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="mathmentor-approved-training.jsonl"'},
    )


@app.get("/training/export")
def export_training():
    records = store.export_approved()
    return JSONResponse({
        "count": len(records),
        "format": "chat-messages-jsonl-compatible",
        "records": records,
        "note": "Only feedback explicitly approved for learning is exported. Review before training.",
    })


@app.get("/")
def root():
    return {
        "name": "MathMentor Self-Learning Engine",
        "docs": "/docs",
        "health": "/health",
        "learning_loop": "conversation -> feedback -> approved memory -> reviewed training export",
    }
