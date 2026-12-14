"""SQLite storage for conversations, feedback, and explicitly approved knowledge."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any


class LearningStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or os.getenv("MATHMENTOR_DB", "./data/mathmentor_learning.db")
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER,
                    rating TEXT NOT NULL CHECK(rating IN ('good','bad')),
                    correction TEXT NOT NULL DEFAULT '',
                    approved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                );
                CREATE TABLE IF NOT EXISTS knowledge (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    approved INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_knowledge_approved ON knowledge(approved);
            """)

    def save_conversation(self, user_text: str, assistant_text: str, model: str) -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO conversations(user_text, assistant_text, model) VALUES(?,?,?)",
                (user_text, assistant_text, model),
            )
            return int(cur.lastrowid)

    def save_feedback(self, conversation_id: int | None, rating: str, correction: str = "", approved: bool = False) -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO feedback(conversation_id,rating,correction,approved) VALUES(?,?,?,?)",
                (conversation_id, rating, correction, int(approved)),
            )
            feedback_id = int(cur.lastrowid)
            if approved and correction.strip():
                row = db.execute(
                    "SELECT user_text FROM conversations WHERE id=?",
                    (conversation_id,),
                ).fetchone() if conversation_id else None
                question = row["user_text"] if row else ""
                db.execute(
                    "INSERT INTO knowledge(question,content,source,approved) VALUES(?,?,?,1)",
                    (question, correction.strip(), f"feedback:{feedback_id}"),
                )
            elif approved and rating == "good" and conversation_id:
                row = db.execute(
                    "SELECT user_text,assistant_text FROM conversations WHERE id=?",
                    (conversation_id,),
                ).fetchone()
                if row:
                    db.execute(
                        "INSERT INTO knowledge(question,content,source,approved) VALUES(?,?,?,1)",
                        (row["user_text"], row["assistant_text"], f"approved-answer:{feedback_id}"),
                    )
            return feedback_id

    def add_knowledge(self, content: str, question: str = "", source: str = "manual") -> int:
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO knowledge(question,content,source,approved) VALUES(?,?,?,1)",
                (question.strip(), content.strip(), source),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        import re
        return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower())}

    def retrieve(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        query_tokens = self._tokens(query)
        if not query_tokens:
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT id,question,content,source,created_at FROM knowledge WHERE approved=1"
            ).fetchall()
        ranked = []
        for row in rows:
            text = f"{row['question']} {row['content']}"
            tokens = self._tokens(text)
            overlap = len(query_tokens & tokens)
            if overlap:
                score = overlap / max(1, len(query_tokens))
                ranked.append((score, dict(row)))
        ranked.sort(key=lambda item: (item[0], item[1]["id"]), reverse=True)
        return [item[1] for item in ranked[:limit]]

    def list_knowledge(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id,question,content,source,created_at FROM knowledge WHERE approved=1 ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(row) for row in rows]

    def export_approved(self) -> list[dict[str, Any]]:
        """Export only explicitly approved feedback as chat-style training records."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT c.user_text, c.assistant_text, f.rating, f.correction
                FROM feedback f
                JOIN conversations c ON c.id=f.conversation_id
                WHERE f.approved=1
                ORDER BY f.id
            """).fetchall()
        records = []
        for row in rows:
            answer = row["correction"].strip() or row["assistant_text"]
            records.append({
                "messages": [
                    {"role": "user", "content": row["user_text"]},
                    {"role": "assistant", "content": answer},
                ]
            })
        return records
