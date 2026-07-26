"""SQLite persistence: sessions, conversations, feedback.

Uses parameterized queries throughout to avoid injection.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

from config import config

logger = logging.getLogger(__name__)


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row factory set to dict-style rows."""
    conn = sqlite3.connect(config.DATABASE_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they do not exist."""
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT UNIQUE NOT NULL,
                profile_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_active TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user','bot')),
                message TEXT NOT NULL,
                sources_json TEXT,
                timestamp TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_conv_session
                ON conversations(session_id, id);

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                rating INTEGER CHECK(rating BETWEEN 1 AND 5),
                comment TEXT,
                timestamp TEXT NOT NULL
            );
            """
        )
    logger.info("Database initialized at %s", config.DATABASE_PATH)


def create_session(profile: Dict[str, Any]) -> str:
    """Create a new session row and return its UUID."""
    session_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, profile_json, created_at, last_active) "
            "VALUES (?, ?, ?, ?)",
            (session_id, json.dumps(profile, ensure_ascii=False), now, now),
        )
    return session_id


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Return session row (with profile as dict) or None."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT session_id, profile_json, created_at, last_active "
            "FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "session_id": row["session_id"],
        "profile": json.loads(row["profile_json"]),
        "created_at": row["created_at"],
        "last_active": row["last_active"],
    }


def touch_session(session_id: str) -> None:
    """Update last_active timestamp."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET last_active = ? WHERE session_id = ?",
            (datetime.utcnow().isoformat(), session_id),
        )


def update_profile(session_id: str, profile: Dict[str, Any]) -> None:
    """Overwrite the profile for an existing session."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE sessions SET profile_json = ?, last_active = ? WHERE session_id = ?",
            (
                json.dumps(profile, ensure_ascii=False),
                datetime.utcnow().isoformat(),
                session_id,
            ),
        )


def save_message(
    session_id: str,
    role: str,
    message: str,
    sources: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Store one message (user or bot). `sources` is JSON-serialised."""
    if role not in ("user", "bot"):
        raise ValueError(f"invalid role: {role}")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conversations (session_id, role, message, sources_json, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                session_id,
                role,
                message,
                json.dumps(sources or [], ensure_ascii=False),
                datetime.utcnow().isoformat(),
            ),
        )


def get_conversation_history(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Return chronologically ordered messages for a session (oldest first)."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT role, message, sources_json, timestamp "
            "FROM conversations WHERE session_id = ? "
            "ORDER BY id ASC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [
        {
            "role": r["role"],
            "message": r["message"],
            "sources": json.loads(r["sources_json"] or "[]"),
            "timestamp": r["timestamp"],
        }
        for r in rows
    ]


def clear_conversation(session_id: str) -> None:
    """Delete all messages for a session (used by the Reset button)."""
    with get_conn() as conn:
        conn.execute(
            "DELETE FROM conversations WHERE session_id = ?", (session_id,)
        )


def save_feedback(session_id: str, rating: int, comment: str = "") -> None:
    """Persist user feedback (1-5 rating with optional comment)."""
    if not 1 <= rating <= 5:
        raise ValueError("rating must be 1..5")
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO feedback (session_id, rating, comment, timestamp) "
            "VALUES (?, ?, ?, ?)",
            (session_id, rating, comment[:1000], datetime.utcnow().isoformat()),
        )
