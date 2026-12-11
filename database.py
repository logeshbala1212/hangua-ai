"""SQLite database layer for HANGUA AI."""

from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "hangua.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("DATABASE_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection with foreign keys enabled."""
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Create all required tables and seed default user/settings."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, created_at);

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                original_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                extracted_text TEXT NOT NULL,
                preview_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                original_name TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                compressed_size INTEGER NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                format TEXT NOT NULL,
                ocr_text TEXT NOT NULL,
                ocr_engine TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )

        now = _utc_now()
        conn.execute(
            "INSERT OR IGNORE INTO users (username, created_at) VALUES (?, ?)",
            ("default_user", now),
        )

        default_settings = {
            "theme": "dark",
            "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "vision_model": os.getenv(
                "GROQ_VISION_MODEL", "qwen/qwen3.8-27b"
            ),
            "temperature": "0.7",
            "stream": "true",
        }
        for key, value in default_settings.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, now),
            )


def create_conversation(
    title: str = "New Chat", db_path: str | Path | None = None
) -> dict[str, Any]:
    conv_id = str(uuid.uuid4())
    now = _utc_now()
    clean_title = (title or "New Chat").strip()[:120] or "New Chat"
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (conv_id, clean_title, now, now),
        )
    return {
        "id": conv_id,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
        "messages": [],
    }


def list_conversations(
    search_query: str = "", db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    query = search_query.strip()
    with get_connection(db_path) as conn:
        if query:
            like = f"%{query}%"
            rows = conn.execute(
                """
                SELECT DISTINCT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    (SELECT COUNT(*) FROM messages m2 WHERE m2.conversation_id = c.id) AS message_count,
                    (SELECT m3.content FROM messages m3 WHERE m3.conversation_id = c.id ORDER BY m3.created_at DESC LIMIT 1) AS last_message
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.title LIKE ? OR m.content LIKE ?
                ORDER BY c.updated_at DESC
                """,
                (like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    (SELECT COUNT(*) FROM messages m2 WHERE m2.conversation_id = c.id) AS message_count,
                    (SELECT m3.content FROM messages m3 WHERE m3.conversation_id = c.id ORDER BY m3.created_at DESC LIMIT 1) AS last_message
                FROM conversations c
                ORDER BY c.updated_at DESC
                """
            ).fetchall()

    return [
        {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "message_count": row["message_count"],
            "last_message": (row["last_message"] or "")[:100],
        }
        for row in rows
    ]


def get_conversation(
    conversation_id: str, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        conv = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if conv is None:
            return None

        msgs = conn.execute(
            """
            SELECT id, conversation_id, role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (conversation_id,),
        ).fetchall()

    return {
        "id": conv["id"],
        "title": conv["title"],
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
        "messages": [dict(m) for m in msgs],
    }


def update_conversation_title(
    conversation_id: str, title: str, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    clean_title = title.strip()[:120]
    if not clean_title:
        return None
    now = _utc_now()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (clean_title, now, conversation_id),
        )
        if cur.rowcount == 0:
            return None
    return get_conversation(conversation_id, db_path)


def delete_conversation(
    conversation_id: str, db_path: str | Path | None = None
) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        return cur.rowcount > 0


def clear_all_conversations(db_path: str | Path | None = None) -> int:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM conversations")
        return cur.rowcount


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    msg_id = str(uuid.uuid4())
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (msg_id, conversation_id, role, content, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
    return {
        "id": msg_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "created_at": now,
    }


def get_message(
    message_id: str, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, conversation_id, role, content, created_at FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        return dict(row) if row else None


def update_message(
    message_id: str, content: str, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    now = _utc_now()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT conversation_id FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE messages SET content = ? WHERE id = ?",
            (content, message_id),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, row["conversation_id"]),
        )
    return get_message(message_id, db_path)


def delete_message(message_id: str, db_path: str | Path | None = None) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT conversation_id FROM messages WHERE id = ?",
            (message_id,),
        ).fetchone()
        if row is None:
            return False
        cur = conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_utc_now(), row["conversation_id"]),
        )
        return cur.rowcount > 0


def delete_messages_after(
    conversation_id: str,
    message_id: str,
    inclusive: bool = False,
    db_path: str | Path | None = None,
) -> int:
    with get_connection(db_path) as conn:
        anchor = conn.execute(
            "SELECT rowid FROM messages WHERE id = ? AND conversation_id = ?",
            (message_id, conversation_id),
        ).fetchone()
        if anchor is None:
            return 0
        op = ">=" if inclusive else ">"
        cur = conn.execute(
            f"DELETE FROM messages WHERE conversation_id = ? AND rowid {op} ?",
            (conversation_id, anchor["rowid"]),
        )
        return cur.rowcount


def save_document(
    *,
    filename: str,
    original_name: str,
    file_type: str,
    file_size: int,
    char_count: int,
    chunk_count: int,
    extracted_text: str,
    preview_text: str,
    doc_id: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    record_id = doc_id or str(uuid.uuid4())
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                id, filename, original_name, file_type, file_size,
                char_count, chunk_count, extracted_text, preview_text, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                filename,
                original_name,
                file_type,
                file_size,
                char_count,
                chunk_count,
                extracted_text,
                preview_text,
                now,
            ),
        )
    return {
        "id": record_id,
        "filename": filename,
        "original_name": original_name,
        "file_type": file_type,
        "file_size": file_size,
        "char_count": char_count,
        "chunk_count": chunk_count,
        "preview_text": preview_text,
        "created_at": now,
    }


def list_documents(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, original_name, file_type, file_size,
                   char_count, chunk_count, preview_text, created_at
            FROM documents
            ORDER BY created_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
    return dict(row) if row else None


def delete_document(doc_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    doc = get_document(doc_id, db_path)
    if doc is None:
        return None
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return doc


def save_image(
    *,
    filename: str,
    original_name: str,
    file_size: int,
    compressed_size: int,
    width: int,
    height: int,
    img_format: str,
    ocr_text: str,
    ocr_engine: str,
    image_id: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    record_id = image_id or str(uuid.uuid4())
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO images (
                id, filename, original_name, file_size, compressed_size,
                width, height, format, ocr_text, ocr_engine, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                filename,
                original_name,
                file_size,
                compressed_size,
                width,
                height,
                img_format,
                ocr_text,
                ocr_engine,
                now,
            ),
        )
    return {
        "id": record_id,
        "filename": filename,
        "original_name": original_name,
        "file_size": file_size,
        "compressed_size": compressed_size,
        "width": width,
        "height": height,
        "format": img_format,
        "ocr_text": ocr_text,
        "ocr_engine": ocr_engine,
        "created_at": now,
    }


def list_images(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, original_name, file_size, compressed_size,
                   width, height, format, ocr_text, ocr_engine, created_at
            FROM images
            ORDER BY created_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_image(image_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    return dict(row) if row else None


def delete_image(image_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    img = get_image(image_id, db_path)
    if img is None:
        return None
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
    return img


def get_settings(db_path: str | Path | None = None) -> dict[str, str]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return {row["key"]: row["value"] for row in rows}


def update_settings(
    updates: dict[str, str], db_path: str | Path | None = None
) -> dict[str, str]:
    allowed_keys = {"theme", "model", "vision_model", "temperature", "stream"}
    now = _utc_now()
    with get_connection(db_path) as conn:
        for key, value in updates.items():
            if key in allowed_keys:
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (key, str(value), now),
                )
    return get_settings(db_path)
