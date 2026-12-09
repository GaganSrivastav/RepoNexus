
"""PostgreSQL persistence layer for repository metadata and chat history."""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseService:
    """Manages PostgreSQL storage for repositories and chat history."""

    def __init__(
        self,
        database_url: str,
        connect_timeout: int = 10,
        lazy_init: bool = False,
    ) -> None:
        self.database_url = database_url
        self.connect_timeout = connect_timeout
        self._schema_initialized = False
        if not lazy_init:
            self._init_schema()

    def _raw_connect(self) -> psycopg.Connection:
        return psycopg.connect(
            self.database_url,
            row_factory=dict_row,
            connect_timeout=self.connect_timeout,
            prepare_threshold=None,
        )

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        if not self._schema_initialized:
            self._init_schema()
        with self._raw_connect() as conn:
            yield conn

    def _init_schema(self) -> None:
        """Create required tables and indexes if they do not exist."""
        if self._schema_initialized:
            return

        with self._raw_connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS repositories (
                    repo_slug TEXT PRIMARY KEY,
                    repo_url TEXT NOT NULL,
                    metadata_json JSONB NOT NULL,
                    analysis_json JSONB NOT NULL,
                    indexed_chunks_count INTEGER NOT NULL DEFAULT 0,
                    vector_status TEXT NOT NULL DEFAULT 'pending',
                    analyzed_at TIMESTAMPTZ NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    repo_slug TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES chat_sessions(session_id)
                        ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json JSONB NOT NULL DEFAULT '[]'::jsonb,
                    mode TEXT NOT NULL DEFAULT 'rag_llm',
                    created_at TIMESTAMPTZ NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chat_sessions_repo
                    ON chat_sessions(repo_slug, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                    ON chat_messages(session_id, id ASC);
                """
            )
        self._schema_initialized = True

    def save_repository_analysis(
        self,
        repo_slug: str,
        repo_url: str,
        analysis_data: dict[str, Any],
        indexed_chunks_count: int = 0,
        vector_status: str = "indexed",
    ) -> None:
        """Insert or update an analyzed repository record."""

        now = datetime.now(timezone.utc)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO repositories (
                    repo_slug, repo_url, metadata_json, analysis_json,
                    indexed_chunks_count, vector_status, analyzed_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(repo_slug) DO UPDATE SET
                    repo_url = EXCLUDED.repo_url,
                    metadata_json = EXCLUDED.metadata_json,
                    analysis_json = EXCLUDED.analysis_json,
                    indexed_chunks_count = EXCLUDED.indexed_chunks_count,
                    vector_status = EXCLUDED.vector_status,
                    analyzed_at = EXCLUDED.analyzed_at
                """,
                (
                    repo_slug,
                    repo_url,
                    json.dumps(analysis_data.get("repository") or {}),
                    json.dumps(analysis_data),
                    indexed_chunks_count,
                    vector_status,
                    now,
                ),
            )

    def get_repository_analysis(
        self, repo_slug: str
    ) -> dict[str, Any] | None:
        """Retrieve a previously stored repository analysis payload."""

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT analysis_json, indexed_chunks_count,
                       vector_status, analyzed_at
                FROM repositories
                WHERE LOWER(repo_slug) = LOWER(%s)
                ORDER BY analyzed_at DESC
                LIMIT 1
                """,
                (repo_slug,),
            ).fetchone()

            if row is None:
                return None

            payload = row["analysis_json"]

            if isinstance(payload, str):
                payload = json.loads(payload)

            payload.setdefault(
                "vector_index",
                {
                    "status": row["vector_status"],
                    "chunks_indexed": row["indexed_chunks_count"],
                },
            )
            payload["analyzed_at"] = row["analyzed_at"].isoformat()

            return payload

    def list_recent_repositories(
        self, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Return recently analyzed repositories."""

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT repo_slug, repo_url, metadata_json,
                       indexed_chunks_count, vector_status, analyzed_at
                FROM repositories
                ORDER BY analyzed_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()

        items = []

        for row in rows:
            meta = row["metadata_json"]

            if isinstance(meta, str):
                meta = json.loads(meta)

            items.append(
                {
                    "repo_slug": row["repo_slug"],
                    "repo_url": row["repo_url"],
                    "primary_language": meta.get("primary_language"),
                    "stars": meta.get("stars", 0),
                    "description": meta.get("description", ""),
                    "indexed_chunks_count": row["indexed_chunks_count"],
                    "vector_status": row["vector_status"],
                    "analyzed_at": row["analyzed_at"].isoformat(),
                }
            )

        return items

    def create_or_get_session(
        self,
        repo_slug: str,
        session_id: str | None = None,
    ) -> str:
        """Fetch an existing chat session or create a new one."""

        now = datetime.now(timezone.utc)

        with self._connect() as conn:
            if session_id:
                existing = conn.execute(
                    """
                    SELECT session_id
                    FROM chat_sessions
                    WHERE session_id = %s
                    """,
                    (session_id,),
                ).fetchone()

                if existing is not None:
                    return existing["session_id"]

            new_id = session_id or str(uuid.uuid4())

            conn.execute(
                """
                INSERT INTO chat_sessions (
                    session_id, repo_slug, title, created_at, updated_at
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    new_id,
                    repo_slug,
                    f"Chat: {repo_slug}",
                    now,
                    now,
                ),
            )

            return new_id

    def append_chat_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        mode: str = "rag_llm",
    ) -> dict[str, Any]:
        """Save a chat message and update its session timestamp."""

        now = datetime.now(timezone.utc)
        sources = sources or []

        with self._connect() as conn:
            row = conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, sources_json, mode, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(sources),
                    mode,
                    now,
                ),
            ).fetchone()

            conn.execute(
                """
                UPDATE chat_sessions
                SET updated_at = %s
                WHERE session_id = %s
                """,
                (now, session_id),
            )

            return {
                "id": row["id"],
                "session_id": session_id,
                "role": role,
                "content": content,
                "sources": sources,
                "mode": mode,
                "created_at": now.isoformat(),
            }

    def get_chat_history(
        self,
        repo_slug: str | None = None,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve chat messages joined with their repository."""

        clauses = []
        params: list[Any] = []

        if session_id:
            clauses.append("m.session_id = %s")
            params.append(session_id)

        if repo_slug:
            clauses.append("LOWER(s.repo_slug) = LOWER(%s)")
            params.append(repo_slug)

        where_sql = (
            f"WHERE {' AND '.join(clauses)}" if clauses else ""
        )

        params.append(limit)

        query = f"""
            SELECT m.id, m.session_id, s.repo_slug,
                   m.role, m.content, m.sources_json,
                   m.mode, m.created_at
            FROM chat_messages m
            JOIN chat_sessions s
                ON s.session_id = m.session_id
            {where_sql}
            ORDER BY m.id ASC
            LIMIT %s
        """

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        messages = []

        for row in rows:
            sources = row["sources_json"]

            if isinstance(sources, str):
                sources = json.loads(sources)

            messages.append(
                {
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "repo_slug": row["repo_slug"],
                    "role": row["role"],
                    "content": row["content"],
                    "sources": sources,
                    "mode": row["mode"],
                    "created_at": row["created_at"].isoformat(),
                }
            )

        return messages

    def clear_chat_history(
        self,
        repo_slug: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Delete chat sessions and return the number of deleted sessions."""

        with self._connect() as conn:
            if session_id:
                result = conn.execute(
                    """
                    DELETE FROM chat_sessions
                    WHERE session_id = %s
                    """,
                    (session_id,),
                )

            elif repo_slug:
                result = conn.execute(
                    """
                    DELETE FROM chat_sessions
                    WHERE LOWER(repo_slug) = LOWER(%s)
                    """,
                    (repo_slug,),
                )

            else:
                result = conn.execute(
                    "DELETE FROM chat_sessions"
                )

            return result.rowcount
