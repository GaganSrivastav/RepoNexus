
"""AST-aware code chunking, 384-dim all-MiniLM-L6-v2 embeddings,
PostgreSQL + pgvector storage, and LangChain RAG.
"""
from __future__ import annotations

import importlib.util
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Protocol

import psycopg
from psycopg.rows import dict_row
from pgvector import Vector
from pgvector.psycopg import register_vector

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from backend.config import AppConfig, load_config


class EmbeddingProvider(Protocol):
    """Protocol for embedding text lists and single queries."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


_ONNX_MODEL_REPOS: dict[str, tuple[str, int]] = {
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", 256),
    "sentence-transformers/all-MiniLM-L6-v2": (
        "sentence-transformers/all-MiniLM-L6-v2",
        256,
    ),
}


class OnnxMiniLMEmbeddingProvider:
    """Lightweight ONNX Runtime embedder matching SentenceTransformer all-MiniLM-L6-v2."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cache_dir: str | None = None,
        batch_size: int = 16,
    ) -> None:
        if model_name not in _ONNX_MODEL_REPOS:
            raise ValueError(
                f"Unsupported ONNX embedding model '{model_name}'. "
                "Only 'all-MiniLM-L6-v2' (384-dim) is supported."
            )
        self.model_name = model_name
        self.repo_id, self.max_length = _ONNX_MODEL_REPOS[model_name]
        self.cache_dir = cache_dir or os.environ.get("HF_HOME")
        self.batch_size = max(1, batch_size)
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._input_names: set[str] = set()

    def _ensure_loaded(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return

        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path = hf_hub_download(
            repo_id=self.repo_id,
            filename="onnx/model.onnx",
            cache_dir=self.cache_dir,
        )
        tokenizer_path = hf_hub_download(
            repo_id=self.repo_id,
            filename="tokenizer.json",
            cache_dir=self.cache_dir,
        )

        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {inp.name for inp in session.get_inputs()}

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        self._ensure_loaded()
        assert self._tokenizer is not None and self._session is not None

        encoded = self._tokenizer.encode_batch(texts)
        input_ids = np.array([item.ids for item in encoded], dtype=np.int64)
        attention_mask = np.array(
            [item.attention_mask for item in encoded], dtype=np.int64
        )

        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        token_embeddings = self._session.run(None, feeds)[0]
        mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        summed = np.sum(token_embeddings * mask_expanded, axis=1)
        counts = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
        return normalized.astype(np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            vectors.extend(self._encode_batch(texts[idx : idx + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._encode_batch([text])[0]


class SentenceTransformerEmbeddingProvider:
    """Lazily loads a local SentenceTransformer model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        model = self._get_model()

        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()

        vector = model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        return vector.tolist()


def _create_default_embedding_provider(
    model_name: str, is_serverless: bool
) -> EmbeddingProvider:
    """Select ONNX Runtime in serverless/slim environments, SentenceTransformer locally."""
    backend = os.environ.get("REPONEXUS_EMBEDDING_BACKEND", "").strip().lower()
    if backend == "onnx":
        return OnnxMiniLMEmbeddingProvider(model_name)
    if backend in ("sentence_transformers", "sentence-transformers", "torch"):
        return SentenceTransformerEmbeddingProvider(model_name)

    if is_serverless or importlib.util.find_spec("sentence_transformers") is None:
        return OnnxMiniLMEmbeddingProvider(model_name)
    return SentenceTransformerEmbeddingProvider(model_name)


@dataclass(frozen=True)
class CodeChunk:
    """Single vector-indexable chunk of repository code or architecture context."""

    chunk_id: str
    repo_slug: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    symbols: str
    text: str
    raw_snippet: str


class CodeChunker:
    """Splits source files into overlapping chunks enriched with AST symbols."""

    def __init__(
        self,
        chunk_size_lines: int = 60,
        overlap_lines: int = 12,
    ) -> None:
        self.chunk_size_lines = max(10, chunk_size_lines)
        self.overlap_lines = max(
            0,
            min(overlap_lines, self.chunk_size_lines // 2),
        )

    def build_chunks(
        self,
        repo_slug: str,
        source_records: list[dict[str, Any]],
        architecture_summary: dict[str, Any],
        entry_points: list[dict[str, Any]],
        dependencies: dict[str, Any],
    ) -> list[CodeChunk]:

        chunks: list[CodeChunk] = []

        # 1. Global architecture context.
        entry_str = ", ".join(
            ep["path"] for ep in entry_points[:8]
        ) or "None detected"

        ext_pkgs = ", ".join(
            pkg["name"]
            for pkg in (dependencies.get("external_packages") or [])[:12]
        ) or "None detected"

        key_mods = ", ".join(
            architecture_summary.get("key_modules") or []
        ) or "None"

        arch_text = (
            f"Repository: {repo_slug}\n"
            f"Architecture Overview: {architecture_summary.get('overview', '')}\n"
            f"Top-Level Directories: "
            f"{', '.join(architecture_summary.get('top_level_directories') or [])}\n"
            f"Entry Points: {entry_str}\n"
            f"Key Connected Modules: {key_mods}\n"
            f"External Packages: {ext_pkgs}\n"
        )

        chunks.append(
            CodeChunk(
                chunk_id=f"{repo_slug}::arch::0",
                repo_slug=repo_slug,
                file_path="__architecture_summary__",
                language="Architecture",
                start_line=1,
                end_line=max(1, len(arch_text.splitlines())),
                symbols="architecture_summary,entry_points,dependencies",
                text=arch_text,
                raw_snippet=arch_text,
            )
        )

        # 2. File-level overlapping chunks.
        step = max(
            1,
            self.chunk_size_lines - self.overlap_lines,
        )

        for record in source_records:
            path = record["path"]
            language = record["language"]
            content = record.get("content") or ""

            lines = content.splitlines()

            if not lines:
                continue

            file_symbols = [
                *((cls.get("name"), cls.get("line", 0))
                  for cls in record.get("classes", [])),
                *((fn.get("name"), fn.get("line", 0))
                  for fn in record.get("functions", [])),
            ]

            for start_idx in range(0, len(lines), step):
                end_idx = min(
                    len(lines),
                    start_idx + self.chunk_size_lines,
                )

                start_line = start_idx + 1
                end_line = end_idx

                window_lines = lines[start_idx:end_idx]
                snippet = "\n".join(window_lines).strip()

                if not snippet:
                    continue

                matched_syms = [
                    name
                    for name, line_no in file_symbols
                    if name and start_line <= int(line_no) <= end_line
                ]

                symbols_str = ", ".join(dict.fromkeys(matched_syms))

                header = (
                    f"# File: {path} | Language: {language} "
                    f"| Lines: {start_line}-{end_line}"
                )

                if symbols_str:
                    header += f" | Symbols: {symbols_str}"

                chunks.append(
                    CodeChunk(
                        chunk_id=(
                            f"{repo_slug}::{path}::{start_line}-{end_line}"
                        ),
                        repo_slug=repo_slug,
                        file_path=path,
                        language=language,
                        start_line=start_line,
                        end_line=end_line,
                        symbols=symbols_str,
                        text=f"{header}\n{snippet}",
                        raw_snippet=snippet[:1200],
                    )
                )

                if end_idx >= len(lines):
                    break

        return chunks


class RAGService:
    """Stores code embeddings in PostgreSQL and retrieves them using pgvector."""

    TABLE_NAME = "reponexus_code_chunks"
    EMBEDDING_DIMENSION = 384

    def __init__(
        self,
        config: AppConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        lazy_init: bool = False,
    ) -> None:

        self.config = config or load_config()
        self._vector_schema_initialized = False

        self._embedder: EmbeddingProvider = (
            embedding_provider
            or _create_default_embedding_provider(
                self.config.embedding_model_name,
                self.config.is_serverless,
            )
        )

        self._chunker = CodeChunker(
            chunk_size_lines=self.config.chunk_size_lines,
            overlap_lines=self.config.chunk_overlap_lines,
        )

        if not lazy_init:
            self._init_vector_schema()

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        """Create a PostgreSQL connection with pgvector registered and transaction handling."""
        if not self._vector_schema_initialized:
            self._init_vector_schema()

        with psycopg.connect(
            self.config.database_url,
            row_factory=dict_row,
            connect_timeout=self.config.db_connect_timeout,
            prepare_threshold=None,
        ) as conn:
            register_vector(conn)
            yield conn

    def _init_vector_schema(self) -> None:
        """Ensure pgvector extension exists and create code chunk table and indexes."""
        if self._vector_schema_initialized:
            return

        with psycopg.connect(
            self.config.database_url,
            row_factory=dict_row,
            connect_timeout=self.config.db_connect_timeout,
            prepare_threshold=None,
        ) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        with psycopg.connect(
            self.config.database_url,
            row_factory=dict_row,
            connect_timeout=self.config.db_connect_timeout,
            prepare_threshold=None,
        ) as conn:
            register_vector(conn)
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.TABLE_NAME} (
                    chunk_id TEXT PRIMARY KEY,
                    repo_slug TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    symbols TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    embedding VECTOR({self.EMBEDDING_DIMENSION}) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )

            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_reponexus_chunks_repo
                ON {self.TABLE_NAME} (repo_slug);
                """
            )

            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_reponexus_chunks_embedding
                ON {self.TABLE_NAME}
                USING hnsw (embedding vector_cosine_ops);
                """
            )
        self._vector_schema_initialized = True

    def index_repository(
        self,
        repo_slug: str,
        source_records: list[dict[str, Any]],
        architecture_summary: dict[str, Any],
        entry_points: list[dict[str, Any]],
        dependencies: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate embeddings and store repository chunks in PostgreSQL."""

        chunks = self._chunker.build_chunks(
            repo_slug=repo_slug,
            source_records=source_records,
            architecture_summary=architecture_summary,
            entry_points=entry_points,
            dependencies=dependencies,
        )

        # Generate embeddings before modifying the existing index.
        texts = [chunk.text for chunk in chunks]
        embeddings = self._embedder.embed_documents(texts)

        if not chunks:
            return {
                "status": "empty",
                "chunks_indexed": 0,
                "embedding_model": self.config.embedding_model_name,
                "message": "No code chunks were generated. Existing index preserved.",
            }
        if len(embeddings) != len(chunks):
            raise ValueError(
                "Embedding count does not match the number of code chunks."
            )

        # Validate embedding dimensions.
        for embedding in embeddings:
            if len(embedding) != self.EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected {self.EMBEDDING_DIMENSION}-dimensional embeddings, "
                    f"received {len(embedding)} dimensions."
                )

        # Replace the previous index for this repository atomically.
        # Use case-insensitive cleanup plus ON CONFLICT upsert so re-indexing never raises duplicate key errors.
        with self._connect() as conn:
            conn.execute(
                f"""
                DELETE FROM {self.TABLE_NAME}
                WHERE LOWER(repo_slug) = LOWER(%s)
                """,
                (repo_slug,),
            )

            if chunks:
                with conn.cursor() as cur:
                    cur.executemany(
                        f"""
                        INSERT INTO {self.TABLE_NAME} (
                            chunk_id,
                            repo_slug,
                            file_path,
                            language,
                            start_line,
                            end_line,
                            symbols,
                            content,
                            embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            repo_slug = EXCLUDED.repo_slug,
                            file_path = EXCLUDED.file_path,
                            language = EXCLUDED.language,
                            start_line = EXCLUDED.start_line,
                            end_line = EXCLUDED.end_line,
                            symbols = EXCLUDED.symbols,
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding,
                            created_at = NOW()
                        """,
                        [
                            (
                                chunk.chunk_id,
                                chunk.repo_slug,
                                chunk.file_path,
                                chunk.language,
                                chunk.start_line,
                                chunk.end_line,
                                chunk.symbols,
                                chunk.text,
                                Vector(embedding),
                            )
                            for chunk, embedding in zip(chunks, embeddings)
                        ],
                    )
        return {
            "status": "indexed" if chunks else "empty",
            "chunks_indexed": len(chunks),
            "embedding_model": self.config.embedding_model_name,
        }

    def has_indexed_repo(self, repo_slug: str) -> bool:
        """Check whether a repository has stored code chunks."""

        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT EXISTS (
                    SELECT 1
                    FROM {self.TABLE_NAME}
                    WHERE LOWER(repo_slug) = LOWER(%s)
                ) AS indexed
                """,
                (repo_slug,),
            ).fetchone()

        return bool(row["indexed"])

    def retrieve(
        self,
        repo_slug: str,
        question: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve semantically relevant chunks using pgvector cosine distance."""

        if not self.has_indexed_repo(repo_slug):
            return []

        k = max(1, top_k or self.config.rag_top_k)

        query_vec = self._embedder.embed_query(question)

        if len(query_vec) != self.EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {self.EMBEDDING_DIMENSION}-dimensional query embedding, "
                f"received {len(query_vec)} dimensions."
            )

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    file_path,
                    language,
                    start_line,
                    end_line,
                    symbols,
                    content,
                    embedding <=> %s AS distance
                FROM {self.TABLE_NAME}
                WHERE LOWER(repo_slug) = LOWER(%s)
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (
                    Vector(query_vec),
                    repo_slug,
                    Vector(query_vec),
                    k,
                ),
            ).fetchall()

        sources: list[dict[str, Any]] = []

        for row in rows:
            distance = float(row["distance"])

            similarity = round(
                max(0.0, min(1.0, 1.0 - distance)),
                3,
            )

            sources.append(
                {
                    "file_path": row["file_path"],
                    "language": row["language"],
                    "start_line": row["start_line"],
                    "end_line": row["end_line"],
                    "symbols": row["symbols"],
                    "score": similarity,
                    "snippet": row["content"][:1200],
                }
            )

        return sources

    def _resolve_llm_settings(
        self,
        llm_config: dict[str, Any] | None,
    ) -> tuple[str | None, str | None, str]:

        override = llm_config or {}

        api_key = (
            (override.get("api_key") or "").strip()
            or self.config.openai_api_key
        )

        base_url = (
            (override.get("base_url") or "").strip()
            or self.config.openai_base_url
        )

        model = (
            (override.get("model") or "").strip()
            or self.config.openai_model
        )

        if not api_key and base_url:
            api_key = "local-compatible"

        return api_key, base_url, model

    def is_llm_configured(
        self,
        llm_config: dict[str, Any] | None = None,
    ) -> bool:

        api_key, _base_url, _model = self._resolve_llm_settings(llm_config)

        return bool(api_key)

    def answer_question(
        self,
        repo_slug: str,
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
        llm_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Answer developer questions using pgvector retrieval and an LLM."""

        sources = self.retrieve(
            repo_slug=repo_slug,
            question=question,
        )

        if not sources:
            return {
                "mode": "not_indexed",
                "answer": (
                    f"Repository `{repo_slug}` has not been indexed in "
                    "PostgreSQL + pgvector yet. Analyze the repository first."
                ),
                "sources": [],
                "model_used": None,
            }

        api_key, base_url, model = self._resolve_llm_settings(llm_config)

        if not api_key:
            top_refs = ", ".join(
                f"`{source['file_path']}` "
                f"(lines {source['start_line']}-{source['end_line']})"
                for source in sources[:4]
            )

            return {
                "mode": "rag_retrieval_only",
                "answer": (
                    f"Semantic vector search in PostgreSQL + pgvector matched "
                    f"{len(sources)} code chunks for `{repo_slug}` "
                    f"(top matches: {top_refs}). "
                    "No OpenAI-compatible API key or local LLM base URL "
                    "is configured."
                ),
                "sources": sources,
                "model_used": None,
            }

        context_blocks = []

        for idx, source in enumerate(sources, start=1):
            context_blocks.append(
                f"[Match {idx}] {source['file_path']} "
                f"(lines {source['start_line']}-{source['end_line']}, "
                f"{source['language']})\n"
                f"{source['snippet']}"
            )

        context_text = "\n\n---\n\n".join(context_blocks)

        history_lines = []

        for msg in (chat_history or [])[-6:]:
            role_label = (
                "Developer" if msg.get("role") == "user" else "RepoNexus"
            )

            history_lines.append(
                f"{role_label}: {msg.get('content', '')}"
            )

        history_text = (
            "\n".join(history_lines)
            or "No prior messages in this session."
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are RepoNexus, an accurate AI Code Intelligence "
                    "assistant. Answer the developer's question strictly "
                    "using the retrieved repository context below. "
                    "Cite exact file paths and line ranges in backticks "
                    "(e.g., `backend/app.py` lines 10-25). "
                    "If the retrieved snippets do not contain the answer, "
                    "state clearly what is missing rather than guessing.",
                ),
                (
                    "human",
                    "Repository: {repo_slug}\n\n"
                    "Recent Conversation:\n{history}\n\n"
                    "Retrieved Code Context:\n{context}\n\n"
                    "Question: {question}",
                ),
            ]
        )

        llm_kwargs: dict[str, Any] = {
            "model": model,
            "api_key": api_key,
            "temperature": 0.2,
            "timeout": 180,
        }

        if base_url:
            llm_kwargs["base_url"] = base_url

        llm = ChatOpenAI(**llm_kwargs)
        chain = prompt | llm

        try:
            ai_msg = chain.invoke(
                {
                    "repo_slug": repo_slug,
                    "history": history_text,
                    "context": context_text,
                    "question": question,
                }
            )

            answer_text = str(ai_msg.content).strip()

            return {
                "mode": "rag_llm",
                "answer": answer_text,
                "sources": sources,
                "model_used": model,
            }

        except Exception as exc:
            err_text = str(exc).lower()
            if "timeout" in err_text or "timed out" in err_text:
                reason = "The LLM request timed out."
            elif "429" in err_text or "rate limit" in err_text or "quota" in err_text:
                reason = "The LLM provider rate limit or quota was exceeded."
            elif "401" in err_text or "403" in err_text or "api key" in err_text or "authentication" in err_text:
                reason = "The configured LLM API key or credentials were rejected."
            else:
                reason = "The LLM request could not be completed."

            return {
                "mode": "rag_llm_error",
                "answer": (
                    f"Retrieved {len(sources)} relevant code chunks from "
                    f"PostgreSQL + pgvector, but `{model}` failed: {reason} "
                    "Review your LLM configuration in `.env` or Settings."
                ),
                "sources": sources,
                "model_used": model,
            }
