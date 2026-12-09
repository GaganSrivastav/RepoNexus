"""Centralized configuration for RepoNexus backend services."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _configure_runtime_caches() -> None:
    """Route ML caches and temp files to /tmp on Vercel or E: on local Windows."""
    if os.environ.get("VERCEL"):
        tmp_root = Path("/tmp/reponexus_cache")
        for sub in ("huggingface", "torch", "data"):
            (tmp_root / sub).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(tmp_root / "huggingface"))
        os.environ.setdefault(
            "SENTENCE_TRANSFORMERS_HOME", str(tmp_root / "huggingface")
        )
        os.environ.setdefault("TORCH_HOME", str(tmp_root / "torch"))
        os.environ.setdefault("TMPDIR", "/tmp")
        os.environ.setdefault("REPONEXUS_DATA_DIR", str(tmp_root / "data"))
        return

    if os.name != "nt":
        return
    if os.environ.get("RENDER") or os.environ.get("FLASK_ENV", "").lower() == "production":
        return

    cache_root = Path("E:/RepoNexusCache")
    if not cache_root.is_dir():
        return

    os.environ.setdefault("HF_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(cache_root / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("PIP_CACHE_DIR", str(cache_root / "pip"))
    if os.environ.get("TEMP", "").upper().startswith("C:"):
        os.environ["TEMP"] = str(cache_root / "tmp")
    if os.environ.get("TMP", "").upper().startswith("C:"):
        os.environ["TMP"] = str(cache_root / "tmp")


_configure_runtime_caches()


def _normalize_database_url(raw_url: str) -> str:
    """Normalize legacy postgres:// URIs to postgresql:// for psycopg compatibility."""
    if raw_url.startswith("postgres://"):
        return "postgresql://" + raw_url[len("postgres://") :]
    return raw_url


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings loaded from environment variables."""

    data_dir: Path
    database_url: str
    is_production: bool
    is_serverless: bool
    db_connect_timeout: int

    embedding_model_name: str

    github_token: str | None

    openai_api_key: str | None
    openai_base_url: str | None
    openai_model: str

    max_files_to_fetch: int
    max_file_size_bytes: int

    chunk_size_lines: int
    chunk_overlap_lines: int
    rag_top_k: int


def load_config() -> AppConfig:
    """Build AppConfig from environment variables."""
    is_serverless = bool(os.environ.get("VERCEL"))

    default_data_dir = (
        "/tmp/reponexus_cache/data" if is_serverless else str(PROJECT_ROOT / "data")
    )
    data_dir = Path(os.environ.get("REPONEXUS_DATA_DIR", default_data_dir))

    is_production = bool(
        is_serverless
        or os.environ.get("RENDER")
        or os.environ.get("FLASK_ENV", "").lower() == "production"
    )

    raw_db_url = os.environ.get(
        "DATABASE_URL",
        "postgresql://postgres:YOUR_PASSWORD@localhost:5432/reponexus",
    )

    return AppConfig(
        data_dir=data_dir,
        database_url=_normalize_database_url(raw_db_url),
        is_production=is_production,
        is_serverless=is_serverless,
        db_connect_timeout=int(os.environ.get("REPONEXUS_DB_TIMEOUT", "10")),
        embedding_model_name=os.environ.get(
            "REPONEXUS_EMBEDDING_MODEL",
            "all-MiniLM-L6-v2",
        ),
        github_token=os.environ.get("GITHUB_TOKEN") or None,
        openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
        openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
        openai_model=os.environ.get("OPENAI_MODEL", "gemini-3.5-flash"),
        max_files_to_fetch=int(os.environ.get("REPONEXUS_MAX_FILES", "50")),
        max_file_size_bytes=int(
            os.environ.get("REPONEXUS_MAX_FILE_BYTES", str(150 * 1024))
        ),
        chunk_size_lines=int(os.environ.get("REPONEXUS_CHUNK_LINES", "60")),
        chunk_overlap_lines=int(
            os.environ.get("REPONEXUS_CHUNK_OVERLAP", "12")
        ),
        rag_top_k=int(os.environ.get("REPONEXUS_RAG_TOP_K", "6")),
    )
