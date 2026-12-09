
"""Tests for PostgreSQL DatabaseService, CodeChunker, and pgvector RAGService."""

import hashlib
import math
import uuid

from dataclasses import replace

from backend.config import load_config
from backend.services.database_service import DatabaseService
from backend.services.rag_service import (
    CodeChunker,
    OnnxMiniLMEmbeddingProvider,
    RAGService,
    SentenceTransformerEmbeddingProvider,
    _create_default_embedding_provider,
)


class DeterministicTestEmbedder:
    """Fast deterministic 384-dimensional embeddings for offline tests."""

    DIMENSIONS = 384

    @classmethod
    def _embed_one(cls, text: str) -> list[float]:
        vec = [0.0] * cls.DIMENSIONS

        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % cls.DIMENSIONS
            vec[idx] += 1.0

        norm = math.sqrt(sum(value * value for value in vec)) or 1.0

        return [value / norm for value in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def test_postgresql_database_persistence_and_chat_history():
    cfg = load_config()
    db = DatabaseService(cfg.database_url)

    # Unique repository name keeps repeated test runs independent.
    repo_slug = f"test-org/demo-{uuid.uuid4().hex[:8]}"

    db.save_repository_analysis(
        repo_slug=repo_slug,
        repo_url=f"https://github.com/{repo_slug}",
        analysis_data={
            "status": "success",
            "repository": {
                "full_name": repo_slug,
                "primary_language": "Python",
                "stars": 5,
            },
        },
        indexed_chunks_count=4,
        vector_status="indexed",
    )

    loaded = db.get_repository_analysis(repo_slug)

    assert loaded is not None
    assert loaded["repository"]["full_name"] == repo_slug
    assert loaded["vector_index"]["chunks_indexed"] == 4

    recent = db.list_recent_repositories()

    matching_repos = [
        item for item in recent
        if item["repo_slug"] == repo_slug
    ]

    assert len(matching_repos) == 1

    session_id = db.create_or_get_session(repo_slug)

    db.append_chat_message(
        session_id,
        "user",
        "Explain app.py",
        mode="user",
    )

    db.append_chat_message(
        session_id,
        "assistant",
        "app.py runs Flask.",
        sources=[
            {
                "file_path": "app.py",
                "start_line": 1,
                "end_line": 10,
            }
        ],
        mode="rag_retrieval_only",
    )

    history = db.get_chat_history(repo_slug=repo_slug)

    assert len(history) == 2
    assert history[1]["sources"][0]["file_path"] == "app.py"

    deleted = db.clear_chat_history(repo_slug=repo_slug)

    assert deleted == 1
    assert db.get_chat_history(repo_slug=repo_slug) == []


def test_code_chunker_and_pgvector_rag_retrieval_fallback():
    cfg = replace(
        load_config(),
        embedding_model_name="test-deterministic",
        openai_api_key=None,
        openai_base_url=None,
        chunk_size_lines=40,
        chunk_overlap_lines=8,
        rag_top_k=4,
    )

    repo_slug = f"test-org/rag-{uuid.uuid4().hex[:8]}"

    source_records = [
        {
            "path": "backend/auth.py",
            "language": "Python",
            "content": (
                "def verify_token(token):\n"
                "    return token == 'secret'\n"
            ),
            "classes": [],
            "functions": [
                {
                    "name": "verify_token",
                    "line": 1,
                }
            ],
        }
    ]

    architecture_summary = {
        "overview": "Flask API with token auth.",
        "top_level_directories": ["backend"],
        "key_modules": ["backend/auth.py"],
    }

    entry_points = [{"path": "backend/app.py"}]
    dependencies = {
        "external_packages": [{"name": "flask"}]
    }

    chunker = CodeChunker(
        chunk_size_lines=40,
        overlap_lines=8,
    )

    chunks = chunker.build_chunks(
        repo_slug=repo_slug,
        source_records=source_records,
        architecture_summary=architecture_summary,
        entry_points=entry_points,
        dependencies=dependencies,
    )

    assert len(chunks) == 2
    assert "verify_token" in chunks[1].symbols

    rag = RAGService(
        config=cfg,
        embedding_provider=DeterministicTestEmbedder(),
    )

    try:
        index_res = rag.index_repository(
            repo_slug=repo_slug,
            source_records=source_records,
            architecture_summary={
                "overview": "Flask auth service",
                "top_level_directories": ["backend"],
            },
            entry_points=[],
            dependencies={"external_packages": []},
        )

        assert index_res["status"] == "indexed"
        assert index_res["chunks_indexed"] == 2

        res = rag.answer_question(
            repo_slug,
            "Where is verify_token authentication?",
        )

        assert res["mode"] == "rag_retrieval_only"
        assert len(res["sources"]) >= 1

        assert any(
            source["file_path"] == "backend/auth.py"
            for source in res["sources"]
        )

    finally:
        # Remove this test's vector chunks from PostgreSQL.
        with rag._connect() as conn:
            conn.execute(
                f"DELETE FROM {rag.TABLE_NAME} WHERE repo_slug = %s",
                (repo_slug,),
            )


def test_rag_rejects_wrong_embedding_dimension():
    import pytest

    class BadDimEmbedder:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text):
            return [0.1, 0.2]

    cfg = replace(load_config(), embedding_model_name="bad-dim")
    rag = RAGService(config=cfg, embedding_provider=BadDimEmbedder())

    with pytest.raises(ValueError, match="384-dimensional"):
        rag.index_repository(
            repo_slug="test-org/bad-dim",
            source_records=[],
            architecture_summary={"overview": "x", "top_level_directories": []},
            entry_points=[],
            dependencies={"external_packages": []},
        )


def test_rag_llm_success_and_timeout_handling(monkeypatch):
    from types import SimpleNamespace
    from backend.services import rag_service as rag_mod

    cfg = replace(
        load_config(),
        openai_api_key="fake-key-for-mock",
        openai_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        openai_model="gemini-3.5-flash",
    )
    repo_slug = f"test-org/llm-{uuid.uuid4().hex[:8]}"
    rag = RAGService(config=cfg, embedding_provider=DeterministicTestEmbedder())

    try:
        rag.index_repository(
            repo_slug=repo_slug,
            source_records=[
                {
                    "path": "app.py",
                    "language": "Python",
                    "content": "def start_server():\n    return 'running'\n",
                    "classes": [],
                    "functions": [{"name": "start_server", "line": 1}],
                }
            ],
            architecture_summary={"overview": "Flask server", "top_level_directories": []},
            entry_points=[{"path": "app.py"}],
            dependencies={"external_packages": []},
        )

        # 1. Mocked Gemini LLM success
        class FakeLLM:
            def __init__(self, **_kwargs):
                pass

            def __ror__(self, other):
                # Support LangChain `prompt | llm` runnable piping
                return self

            def invoke(self, _inputs):
                return SimpleNamespace(content="Server starts in `app.py` lines 1-2.")

        class FakePrompt:
            def __or__(self, llm):
                return llm

        monkeypatch.setattr(rag_mod.ChatPromptTemplate, "from_messages", staticmethod(lambda _msgs: FakePrompt()))
        monkeypatch.setattr(rag_mod, "ChatOpenAI", FakeLLM)

        ok_res = rag.answer_question(repo_slug, "How does the server start?")
        assert ok_res["mode"] == "rag_llm"
        assert "app.py" in ok_res["answer"]
        assert ok_res["model_used"] == "gemini-3.5-flash"

        # 2. Mocked Gemini timeout fallback without leaking API key
        class TimeoutLLM(FakeLLM):
            def invoke(self, _inputs):
                raise TimeoutError("Request timed out for fake-key-for-mock")

        monkeypatch.setattr(rag_mod, "ChatOpenAI", TimeoutLLM)
        err_res = rag.answer_question(repo_slug, "How does the server start?")
        assert err_res["mode"] == "rag_llm_error"
        assert "timed out" in err_res["answer"].lower()
        assert "fake-key-for-mock" not in err_res["answer"]
    finally:
        with rag._connect() as conn:
            conn.execute(
                f"DELETE FROM {rag.TABLE_NAME} WHERE repo_slug = %s",
                (repo_slug,),
            )


def test_embedding_provider_selection_and_model_validation(monkeypatch):
    import pytest

    monkeypatch.delenv("REPONEXUS_EMBEDDING_BACKEND", raising=False)
    serverless_provider = _create_default_embedding_provider(
        "all-MiniLM-L6-v2", is_serverless=True
    )
    assert isinstance(serverless_provider, OnnxMiniLMEmbeddingProvider)

    monkeypatch.setenv("REPONEXUS_EMBEDDING_BACKEND", "onnx")
    forced_onnx = _create_default_embedding_provider(
        "all-MiniLM-L6-v2", is_serverless=False
    )
    assert isinstance(forced_onnx, OnnxMiniLMEmbeddingProvider)

    with pytest.raises(ValueError, match="Unsupported ONNX embedding model"):
        OnnxMiniLMEmbeddingProvider("some-other-model")


def test_onnx_minilm_matches_sentence_transformer_parity():
    samples = [
        "def analyze_repository(repo_url): return parse_ast(repo_url)",
        "Where is database authentication configured?",
    ]
    onnx_embedder = OnnxMiniLMEmbeddingProvider("all-MiniLM-L6-v2")
    st_embedder = SentenceTransformerEmbeddingProvider("all-MiniLM-L6-v2")

    onnx_vecs = onnx_embedder.embed_documents(samples)
    onnx_query = onnx_embedder.embed_query(samples[1])
    st_vecs = st_embedder.embed_documents(samples)

    assert len(onnx_vecs) == len(samples)
    assert len(onnx_query) == 384

    for o_vec, s_vec in zip(onnx_vecs, st_vecs):
        assert len(o_vec) == 384
        o_norm = math.sqrt(sum(v * v for v in o_vec))
        cosine = sum(a * b for a, b in zip(o_vec, s_vec))
        assert abs(o_norm - 1.0) < 1e-4
        assert cosine >= 0.999

