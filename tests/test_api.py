
"""API endpoint tests for RepoNexus Flask routes."""

from dataclasses import replace

from backend.app import create_app
from backend.config import load_config
from backend.services.database_service import DatabaseService
from backend.services.github_service import GitHubServiceError
from backend.services.ingestion_service import IngestionService
from backend.services.rag_service import RAGService
from tests.test_rag_and_db import DeterministicTestEmbedder


TEST_REPO_SLUG = "acme/demo-app"


class StubGitHubService:
    """In-memory stub simulating GitHub REST API responses."""

    def fetch_repository_metadata(self, owner, repo, token_override=None):
        if repo == "private-repo":
            raise GitHubServiceError(
                "Repository not found or it is private.",
                status_code=404,
                error_code="repo_not_found_or_private",
            )

        if repo == "rate-limited":
            raise GitHubServiceError(
                "GitHub API rate limit exceeded.",
                status_code=429,
                error_code="rate_limit_exceeded",
            )

        return {
            "owner": owner,
            "name": repo,
            "full_name": f"{owner}/{repo}",
            "description": "Sample test repo",
            "default_branch": "main",
            "html_url": f"https://github.com/{owner}/{repo}",
            "primary_language": "Python",
            "stars": 10,
            "forks": 2,
            "open_issues": 1,
            "size_kb": 120,
            "license": "MIT",
            "topics": ["flask"],
            "is_private": False,
            "updated_at": "2026-12-01T00:00:00Z",
        }

    def fetch_repository_tree(self, owner, repo, branch, token_override=None):
        return (
            [
                {"path": "app.py", "type": "blob", "size": 256},
                {"path": "utils/helpers.py", "type": "blob", "size": 128},
                {"path": "node_modules/ignored.js", "type": "blob", "size": 500},
                {"path": "assets/logo.png", "type": "blob", "size": 2048},
                {"path": "README.md", "type": "blob", "size": 64},
            ],
            False,
        )

    def fetch_files_batch(
        self, owner, repo, branch, paths, max_bytes, token_override=None
    ):
        contents = {
            "app.py": (
                "from utils.helpers import greet\n\n"
                "class App:\n"
                "    pass\n\n"
                "def main():\n"
                "    return greet()\n"
            ),
            "utils/helpers.py": (
                "def greet():\n"
                "    return 'hi'\n"
            ),
        }

        return {
            path: contents[path]
            for path in paths
            if path in contents
        }


def _make_test_client():
    # Use the PostgreSQL connection configured in the project's .env.
    # Disable LLM calls so tests only verify vector retrieval.
    cfg = replace(
        load_config(),
        openai_api_key=None,
        openai_base_url=None,
    )

    db = DatabaseService(cfg.database_url)

    # Prevent previous test runs from affecting history assertions.
    db.clear_chat_history(repo_slug=TEST_REPO_SLUG)

    rag = RAGService(
        config=cfg,
        embedding_provider=DeterministicTestEmbedder(),
    )

    ingestion = IngestionService(
        github_service=StubGitHubService(),
        rag_service=rag,
        database_service=db,
    )

    app = create_app(
        ingestion_service=ingestion,
        database_service=db,
        rag_service=rag,
        config=cfg,
    )

    app.config["TESTING"] = True

    return app.test_client()


def test_existing_home_and_health_routes():
    client = _make_test_client()

    home_res = client.get("/")
    assert home_res.status_code == 200
    assert home_res.get_json()["project"] == "RepoNexus"

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.get_json() == {"status": "healthy"}


def test_analyze_requires_json_and_valid_url():
    client = _make_test_client()

    res_non_json = client.post(
        "/api/analyze",
        data="repo_url=x",
    )

    assert res_non_json.status_code == 400
    assert res_non_json.get_json()["status"] == "error"

    res_bad_url = client.post(
        "/api/analyze",
        json={"repo_url": "https://example.com/a/b"},
    )

    assert res_bad_url.status_code == 400
    assert res_bad_url.get_json()["error_code"] == "invalid_repo_url"


def test_analyze_handles_private_and_rate_limited_repos():
    client = _make_test_client()

    res_404 = client.post(
        "/api/analyze",
        json={
            "repo_url": "https://github.com/acme/private-repo"
        },
    )

    assert res_404.status_code == 404
    assert res_404.get_json()["error_code"] == "repo_not_found_or_private"

    res_429 = client.post(
        "/api/analyze",
        json={
            "repo_url": "https://github.com/acme/rate-limited"
        },
    )

    assert res_429.status_code == 429
    assert res_429.get_json()["error_code"] == "rate_limit_exceeded"


def test_analyze_chat_and_history_end_to_end():
    client = _make_test_client()

    res = client.post(
        "/api/analyze",
        json={
            "repo_url": "https://github.com/acme/demo-app"
        },
        headers={
            "Origin": "http://127.0.0.1:8080"
        },
    )

    assert res.status_code == 200

    assert res.headers.get(
        "Access-Control-Allow-Origin"
    ) in {
        "*",
        "http://127.0.0.1:8080",
    }

    data = res.get_json()

    assert data["status"] == "success"
    assert data["analysis_status"] == "completed"
    assert data["repository"]["full_name"] == TEST_REPO_SLUG
    assert data["total_file_count"] == 5
    assert data["filtered_file_count"] == 3
    assert data["indexed_file_count"] == 2
    assert data["vector_index"]["status"] == "indexed"
    assert data["vector_index"]["chunks_indexed"] >= 2

    # Repository metadata is persisted in PostgreSQL.
    repos_res = client.get("/api/repositories")

    assert repos_res.status_code == 200
    assert (
        repos_res.get_json()["repositories"][0]["repo_slug"]
        == TEST_REPO_SLUG
    )

    # Chat retrieves code using PostgreSQL + pgvector
    # and saves conversation history in PostgreSQL.
    chat_res = client.post(
        "/api/chat",
        json={
            "repo_slug": TEST_REPO_SLUG,
            "question": "Where is greet defined?",
        },
    )

    assert chat_res.status_code == 200

    chat_data = chat_res.get_json()

    assert chat_data["status"] == "success"
    assert chat_data["mode"] == "rag_retrieval_only"
    assert len(chat_data["sources"]) >= 1

    # History endpoint returns saved messages.
    hist_res = client.get(
        f"/api/history?repo_slug={TEST_REPO_SLUG}"
    )

    assert hist_res.status_code == 200
    assert len(hist_res.get_json()["messages"]) == 2

    # Configuration status endpoint responds successfully.
    cfg_res = client.get("/api/config/status")

    assert cfg_res.status_code == 200

    # Delete chat history from PostgreSQL.
    del_res = client.delete(
        f"/api/history?repo_slug={TEST_REPO_SLUG}"
    )

    assert del_res.status_code == 200
    assert del_res.get_json()["deleted_sessions"] == 1


def test_frontend_static_serving_and_error_handlers():
    client = _make_test_client()

    html_res = client.get("/", headers={"Accept": "text/html"})
    assert html_res.status_code == 200
    assert b"RepoNexus" in html_res.data

    css_res = client.get("/style.css")
    assert css_res.status_code == 200

    js_res = client.get("/script.js")
    assert js_res.status_code == 200

    not_found = client.get("/api/does-not-exist")
    assert not_found.status_code == 404
    assert not_found.get_json()["error_code"] == "not_found"

    bad_method = client.get("/api/analyze")
    assert bad_method.status_code == 405
    assert bad_method.get_json()["error_code"] == "method_not_allowed"


def test_chat_validation_and_unindexed_repo():
    client = _make_test_client()

    assert client.post("/api/chat", data="x").status_code == 400
    assert client.post("/api/chat", json={"repo_slug": "a/b", "question": "   "}).status_code == 400
    assert client.post("/api/chat", json={"question": "Explain?"}).status_code == 400

    res = client.post(
        "/api/chat",
        json={"repo_slug": "never/indexed-repo-xyz", "question": "Explain?"},
    )
    assert res.status_code == 200
    assert res.get_json()["mode"] == "not_indexed"


def test_settings_persistence_secret_masking_and_production_lock(tmp_path, monkeypatch):
    import os
    from backend.routes import chat_routes

    temp_env = tmp_path / ".env"
    temp_env.write_text('UNRELATED_KEY="keep-me"\n', encoding="utf-8")
    monkeypatch.setattr(chat_routes, "ENV_FILE", temp_env)

    # Snapshot and restore modified env keys so local .env state is preserved.
    tracked_keys = ("GITHUB_TOKEN", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "RENDER")
    prev_env = {k: os.environ.get(k) for k in tracked_keys}

    try:
        client = _make_test_client()

        # 1. GET settings never returns secrets in plaintext
        get_res = client.get("/api/config/settings")
        assert get_res.status_code == 200
        get_data = get_res.get_json()
        assert "openai_api_key" not in get_data
        assert "github_token" not in get_data
        assert "editable_locally" in get_data

        # 2. Invalid base URL is rejected
        bad_res = client.post(
            "/api/config/settings",
            json={"llm_base_url": "not-a-url"},
            headers={"Origin": "http://127.0.0.1:5500"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        assert bad_res.status_code == 400

        # 3. Valid local save updates temp .env and preserves unrelated keys
        save_res = client.post(
            "/api/config/settings",
            json={
                "llm_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "llm_model": "gemini-3.5-flash",
                "llm_api_key": "secret-test-key",
                "github_token": "ghp-test-token",
            },
            headers={"Origin": "http://127.0.0.1:5500"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        assert save_res.status_code == 200
        save_data = save_res.get_json()
        assert save_data["llm_api_key_configured"] is True
        assert save_data["github_token_configured"] is True
        assert "secret-test-key" not in str(save_data)
        assert "ghp-test-token" not in str(save_data)

        env_contents = temp_env.read_text(encoding="utf-8")
        assert "UNRELATED_KEY" in env_contents
        assert "keep-me" in env_contents

        # 4. Blank secret submission preserves existing secrets
        blank_res = client.post(
            "/api/config/settings",
            json={"llm_api_key": "", "github_token": "", "llm_model": "gemini-3.5-flash"},
            headers={"Origin": "http://127.0.0.1:5500"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        assert blank_res.status_code == 200
        assert os.environ.get("OPENAI_API_KEY") == "secret-test-key"

        # 5. Proxied or production requests are blocked (403)
        proxy_res = client.post(
            "/api/config/settings",
            json={"llm_model": "evil"},
            headers={"Origin": "http://127.0.0.1:5500", "X-Forwarded-For": "8.8.8.8"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        assert proxy_res.status_code == 403

        monkeypatch.setenv("RENDER", "true")
        prod_res = client.post(
            "/api/config/settings",
            json={"llm_model": "evil"},
            headers={"Origin": "http://127.0.0.1:5500"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        assert prod_res.status_code == 403
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_reanalyzing_same_repo_does_not_fail_or_duplicate_chunks():
    client = _make_test_client()

    first = client.post("/api/analyze", json={"repo_url": "https://github.com/acme/demo-app"})
    assert first.status_code == 200
    assert first.get_json()["vector_index"]["chunks_indexed"] >= 2

    # Second analysis with mixed case must replace cleanly without duplicate key errors
    second = client.post("/api/analyze", json={"repo_url": "https://github.com/ACME/DEMO-APP"})
    assert second.status_code == 200
    assert second.get_json()["vector_index"]["status"] == "indexed"
    assert second.get_json()["vector_index"]["chunks_indexed"] >= 2


def test_in_memory_rate_limiter_enforces_limits():
    from backend.utils.validators import InMemoryRateLimiter

    limiter = InMemoryRateLimiter()
    assert limiter.allow("test:127.0.0.1", max_requests=2, window_seconds=60)[0] is True
    assert limiter.allow("test:127.0.0.1", max_requests=2, window_seconds=60)[0] is True
    allowed, retry_after = limiter.allow("test:127.0.0.1", max_requests=2, window_seconds=60)
    assert allowed is False
    assert retry_after >= 1


def test_vercel_entrypoint_config_and_lazy_init(monkeypatch):
    import json
    from pathlib import Path
    import api.index as vercel_entry

    assert vercel_entry.app is not None

    vercel_cfg = json.loads(Path("vercel.json").read_text(encoding="utf-8"))
    assert vercel_cfg.get("framework") == "flask"
    assert "rewrites" not in vercel_cfg
    assert "api/index.py" in vercel_cfg["functions"]

    monkeypatch.setenv("VERCEL", "1")
    cfg = load_config()
    assert cfg.is_production is True
    assert cfg.is_serverless is True
    assert str(cfg.data_dir).replace("\\", "/").startswith("/tmp/")

    # Lazy init does not connect at instantiation time even with an unreachable port
    lazy_db = DatabaseService("postgresql://postgres:bad@127.0.0.1:59999/none", lazy_init=True)
    assert lazy_db._schema_initialized is False
    lazy_rag = RAGService(config=replace(cfg, database_url="postgresql://postgres:bad@127.0.0.1:59999/none"), embedding_provider=DeterministicTestEmbedder(), lazy_init=True)
    assert lazy_rag._vector_schema_initialized is False
