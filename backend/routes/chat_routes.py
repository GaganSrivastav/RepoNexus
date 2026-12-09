
"""Code Intelligence RAG chat, PostgreSQL history, and configuration endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv, set_key
from flask import Blueprint, current_app, jsonify, request

from backend.config import load_config
from backend.utils.validators import RepoValidationError, parse_github_url, rate_limiter


chat_bp = Blueprint("chat_routes", __name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

ALLOWED_SETTING_KEYS = {
    "github_token": "GITHUB_TOKEN",
    "llm_api_key": "OPENAI_API_KEY",
    "llm_base_url": "OPENAI_BASE_URL",
    "llm_model": "OPENAI_MODEL",
}


# ---------------------------------------------------------------------------
# Permanent API settings
# ---------------------------------------------------------------------------

def _is_local_settings_request() -> bool:
    """Allow .env settings writes only on local non-production Flask instances."""
    cfg = load_config()
    if cfg.is_production:
        return False

    # Reject proxied requests so X-Forwarded-For cannot impersonate localhost.
    if request.headers.get("X-Forwarded-For"):
        return False

    remote = request.remote_addr or ""
    if remote not in {"127.0.0.1", "::1"}:
        return False

    host_header = (request.host or "").split(":")[0].lower()
    if host_header and host_header not in {"127.0.0.1", "localhost"}:
        return False

    origin = request.headers.get("Origin")
    if origin:
        parsed = urlparse(origin)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
            return False

    return True


@chat_bp.route("/api/config/settings", methods=["GET"])
def get_config_settings():
    """Return non-secret settings for the Settings page."""

    cfg = load_config()

    return jsonify({
        "status": "success",
        "editable_locally": not cfg.is_production,
        "github_token_configured": bool(cfg.github_token),
        "llm_api_key_configured": bool(cfg.openai_api_key),
        "llm_base_url": cfg.openai_base_url or "",
        "llm_model": cfg.openai_model,
    }), 200


@chat_bp.route("/api/config/settings", methods=["POST"])
def save_config_settings():
    """Save API settings permanently in the project's .env file."""

    if not _is_local_settings_request():
        return jsonify({
            "status": "error",
            "error": (
                "Permanent .env settings can only be changed locally. "
                "In production, configure environment variables in Render."
            ),
            "error_code": "settings_forbidden",
        }), 403

    if not request.is_json:
        return jsonify({
            "status": "error",
            "error": "JSON request required.",
        }), 400

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return jsonify({
            "status": "error",
            "error": "Invalid settings payload.",
        }), 400

    values = {}

    for field, env_key in ALLOWED_SETTING_KEYS.items():
        if field not in payload:
            continue

        value = payload[field]

        if not isinstance(value, str):
            return jsonify({
                "status": "error",
                "error": f"Invalid value for {field}.",
            }), 400

        value = value.strip()

        # Blank values preserve existing credentials/settings.
        if value:
            if "\n" in value or "\r" in value:
                return jsonify({
                    "status": "error",
                    "error": f"Invalid value for {field}.",
                }), 400

            if field == "llm_base_url":
                parsed_url = urlparse(value)
                if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
                    return jsonify({
                        "status": "error",
                        "error": "LLM Base URL must be a valid http:// or https:// URL.",
                    }), 400

            values[env_key] = value

    try:
        # Preserve all unrelated .env entries.
        for env_key, value in values.items():
            set_key(
                str(ENV_FILE),
                env_key,
                value,
                quote_mode="always",
            )

            # Update the current Flask process immediately.
            os.environ[env_key] = value

        # Reload environment and application configuration.
        load_dotenv(ENV_FILE, override=True)
        cfg = load_config()

        # Update the existing RAG service without rebuilding embeddings
        # or modifying PostgreSQL data.
        rag_service = current_app.extensions.get("rag_service")

        if rag_service is not None:
            rag_service.config = cfg

        # Update the GitHub token used by the existing ingestion service.
        ingestion_service = current_app.extensions.get(
            "ingestion_service"
        )

        if ingestion_service is not None:
            ingestion_service.github_service.token = cfg.github_token

        return jsonify({
            "status": "success",
            "message": "Settings saved permanently to .env.",
            "editable_locally": not cfg.is_production,
            "github_token_configured": bool(cfg.github_token),
            "llm_api_key_configured": bool(cfg.openai_api_key),
            "llm_model": cfg.openai_model,
            "llm_base_url": cfg.openai_base_url or "",
        }), 200

    except Exception:
        current_app.logger.exception("Failed to save API settings.")

        return jsonify({
            "status": "error",
            "error": "Could not save settings. Check the backend terminal.",
        }), 500


# ---------------------------------------------------------------------------
# Repository identification
# ---------------------------------------------------------------------------

def _resolve_repo_slug(payload: dict) -> str | None:
    repo_slug = payload.get("repo_slug")

    if isinstance(repo_slug, str) and "/" in repo_slug.strip():
        return repo_slug.strip()

    repo_url = payload.get("repo_url")

    if isinstance(repo_url, str) and repo_url.strip():
        return parse_github_url(repo_url).slug

    return None


# ---------------------------------------------------------------------------
# RAG chat
# ---------------------------------------------------------------------------

@chat_bp.route("/api/chat", methods=["POST"])
def chat_with_repository():
    """Answer questions about an indexed repository using PostgreSQL + pgvector."""
    if not current_app.config.get("TESTING"):
        client_ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "unknown").split(",")[0].strip()
        max_reqs = int(os.environ.get("REPONEXUS_CHAT_RATE_LIMIT", "60"))
        allowed, retry_after = rate_limiter.allow(f"chat:{client_ip}", max_reqs, 600)
        if not allowed:
            return (
                jsonify({
                    "status": "error",
                    "error": f"Too many chat requests. Please retry in {retry_after} seconds.",
                    "error_code": "rate_limit_exceeded",
                }),
                429,
            )

    if not request.is_json:
        return (
            jsonify({
                "status": "error",
                "error": "Request body must be valid JSON.",
                "error_code": "invalid_content_type",
            }),
            400,
        )

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):
        return (
            jsonify({
                "status": "error",
                "error": "Malformed JSON payload.",
                "error_code": "malformed_json",
            }),
            400,
        )

    question = payload.get("question")

    if not isinstance(question, str) or not question.strip():
        return (
            jsonify({
                "status": "error",
                "error": "Question must be a non-empty string.",
                "error_code": "empty_question",
            }),
            400,
        )

    if len(question.strip()) > 2000:
        return (
            jsonify({
                "status": "error",
                "error": "Question exceeds the 2,000-character limit.",
                "error_code": "question_too_long",
            }),
            400,
        )

    try:
        repo_slug = _resolve_repo_slug(payload)

    except RepoValidationError as exc:
        return (
            jsonify({
                "status": "error",
                "error": exc.message,
                "error_code": "invalid_repo_url",
            }),
            exc.status_code,
        )

    if not repo_slug:
        return (
            jsonify({
                "status": "error",
                "error": (
                    "Provide repo_slug (owner/repo) or repo_url "
                    "to query a repository."
                ),
                "error_code": "missing_repository",
            }),
            400,
        )

    rag_service = current_app.extensions.get("rag_service")
    db_service = current_app.extensions.get("database_service")

    if rag_service is None:
        return (
            jsonify({
                "status": "error",
                "error": "RAG service is not initialized.",
                "error_code": "rag_unavailable",
            }),
            503,
        )

    session_id = payload.get("session_id")

    # Use permanent backend configuration.
    # Do not accept API keys or model overrides from the browser.
    if db_service is not None:
        session_id = db_service.create_or_get_session(
            repo_slug,
            session_id=session_id,
        )

        prior_messages = db_service.get_chat_history(
            session_id=session_id,
            limit=12,
        )

    else:
        prior_messages = []

    rag_result = rag_service.answer_question(
        repo_slug=repo_slug,
        question=question.strip(),
        chat_history=prior_messages,
        llm_config=None,
    )

    if db_service is not None and session_id:
        db_service.append_chat_message(
            session_id=session_id,
            role="user",
            content=question.strip(),
            sources=[],
            mode="user",
        )

        db_service.append_chat_message(
            session_id=session_id,
            role="assistant",
            content=rag_result["answer"],
            sources=rag_result.get("sources") or [],
            mode=rag_result.get("mode", "rag_llm"),
        )

    return (
        jsonify({
            "status": "success",
            "session_id": session_id,
            "repo_slug": repo_slug,
            "mode": rag_result["mode"],
            "answer": rag_result["answer"],
            "sources": rag_result["sources"],
            "model_used": rag_result.get("model_used"),
        }),
        200,
    )


# ---------------------------------------------------------------------------
# PostgreSQL chat history
# ---------------------------------------------------------------------------

@chat_bp.route("/api/history", methods=["GET"])
def get_history():
    """Fetch persisted chat messages from PostgreSQL."""

    db_service = current_app.extensions.get("database_service")

    if db_service is None:
        return jsonify({
            "status": "success",
            "messages": [],
        }), 200

    repo_slug = request.args.get("repo_slug") or None
    session_id = request.args.get("session_id") or None

    messages = db_service.get_chat_history(
        repo_slug=repo_slug,
        session_id=session_id,
    )

    return jsonify({
        "status": "success",
        "messages": messages,
    }), 200


@chat_bp.route("/api/history", methods=["DELETE"])
def clear_history():
    """Clear persisted chat sessions and messages from PostgreSQL."""

    db_service = current_app.extensions.get("database_service")

    if db_service is None:
        return jsonify({
            "status": "success",
            "deleted_sessions": 0,
        }), 200

    repo_slug = request.args.get("repo_slug") or None
    session_id = request.args.get("session_id") or None

    deleted = db_service.clear_chat_history(
        repo_slug=repo_slug,
        session_id=session_id,
    )

    return jsonify({
        "status": "success",
        "deleted_sessions": deleted,
    }), 200


# ---------------------------------------------------------------------------
# Configuration status
# ---------------------------------------------------------------------------

@chat_bp.route("/api/config/status", methods=["GET"])
def config_status():
    """Report PostgreSQL, pgvector, embeddings, and LLM availability."""

    cfg = load_config()

    db_service = current_app.extensions.get("database_service")
    rag_service = current_app.extensions.get("rag_service")

    postgresql_ready = False
    pgvector_ready = False

    if db_service is not None:
        try:
            with db_service._connect() as conn:
                cur = conn.cursor()

                cur.execute("SELECT 1")
                postgresql_ready = cur.fetchone() is not None

                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM pg_extension
                        WHERE extname = %s
                    )
                    """,
                    ("vector",),
                )

                result = cur.fetchone()

                pgvector_ready = (
                    result is not None
                    and (
                        result.get("exists", False)
                        if isinstance(result, dict)
                        else result[0]
                    )
                )

        except Exception:
            current_app.logger.exception(
                "PostgreSQL/pgvector status check failed."
            )

            postgresql_ready = False
            pgvector_ready = False

    return (
        jsonify({
            "status": "success",
            "editable_locally": not cfg.is_production,
            "github_token_configured": bool(cfg.github_token),
            "llm_configured": bool(
                rag_service and rag_service.is_llm_configured()
            ),
            "llm_model": cfg.openai_model,
            "llm_base_url": (
                cfg.openai_base_url
                or "https://api.openai.com/v1"
            ),
            "embedding_model": cfg.embedding_model_name,
            "postgresql_ready": postgresql_ready,
            "pgvector_ready": pgvector_ready,
        }),
        200,
    )
