"""Repository analysis and cached-repository API endpoints."""

from __future__ import annotations

import os

from flask import Blueprint, current_app, jsonify, request

from backend.services.github_service import GitHubServiceError
from backend.services.ingestion_service import IngestionService
from backend.utils.validators import RepoValidationError, rate_limiter


repository_bp = Blueprint("repository_routes", __name__)


def _get_ingestion_service() -> IngestionService:
    service = current_app.extensions.get("ingestion_service")
    if service is None:
        service = IngestionService()
        current_app.extensions["ingestion_service"] = service
    return service


@repository_bp.route("/api/analyze", methods=["POST"])
def analyze_repository():
    """Validate a GitHub repository URL and return structured code intelligence."""
    if not current_app.config.get("TESTING"):
        client_ip = (request.headers.get("X-Forwarded-For") or request.remote_addr or "unknown").split(",")[0].strip()
        max_reqs = int(os.environ.get("REPONEXUS_ANALYZE_RATE_LIMIT", "20"))
        allowed, retry_after = rate_limiter.allow(f"analyze:{client_ip}", max_reqs, 600)
        if not allowed:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": f"Too many analysis requests. Please retry in {retry_after} seconds.",
                        "error_code": "rate_limit_exceeded",
                    }
                ),
                429,
            )

    if not request.is_json:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Request body must be valid JSON with Content-Type: application/json.",
                    "error_code": "invalid_content_type",
                }
            ),
            400,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Malformed JSON payload.",
                    "error_code": "malformed_json",
                }
            ),
            400,
        )

    repo_url = payload.get("repo_url")
    github_token = payload.get("github_token")

    try:
        ingestion_service = _get_ingestion_service()
        result = ingestion_service.analyze_repository(repo_url, github_token=github_token)
        return jsonify(result), 200
    except RepoValidationError as exc:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": exc.message,
                    "error_code": "invalid_repo_url",
                }
            ),
            exc.status_code,
        )
    except GitHubServiceError as exc:
        response_body = {
            "status": "error",
            "error": exc.message,
            "error_code": exc.error_code,
        }
        if exc.details:
            response_body["details"] = exc.details
        return jsonify(response_body), exc.status_code
    except Exception:
        current_app.logger.exception("Unexpected error during repository analysis")
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "An unexpected server error occurred while analyzing the repository.",
                    "error_code": "internal_server_error",
                }
            ),
            500,
        )


@repository_bp.route("/api/repositories", methods=["GET"])
def list_repositories():
    """Return recently analyzed repositories stored in PostgreSQL."""
    db = current_app.extensions.get("database_service")
    if db is None:
        return jsonify({"status": "success", "repositories": []}), 200
    return jsonify({"status": "success", "repositories": db.list_recent_repositories()}), 200


@repository_bp.route("/api/repositories/<owner>/<repo>", methods=["GET"])
def get_saved_repository(owner: str, repo: str):
    """Fetch a previously analyzed repository payload from PostgreSQL."""
    db = current_app.extensions.get("database_service")
    if db is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Database service unavailable.",
                    "error_code": "database_unavailable",
                }
            ),
            503,
        )
    record = db.get_repository_analysis(f"{owner}/{repo}")
    if record is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": f"No stored analysis found for {owner}/{repo}.",
                    "error_code": "repository_not_indexed",
                }
            ),
            404,
        )
    return jsonify(record), 200
