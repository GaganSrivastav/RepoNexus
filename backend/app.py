"""Flask application entry point for RepoNexus."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Ensure project root is on sys.path when running directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import AppConfig, load_config
from backend.routes.chat_routes import chat_bp
from backend.routes.repository_routes import repository_bp
from backend.services.database_service import DatabaseService
from backend.services.ingestion_service import IngestionService
from backend.services.rag_service import RAGService


def create_app(
    ingestion_service: IngestionService | None = None,
    database_service: DatabaseService | None = None,
    rag_service: RAGService | None = None,
    config: AppConfig | None = None,
) -> Flask:
    """Create and configure the RepoNexus Flask application."""

    cfg = config or load_config()

    flask_app = Flask(__name__)

    flask_app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    flask_app.config["JSON_SORT_KEYS"] = False

    cors_origins = os.environ.get("CORS_ORIGINS", "*")
    CORS(flask_app, resources={r"/*": {"origins": cors_origins}})

    # Initialize PostgreSQL database service.
    db = database_service or DatabaseService(
        cfg.database_url,
        connect_timeout=cfg.db_connect_timeout,
        lazy_init=cfg.is_serverless,
    )

    # Initialize RAG service.
    rag = rag_service or RAGService(config=cfg, lazy_init=cfg.is_serverless)

    # Initialize ingestion service.
    if ingestion_service is None:
        ingestion = IngestionService(
            rag_service=rag,
            database_service=db,
            max_file_size_bytes=cfg.max_file_size_bytes,
            max_files_to_fetch=cfg.max_files_to_fetch,
        )
    else:
        ingestion = ingestion_service

        if ingestion.rag_service is None:
            ingestion.rag_service = rag

        if ingestion.database_service is None:
            ingestion.database_service = db

    # Register application services.
    flask_app.extensions["database_service"] = db
    flask_app.extensions["rag_service"] = rag
    flask_app.extensions["ingestion_service"] = ingestion

    @flask_app.route("/")
    def home():
        # Serve the frontend UI to browsers; keep JSON response for API/health callers.
        accept_header = request.headers.get("Accept", "")
        if "text/html" in accept_header and (FRONTEND_DIR / "index.html").is_file():
            return send_from_directory(FRONTEND_DIR, "index.html")

        return jsonify(
            {
                "project": "RepoNexus",
                "message": "Welcome to RepoNexus!",
                "status": "Running",
            }
        )

    @flask_app.route("/index.html")
    @flask_app.route("/style.css")
    @flask_app.route("/script.js")
    def serve_frontend_root_assets():
        asset_name = request.path.lstrip("/")
        return send_from_directory(FRONTEND_DIR, asset_name)

    @flask_app.route("/frontend/")
    @flask_app.route("/frontend/<path:filename>")
    def serve_frontend_dir(filename: str = "index.html"):
        return send_from_directory(FRONTEND_DIR, filename)

    @flask_app.route("/health")
    def health():
        return jsonify({"status": "healthy"})

    # Register API blueprints.
    flask_app.register_blueprint(repository_bp)
    flask_app.register_blueprint(chat_bp)

    @flask_app.errorhandler(404)
    def handle_not_found(_err):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Requested endpoint was not found.",
                    "error_code": "not_found",
                }
            ),
            404,
        )

    @flask_app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "HTTP method not allowed for this endpoint.",
                    "error_code": "method_not_allowed",
                }
            ),
            405,
        )

    @flask_app.errorhandler(413)
    def handle_payload_too_large(_err):
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Request payload exceeds the 64 KB limit.",
                    "error_code": "payload_too_large",
                }
            ),
            413,
        )

    return flask_app


app = create_app()


if __name__ == "__main__":
    cfg = load_config()
    port = int(os.environ.get("PORT", "5000"))
    host = "0.0.0.0" if (cfg.is_production or "PORT" in os.environ) else "127.0.0.1"
    debug_mode = False if cfg.is_production else os.environ.get("FLASK_DEBUG", "1") == "1"
    # Disable Werkzeug's reloader by default to prevent double-loading PyTorch/SentenceTransformers in 7.8 GB RAM.
    use_reloader = False if cfg.is_production else os.environ.get("FLASK_USE_RELOADER", "0") == "1"

    app.run(
        host=host,
        port=port,
        debug=debug_mode,
        use_reloader=use_reloader,
    )
