"""Repository ingestion pipeline: filtering, tree building, fetching, and AST orchestration."""

from __future__ import annotations

from collections import Counter
import logging
from pathlib import PurePosixPath
from typing import Any

from backend.config import load_config
from backend.services.code_parser import CodeParser, ParsedFileResult, detect_language
from backend.services.dependency_analyzer import COMMON_ENTRY_FILENAMES, DependencyAnalyzer
from backend.services.github_service import GitHubService
from backend.utils.validators import parse_github_url


IGNORED_DIRS = {
    ".git",
    ".github",
    ".gitlab",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    ".cache",
    "node_modules",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    "build",
    "dist",
    "target",
    "out",
    "coverage",
    "vendor",
    "bin",
    "obj",
}

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".lib",
    ".class", ".jar", ".war", ".ear", ".pyc", ".pyo", ".pyd",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".mp3", ".wav", ".ogg", ".mp4", ".mov", ".avi", ".webm",
    ".wasm", ".sqlite", ".sqlite3", ".db", ".pkl", ".parquet",
}

IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
    ".ds_store",
    "thumbs.db",
}

MAX_FILE_SIZE_BYTES = 150 * 1024  # 150 KB per source file
MAX_FILES_TO_FETCH = 40
MAX_PREVIEW_CHARS = 8000
MAX_ASCII_TREE_LINES = 60


class IngestionService:
    """Coordinates GitHub fetching, filtering, Tree-sitter parsing, and dependency analysis."""

    def __init__(
        self,
        github_service: GitHubService | None = None,
        code_parser: CodeParser | None = None,
        dependency_analyzer: DependencyAnalyzer | None = None,
        rag_service: Any | None = None,
        database_service: Any | None = None,
        max_file_size_bytes: int | None = None,
        max_files_to_fetch: int | None = None,
    ) -> None:
        cfg = load_config()
        self.github_service = github_service or GitHubService(token=cfg.github_token)
        self.code_parser = code_parser or CodeParser()
        self.dependency_analyzer = dependency_analyzer or DependencyAnalyzer()
        self.rag_service = rag_service
        self.database_service = database_service
        self.max_file_size_bytes = (
            max_file_size_bytes if max_file_size_bytes is not None else cfg.max_file_size_bytes
        )
        self.max_files_to_fetch = (
            max_files_to_fetch if max_files_to_fetch is not None else cfg.max_files_to_fetch
        )

    @staticmethod
    def should_ignore_path(path: str) -> bool:
        """Return True if the path resides in an ignored directory or is binary/generated."""
        posix = PurePosixPath(path)
        parts = posix.parts
        if any(part in IGNORED_DIRS for part in parts[:-1]):
            return True

        filename = posix.name.lower()
        if filename in IGNORED_FILENAMES:
            return True
        if filename.endswith((".min.js", ".min.css", ".map")):
            return True

        ext = posix.suffix.lower()
        return ext in BINARY_EXTENSIONS

    @staticmethod
    def _prioritize_source_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Rank entry points and shallow source files first when capping file fetches."""

        def sort_key(entry: dict[str, Any]) -> tuple[int, int, str]:
            path = entry["path"]
            filename = PurePosixPath(path).name
            depth = len(PurePosixPath(path).parts)
            is_entry = 0 if filename in COMMON_ENTRY_FILENAMES else 1
            return (is_entry, depth, path)

        return sorted(entries, key=sort_key)

    @staticmethod
    def build_directory_structure(
        repo_name: str,
        filtered_paths: list[str],
    ) -> dict[str, Any]:
        """Build a nested tree representation and bounded ASCII preview string."""
        root: dict[str, Any] = {}
        top_level_dirs: set[str] = set()

        for path in sorted(filtered_paths):
            parts = path.split("/")
            if len(parts) > 1:
                top_level_dirs.add(parts[0])
            cursor = root
            for idx, part in enumerate(parts):
                is_file = idx == len(parts) - 1
                if is_file:
                    cursor.setdefault(part, None)
                else:
                    if part not in cursor or cursor[part] is None:
                        cursor[part] = {}
                    cursor = cursor[part]

        ascii_lines = [f"{repo_name}/"]

        def walk(node: dict[str, Any], prefix: str) -> None:
            if len(ascii_lines) >= MAX_ASCII_TREE_LINES:
                return
            # Directories first, then files
            items = sorted(
                node.items(),
                key=lambda kv: (kv[1] is None, kv[0].lower()),
            )
            for idx, (name, child) in enumerate(items):
                if len(ascii_lines) >= MAX_ASCII_TREE_LINES:
                    ascii_lines.append(f"{prefix}└── ... (tree preview truncated)")
                    return
                is_last = idx == len(items) - 1
                connector = "└── " if is_last else "├── "
                suffix = "/" if child is not None else ""
                ascii_lines.append(f"{prefix}{connector}{name}{suffix}")
                if isinstance(child, dict):
                    extension = "    " if is_last else "│   "
                    walk(child, prefix + extension)

        walk(root, "")

        return {
            "top_level_directories": sorted(top_level_dirs),
            "ascii_tree": "\n".join(ascii_lines),
            "tree": root,
        }

    def _call_github(self, method_name: str, *args: Any, token_override: str | None = None) -> Any:
        fn = getattr(self.github_service, method_name)
        if token_override:
            try:
                return fn(*args, token_override=token_override)
            except TypeError:
                return fn(*args)
        return fn(*args)

    def analyze_repository(
        self, repo_url: str, github_token: str | None = None
    ) -> dict[str, Any]:
        """Execute end-to-end GitHub ingestion, Tree-sitter AST, vector indexing, and persistence."""
        parsed_url = parse_github_url(repo_url)
        clean_token = github_token.strip() if isinstance(github_token, str) and github_token.strip() else None

        repo_meta = self._call_github(
            "fetch_repository_metadata",
            parsed_url.owner,
            parsed_url.repo,
            token_override=clean_token,
        )

        default_branch = repo_meta["default_branch"]
        raw_tree, git_tree_truncated = self._call_github(
            "fetch_repository_tree",
            parsed_url.owner,
            parsed_url.repo,
            default_branch,
            token_override=clean_token,
        )

        blob_entries = [entry for entry in raw_tree if entry.get("type") == "blob" and entry.get("path")]
        total_file_count = len(blob_entries)

        filtered_blobs = [
            entry for entry in blob_entries if not self.should_ignore_path(entry["path"])
        ]
        filtered_paths = [entry["path"] for entry in filtered_blobs]

        # Detect supported programming languages across all non-ignored repository files
        lang_counter: Counter[str] = Counter()
        supported_entries: list[dict[str, Any]] = []
        skipped_oversized = 0

        for entry in filtered_blobs:
            lang = detect_language(entry["path"])
            if not lang:
                continue
            lang_counter[lang] += 1
            size = int(entry.get("size") or 0)
            if size > self.max_file_size_bytes:
                skipped_oversized += 1
                continue
            supported_entries.append({**entry, "language": lang})

        total_supported_files = sum(lang_counter.values())
        language_breakdown = [
            {
                "language": lang,
                "file_count": count,
                "percentage": round((count / total_supported_files) * 100, 1)
                if total_supported_files > 0
                else 0.0,
            }
            for lang, count in lang_counter.most_common()
        ]

        prioritized = self._prioritize_source_entries(supported_entries)
        selected_entries = prioritized[: self.max_files_to_fetch]
        capped_by_file_limit = len(prioritized) > self.max_files_to_fetch

        selected_paths = [entry["path"] for entry in selected_entries]
        entry_lookup = {entry["path"]: entry for entry in selected_entries}

        fetched_contents = self._call_github(
            "fetch_files_batch",
            parsed_url.owner,
            parsed_url.repo,
            default_branch,
            selected_paths,
            self.max_file_size_bytes,
            token_override=clean_token,
        )

        indexed_files: list[dict[str, Any]] = []
        source_records: list[dict[str, Any]] = []
        parsed_results: list[ParsedFileResult] = []
        all_classes: list[dict[str, Any]] = []
        all_functions: list[dict[str, Any]] = []

        for path in selected_paths:
            content = fetched_contents.get(path)
            if content is None:
                continue

            entry_meta = entry_lookup[path]
            language = entry_meta["language"]
            parsed_ast = self.code_parser.parse_file(path, content, language=language)
            parsed_results.append(parsed_ast)

            all_classes.extend(parsed_ast.classes)
            all_functions.extend(parsed_ast.functions)
            source_records.append(
                {
                    "path": path,
                    "language": language,
                    "content": content,
                    "classes": parsed_ast.classes,
                    "functions": parsed_ast.functions,
                }
            )

            preview = content[:MAX_PREVIEW_CHARS]
            indexed_files.append(
                {
                    "path": path,
                    "language": language,
                    "size_bytes": len(content.encode("utf-8", errors="replace")),
                    "line_count": len(content.splitlines()),
                    "class_count": len(parsed_ast.classes),
                    "function_count": len(parsed_ast.functions),
                    "import_count": len(parsed_ast.imports),
                    "has_syntax_errors": parsed_ast.has_syntax_errors,
                    "content_preview": preview,
                    "preview_truncated": len(content) > MAX_PREVIEW_CHARS,
                }
            )

        dir_structure = self.build_directory_structure(repo_meta["name"], filtered_paths)
        dep_report = self.dependency_analyzer.analyze(
            parsed_files=parsed_results,
            all_repo_paths=filtered_paths,
            repository_meta=repo_meta,
            language_breakdown=language_breakdown,
            top_level_dirs=dir_structure["top_level_directories"],
        )

        is_partial = git_tree_truncated or capped_by_file_limit or skipped_oversized > 0
        analysis_status = "partial" if is_partial else "completed"

        response_payload = {
            "status": "success",
            "analysis_status": analysis_status,
            "repository": repo_meta,
            "total_file_count": total_file_count,
            "filtered_file_count": len(filtered_paths),
            "supported_file_count": total_supported_files,
            "indexed_file_count": len(indexed_files),
            "supported_language_breakdown": language_breakdown,
            "directory_structure": dir_structure,
            "indexed_files": indexed_files,
            "extracted_symbols": {
                "classes": all_classes,
                "functions": all_functions,
            },
            "dependencies": dep_report["dependencies"],
            "entry_points": dep_report["entry_points"],
            "architecture_summary": {
                **dep_report["architecture_summary"],
                "limits_applied": {
                    "max_files_to_fetch": self.max_files_to_fetch,
                    "max_file_size_bytes": self.max_file_size_bytes,
                    "skipped_oversized_files": skipped_oversized,
                    "capped_by_file_limit": capped_by_file_limit,
                    "github_tree_truncated": git_tree_truncated,
                },
            },
        }

        # Vector indexing into PostgreSQL + pgvector via Sentence Transformers
        vector_index: dict[str, Any] = {"status": "not_configured", "chunks_indexed": 0}
        if self.rag_service is not None:
            try:
                vector_index = self.rag_service.index_repository(
                    repo_slug=repo_meta["full_name"],
                    source_records=source_records,
                    architecture_summary=response_payload["architecture_summary"],
                    entry_points=dep_report["entry_points"],
                    dependencies=dep_report["dependencies"],
                )
            except Exception as exc:
                logging.getLogger(__name__).exception("Vector indexing failed")
                vector_index = {
                    "status": "error",
                    "chunks_indexed": 0,
                    "error": str(exc),
                }

        response_payload["vector_index"] = vector_index

        # Persist analysis metadata in PostgreSQL
        if self.database_service is not None:
            try:
                self.database_service.save_repository_analysis(
                    repo_slug=repo_meta["full_name"],
                    repo_url=parsed_url.normalized_url,
                    analysis_data=response_payload,
                    indexed_chunks_count=int(vector_index.get("chunks_indexed") or 0),
                    vector_status=str(vector_index.get("status") or "unknown"),
                )
            except Exception:
                logging.getLogger(__name__).exception(
                    "Failed to save repository analysis to PostgreSQL"
                )

        return response_payload
