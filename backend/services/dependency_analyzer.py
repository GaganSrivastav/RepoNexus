"""Cross-file dependency resolution, entry-point identification, and architecture summary."""

from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath
from typing import Any

from backend.services.code_parser import ParsedFileResult


COMMON_ENTRY_FILENAMES = {
    "app.py",
    "main.py",
    "run.py",
    "manage.py",
    "wsgi.py",
    "asgi.py",
    "server.py",
    "__main__.py",
    "index.js",
    "server.js",
    "app.js",
    "main.js",
    "main.c",
    "main.cpp",
    "main.cc",
    "Main.java",
    "Application.java",
}


class DependencyAnalyzer:
    """Resolves internal vs external imports and summarizes repository architecture."""

    def analyze(
        self,
        parsed_files: list[ParsedFileResult],
        all_repo_paths: list[str],
        repository_meta: dict[str, Any],
        language_breakdown: list[dict[str, Any]],
        top_level_dirs: list[str],
    ) -> dict[str, Any]:
        """Build cross-file dependency graph, entry points, and architecture summary."""
        repo_path_set = set(all_repo_paths)
        indexed_path_set = {pf.path for pf in parsed_files}
        candidate_paths = repo_path_set | indexed_path_set

        edges: list[dict[str, str]] = []
        edge_dedup: set[tuple[str, str, str]] = set()
        by_file: dict[str, dict[str, list[str]]] = {}
        external_counter: Counter[str] = Counter()
        incoming_counter: Counter[str] = Counter()

        for pf in parsed_files:
            internal_deps: list[str] = []
            external_deps: list[str] = []

            for imp in pf.imports:
                raw_module = imp["module"]
                resolved = self._resolve_internal_dependency(
                    source_path=pf.path,
                    language=pf.language,
                    module_name=raw_module,
                    import_kind=imp.get("kind", "import"),
                    candidate_paths=candidate_paths,
                )

                if resolved and resolved != pf.path:
                    if resolved not in internal_deps:
                        internal_deps.append(resolved)
                    edge_key = (pf.path, resolved, raw_module)
                    if edge_key not in edge_dedup:
                        edge_dedup.add(edge_key)
                        edges.append(
                            {
                                "source": pf.path,
                                "target": resolved,
                                "import": raw_module,
                            }
                        )
                        incoming_counter[resolved] += 1
                else:
                    pkg_root = self._external_package_name(raw_module, pf.language)
                    if pkg_root and pkg_root not in external_deps:
                        external_deps.append(pkg_root)
                    if pkg_root:
                        external_counter[pkg_root] += 1

            by_file[pf.path] = {
                "internal_dependencies": internal_deps,
                "external_dependencies": external_deps,
            }

        most_connected = [
            {"file": path, "imported_by_count": count}
            for path, count in incoming_counter.most_common(6)
        ]

        external_packages = [
            {"name": name, "reference_count": count}
            for name, count in external_counter.most_common(15)
        ]

        entry_points = self._identify_entry_points(parsed_files, all_repo_paths)
        architecture_summary = self._build_architecture_summary(
            repository_meta=repository_meta,
            parsed_files=parsed_files,
            language_breakdown=language_breakdown,
            top_level_dirs=top_level_dirs,
            entry_points=entry_points,
            edges=edges,
            most_connected=most_connected,
        )

        return {
            "dependencies": {
                "edge_count": len(edges),
                "edges": edges,
                "by_file": by_file,
                "external_packages": external_packages,
                "most_connected_files": most_connected,
            },
            "entry_points": entry_points,
            "architecture_summary": architecture_summary,
        }

    def _resolve_internal_dependency(
        self,
        source_path: str,
        language: str,
        module_name: str,
        import_kind: str,
        candidate_paths: set[str],
    ) -> str | None:
        source_dir = PurePosixPath(source_path).parent

        if language == "Python":
            if module_name.startswith("."):
                dots = len(module_name) - len(module_name.lstrip("."))
                rel_mod = module_name.lstrip(".")
                base_dir = source_dir
                for _ in range(max(0, dots - 1)):
                    base_dir = base_dir.parent
                rel_path = rel_mod.replace(".", "/") if rel_mod else ""
                candidates = []
                if rel_path:
                    candidates.append(str(base_dir / f"{rel_path}.py"))
                    candidates.append(str(base_dir / rel_path / "__init__.py"))
                else:
                    candidates.append(str(base_dir / "__init__.py"))
                for cand in candidates:
                    normalized = cand.lstrip("./")
                    if normalized in candidate_paths:
                        return normalized
            else:
                mod_path = module_name.replace(".", "/")
                for cand in (f"{mod_path}.py", f"{mod_path}/__init__.py"):
                    if cand in candidate_paths:
                        return cand
                # Support `src/` or subpackage-relative root resolution
                suffix_py = f"/{mod_path}.py"
                suffix_init = f"/{mod_path}/__init__.py"
                for path in candidate_paths:
                    if path.endswith(suffix_py) or path.endswith(suffix_init):
                        return path

        elif language == "JavaScript":
            if module_name.startswith("."):
                joined = PurePosixPath(self._normalize_posix(str(source_dir / module_name)))
                for ext in ("", ".js", ".mjs", ".cjs", ".jsx", "/index.js", "/index.jsx"):
                    cand = f"{joined}{ext}"
                    if cand in candidate_paths:
                        return cand

        elif language in {"C", "C++"} and import_kind == "local_include":
            rel_cand = self._normalize_posix(str(source_dir / module_name))
            if rel_cand in candidate_paths:
                return rel_cand
            for path in candidate_paths:
                if path == module_name or path.endswith(f"/{module_name}"):
                    return path

        elif language == "Java":
            if not module_name.endswith(".*"):
                java_rel = module_name.replace(".", "/") + ".java"
                for path in candidate_paths:
                    if path == java_rel or path.endswith(f"/{java_rel}"):
                        return path

        return None

    @staticmethod
    def _normalize_posix(raw_path: str) -> str:
        parts: list[str] = []
        for part in raw_path.split("/"):
            if not part or part == ".":
                continue
            if part == "..":
                if parts:
                    parts.pop()
            else:
                parts.append(part)
        return "/".join(parts)

    @staticmethod
    def _external_package_name(module_name: str, language: str) -> str:
        if language == "Python":
            if module_name.startswith("."):
                return ""
            return module_name.split(".")[0]
        if language == "JavaScript":
            if module_name.startswith("."):
                return ""
            if module_name.startswith("@"):
                parts = module_name.split("/")
                return "/".join(parts[:2]) if len(parts) >= 2 else module_name
            return module_name.split("/")[0]
        if language == "Java":
            parts = module_name.split(".")
            return ".".join(parts[:2]) if len(parts) >= 2 else module_name
        return module_name

    def _identify_entry_points(
        self,
        parsed_files: list[ParsedFileResult],
        all_repo_paths: list[str],
    ) -> list[dict[str, Any]]:
        entry_map: dict[str, dict[str, Any]] = {}

        for pf in parsed_files:
            filename = PurePosixPath(pf.path).name
            reasons = list(pf.entry_signals)
            if filename in COMMON_ENTRY_FILENAMES and "filename_convention" not in reasons:
                reasons.append("filename_convention")

            if reasons:
                entry_map[pf.path] = {
                    "path": pf.path,
                    "language": pf.language,
                    "reasons": reasons,
                }

        # Also check unparsed supported/convention paths in repo tree
        for path in all_repo_paths:
            if path in entry_map:
                continue
            filename = PurePosixPath(path).name
            if filename in COMMON_ENTRY_FILENAMES:
                entry_map[path] = {
                    "path": path,
                    "language": "Detected by filename",
                    "reasons": ["filename_convention"],
                }

        return sorted(entry_map.values(), key=lambda item: item["path"])

    @staticmethod
    def _build_architecture_summary(
        repository_meta: dict[str, Any],
        parsed_files: list[ParsedFileResult],
        language_breakdown: list[dict[str, Any]],
        top_level_dirs: list[str],
        entry_points: list[dict[str, Any]],
        edges: list[dict[str, str]],
        most_connected: list[dict[str, Any]],
    ) -> dict[str, Any]:
        full_name = repository_meta.get("full_name", "Repository")
        lang_names = [item["language"] for item in language_breakdown]
        primary_detected = lang_names[0] if lang_names else (repository_meta.get("primary_language") or "Unknown")

        total_classes = sum(len(pf.classes) for pf in parsed_files)
        total_functions = sum(len(pf.functions) for pf in parsed_files)
        entry_paths = [ep["path"] for ep in entry_points[:4]]

        summary_parts = [
            f"{full_name} primarily uses {primary_detected} across {len(parsed_files)} AST-indexed source files "
            f"({total_classes} classes/structs, {total_functions} functions/methods extracted via Tree-sitter)."
        ]
        if top_level_dirs:
            summary_parts.append(
                f"Top-level directories include {', '.join(top_level_dirs[:6])}."
            )
        if entry_paths:
            summary_parts.append(
                f"Likely entry points: {', '.join(entry_paths)}."
            )
        if edges:
            summary_parts.append(
                f"Detected {len(edges)} internal cross-file dependency links."
            )

        return {
            "overview": " ".join(summary_parts),
            "analysis_engine": "tree-sitter-ast",
            "top_level_directories": top_level_dirs,
            "indexed_file_count": len(parsed_files),
            "extracted_class_count": total_classes,
            "extracted_function_count": total_functions,
            "internal_dependency_count": len(edges),
            "key_modules": [item["file"] for item in most_connected[:4]],
        }
