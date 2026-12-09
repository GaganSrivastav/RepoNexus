"""Unit tests for URL validation, filtering, Tree-sitter parsing, and dependency analysis."""

import pytest

from backend.services.code_parser import CodeParser, detect_language
from backend.services.dependency_analyzer import DependencyAnalyzer
from backend.services.ingestion_service import IngestionService
from backend.utils.validators import RepoValidationError, parse_github_url


def test_parse_github_url_valid():
    parsed = parse_github_url("https://github.com/pallets/flask.git/")
    assert parsed.owner == "pallets"
    assert parsed.repo == "flask"
    assert parsed.slug == "pallets/flask"
    assert parsed.normalized_url == "https://github.com/pallets/flask"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "not-a-url",
        "ftp://github.com/pallets/flask",
        "https://gitlab.com/pallets/flask",
        "https://github.com/pallets",
        "https://github.com/pallets/flask/tree/main",
    ],
)
def test_parse_github_url_invalid(bad_url):
    with pytest.raises(RepoValidationError):
        parse_github_url(bad_url)


def test_ingestion_filtering_ignores_generated_and_binary_paths():
    assert IngestionService.should_ignore_path("node_modules/react/index.js")
    assert IngestionService.should_ignore_path(".git/config")
    assert IngestionService.should_ignore_path("venv/Lib/site-packages/app.py")
    assert IngestionService.should_ignore_path("dist/bundle.min.js")
    assert IngestionService.should_ignore_path("assets/logo.png")
    assert not IngestionService.should_ignore_path("backend/app.py")
    assert not IngestionService.should_ignore_path("src/main.cpp")


def test_tree_sitter_parses_all_five_supported_languages():
    parser = CodeParser()

    py_res = parser.parse_file(
        "app.py",
        "import os\nfrom utils.helpers import clean\n\nclass App:\n    def run(self):\n        pass\n\nif __name__ == '__main__':\n    pass\n",
    )
    assert py_res.language == "Python"
    assert [c["name"] for c in py_res.classes] == ["App"]
    assert [f["name"] for f in py_res.functions] == ["run"]
    assert [i["module"] for i in py_res.imports] == ["os", "utils.helpers"]
    assert "ast_main_guard" in py_res.entry_signals

    c_res = parser.parse_file(
        "main.c",
        '#include <stdio.h>\n#include "engine.h"\nstruct Node { int val; };\nint main(void) { return 0; }\n',
    )
    assert c_res.language == "C"
    assert [c["name"] for c in c_res.classes] == ["Node"]
    assert [f["name"] for f in c_res.functions] == ["main"]
    assert "ast_main_function" in c_res.entry_signals

    cpp_res = parser.parse_file(
        "engine.cpp",
        '#include <vector>\n#include "engine.hpp"\nclass Engine { public: void start() {} };\nint helper() { return 1; }\n',
    )
    assert cpp_res.language == "C++"
    assert [c["name"] for c in cpp_res.classes] == ["Engine"]
    assert sorted(f["name"] for f in cpp_res.functions) == ["helper", "start"]

    java_res = parser.parse_file(
        "src/Main.java",
        "package com.reponexus;\nimport java.util.List;\npublic class Main { public static void main(String[] args) {} }\n",
    )
    assert java_res.language == "Java"
    assert java_res.package_name == "com.reponexus"
    assert [c["name"] for c in java_res.classes] == ["Main"]
    assert "ast_java_main_method" in java_res.entry_signals

    js_res = parser.parse_file(
        "src/index.js",
        "import { boot } from './boot.js';\nconst fs = require('fs');\nclass Router { dispatch() {} }\nconst handle = () => {};\n",
    )
    assert js_res.language == "JavaScript"
    assert [c["name"] for c in js_res.classes] == ["Router"]
    assert sorted(f["name"] for f in js_res.functions) == ["dispatch", "handle"]
    assert [i["module"] for i in js_res.imports] == ["./boot.js", "fs"]


def test_dependency_analyzer_resolves_internal_edges():
    parser = CodeParser()
    parsed_app = parser.parse_file(
        "backend/app.py",
        "from flask import Flask\nfrom backend.utils import validate\ndef create_app(): pass\n",
    )
    parsed_utils = parser.parse_file(
        "backend/utils.py",
        "def validate(): return True\n",
    )

    analyzer = DependencyAnalyzer()
    report = analyzer.analyze(
        parsed_files=[parsed_app, parsed_utils],
        all_repo_paths=["backend/app.py", "backend/utils.py", "README.md"],
        repository_meta={"full_name": "acme/sample", "primary_language": "Python"},
        language_breakdown=[{"language": "Python", "file_count": 2, "percentage": 100.0}],
        top_level_dirs=["backend"],
    )

    deps = report["dependencies"]
    assert deps["edge_count"] == 1
    assert deps["edges"][0]["source"] == "backend/app.py"
    assert deps["edges"][0]["target"] == "backend/utils.py"
    assert any(p["name"] == "flask" for p in deps["external_packages"])
    assert any(ep["path"] == "backend/app.py" for ep in report["entry_points"])
    assert "acme/sample" in report["architecture_summary"]["overview"]


def test_detect_language_extensions():
    assert detect_language("script.py") == "Python"
    assert detect_language("header.hpp") == "C++"
    assert detect_language("module.mjs") == "JavaScript"
    assert detect_language("README.md") is None
