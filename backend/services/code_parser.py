"""Tree-sitter multi-language AST parser for RepoNexus Code Intelligence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tree_sitter import Language, Node, Parser
import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python


LANGUAGE_EXTENSIONS: dict[str, str] = {
    ".py": "Python",
    ".pyw": "Python",
    ".c": "C",
    ".h": "C",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".hh": "C++",
    ".hxx": "C++",
    ".java": "Java",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".jsx": "JavaScript",
}

SUPPORTED_LANGUAGES = ("Python", "C", "C++", "Java", "JavaScript")

_LANGUAGE_CAPSULES = {
    "Python": tree_sitter_python.language,
    "C": tree_sitter_c.language,
    "C++": tree_sitter_cpp.language,
    "Java": tree_sitter_java.language,
    "JavaScript": tree_sitter_javascript.language,
}


def detect_language(file_path: str) -> str | None:
    """Detect supported programming language from file extension."""
    ext = Path(file_path).suffix.lower()
    return LANGUAGE_EXTENSIONS.get(ext)


@dataclass
class ParsedFileResult:
    """Structured AST extraction result for one source file."""

    path: str
    language: str
    classes: list[dict[str, Any]] = field(default_factory=list)
    functions: list[dict[str, Any]] = field(default_factory=list)
    imports: list[dict[str, Any]] = field(default_factory=list)
    entry_signals: list[str] = field(default_factory=list)
    package_name: str | None = None
    has_syntax_errors: bool = False


class CodeParser:
    """Parses source files with Tree-sitter across Python, C, C++, Java, and JavaScript."""

    def __init__(self) -> None:
        self._languages: dict[str, Language] = {
            name: Language(factory()) for name, factory in _LANGUAGE_CAPSULES.items()
        }

    def _create_parser(self, language: str) -> Parser:
        return Parser(self._languages[language])

    @staticmethod
    def _node_text(node: Node | None, source_bytes: bytes) -> str:
        if node is None:
            return ""
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def _unquote(value: str) -> str:
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'", "`"}:
            return value[1:-1]
        if len(value) >= 2 and value.startswith("<") and value.endswith(">"):
            return value[1:-1]
        return value

    def parse_file(self, file_path: str, source_code: str, language: str | None = None) -> ParsedFileResult:
        """Parse a single source file with Tree-sitter and extract AST symbols and imports."""
        resolved_lang = language or detect_language(file_path)
        if resolved_lang not in self._languages:
            raise ValueError(f"Unsupported language for Tree-sitter parsing: {resolved_lang}")

        source_bytes = source_code.encode("utf-8", errors="replace")
        parser = self._create_parser(resolved_lang)
        tree = parser.parse(source_bytes)
        root = tree.root_node

        result = ParsedFileResult(
            path=file_path,
            language=resolved_lang,
            has_syntax_errors=bool(root.has_error),
        )

        if resolved_lang == "Python":
            self._extract_python(root, source_bytes, file_path, result)
        elif resolved_lang == "C":
            self._extract_c_or_cpp(root, source_bytes, file_path, result, is_cpp=False)
        elif resolved_lang == "C++":
            self._extract_c_or_cpp(root, source_bytes, file_path, result, is_cpp=True)
        elif resolved_lang == "Java":
            self._extract_java(root, source_bytes, file_path, result)
        elif resolved_lang == "JavaScript":
            self._extract_javascript(root, source_bytes, file_path, result)

        return result

    # ------------------------------------------------------------------
    # Python AST Extractor
    # ------------------------------------------------------------------
    def _extract_python(
        self,
        node: Node,
        src: bytes,
        file_path: str,
        result: ParsedFileResult,
        parent_class: str | None = None,
    ) -> None:
        for child in node.children:
            ntype = child.type

            if ntype == "class_definition":
                name_node = child.child_by_field_name("name")
                class_name = self._node_text(name_node, src)
                if class_name:
                    result.classes.append(
                        {
                            "name": class_name,
                            "kind": "class",
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "Python",
                        }
                    )
                body = child.child_by_field_name("body")
                if body is not None:
                    self._extract_python(body, src, file_path, result, parent_class=class_name or parent_class)

            elif ntype == "function_definition":
                name_node = child.child_by_field_name("name")
                fn_name = self._node_text(name_node, src)
                if fn_name:
                    result.functions.append(
                        {
                            "name": fn_name,
                            "kind": "method" if parent_class else "function",
                            "parent": parent_class,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "Python",
                        }
                    )
                body = child.child_by_field_name("body")
                if body is not None:
                    self._extract_python(body, src, file_path, result, parent_class=parent_class)

            elif ntype == "import_statement":
                for sub in child.children:
                    if sub.type == "dotted_name":
                        mod = self._node_text(sub, src).strip()
                        if mod:
                            result.imports.append(
                                {"module": mod, "kind": "import", "line": child.start_point.row + 1}
                            )
                    elif sub.type == "aliased_import":
                        target = sub.child_by_field_name("name")
                        mod = self._node_text(target, src).strip()
                        if mod:
                            result.imports.append(
                                {"module": mod, "kind": "import", "line": child.start_point.row + 1}
                            )

            elif ntype == "import_from_statement":
                mod_node = child.child_by_field_name("module_name")
                mod_name = self._node_text(mod_node, src).strip()
                if not mod_name:
                    # Relative import like `from . import utils`
                    for sub in child.children:
                        if sub.type in {"relative_import", "dotted_name"}:
                            mod_name = self._node_text(sub, src).strip()
                            break
                if mod_name:
                    result.imports.append(
                        {"module": mod_name, "kind": "from_import", "line": child.start_point.row + 1}
                    )

            elif ntype == "if_statement":
                cond = child.child_by_field_name("condition")
                cond_text = self._node_text(cond, src)
                if "__name__" in cond_text and "__main__" in cond_text:
                    result.entry_signals.append("ast_main_guard")
                self._extract_python(child, src, file_path, result, parent_class=parent_class)

            elif ntype == "decorated_definition":
                self._extract_python(child, src, file_path, result, parent_class=parent_class)

    # ------------------------------------------------------------------
    # C / C++ AST Extractor
    # ------------------------------------------------------------------
    def _extract_c_or_cpp(
        self,
        node: Node,
        src: bytes,
        file_path: str,
        result: ParsedFileResult,
        is_cpp: bool,
        parent_class: str | None = None,
    ) -> None:
        lang_label = "C++" if is_cpp else "C"

        for child in node.children:
            ntype = child.type

            if ntype in {"class_specifier", "struct_specifier"}:
                body = child.child_by_field_name("body")
                name_node = child.child_by_field_name("name")
                type_name = self._node_text(name_node, src)
                if body is not None and type_name:
                    kind = "class" if ntype == "class_specifier" else "struct"
                    result.classes.append(
                        {
                            "name": type_name,
                            "kind": kind,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": lang_label,
                        }
                    )
                    self._extract_c_or_cpp(body, src, file_path, result, is_cpp=is_cpp, parent_class=type_name)

            elif ntype == "function_definition":
                fn_name = self._extract_c_function_name(child.child_by_field_name("declarator"), src)
                if fn_name:
                    result.functions.append(
                        {
                            "name": fn_name,
                            "kind": "method" if parent_class else "function",
                            "parent": parent_class,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": lang_label,
                        }
                    )
                    if fn_name == "main" and parent_class is None:
                        result.entry_signals.append("ast_main_function")

            elif ntype == "preproc_include":
                path_node = child.child_by_field_name("path")
                raw_path = self._node_text(path_node, src).strip()
                if raw_path:
                    is_system = raw_path.startswith("<")
                    result.imports.append(
                        {
                            "module": self._unquote(raw_path),
                            "kind": "system_include" if is_system else "local_include",
                            "line": child.start_point.row + 1,
                        }
                    )

            elif ntype in {"namespace_definition", "declaration_list", "linkage_specification"}:
                self._extract_c_or_cpp(child, src, file_path, result, is_cpp=is_cpp, parent_class=parent_class)

    def _extract_c_function_name(self, declarator: Node | None, src: bytes) -> str:
        if declarator is None:
            return ""
        if declarator.type in {"identifier", "field_identifier", "qualified_identifier"}:
            return self._node_text(declarator, src).strip()
        inner = declarator.child_by_field_name("declarator")
        if inner is not None:
            return self._extract_c_function_name(inner, src)
        for child in declarator.children:
            if child.type in {"function_declarator", "identifier", "field_identifier", "qualified_identifier"}:
                found = self._extract_c_function_name(child, src)
                if found:
                    return found
        return ""

    # ------------------------------------------------------------------
    # Java AST Extractor
    # ------------------------------------------------------------------
    def _extract_java(
        self,
        node: Node,
        src: bytes,
        file_path: str,
        result: ParsedFileResult,
        parent_class: str | None = None,
    ) -> None:
        for child in node.children:
            ntype = child.type

            if ntype == "package_declaration":
                for sub in child.children:
                    if sub.type in {"scoped_identifier", "identifier"}:
                        result.package_name = self._node_text(sub, src).strip()
                        break

            elif ntype == "import_declaration":
                text = self._node_text(child, src).strip()
                text = text.removeprefix("import").strip()
                text = text.removeprefix("static").strip()
                text = text.rstrip(";").strip()
                if text:
                    result.imports.append(
                        {"module": text, "kind": "import", "line": child.start_point.row + 1}
                    )

            elif ntype in {"class_declaration", "interface_declaration", "enum_declaration"}:
                name_node = child.child_by_field_name("name")
                cls_name = self._node_text(name_node, src)
                kind = ntype.removesuffix("_declaration")
                if cls_name:
                    result.classes.append(
                        {
                            "name": cls_name,
                            "kind": kind,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "Java",
                        }
                    )
                body = child.child_by_field_name("body")
                if body is not None:
                    self._extract_java(body, src, file_path, result, parent_class=cls_name or parent_class)

            elif ntype in {"method_declaration", "constructor_declaration"}:
                name_node = child.child_by_field_name("name")
                method_name = self._node_text(name_node, src)
                if method_name:
                    result.functions.append(
                        {
                            "name": method_name,
                            "kind": "constructor" if ntype == "constructor_declaration" else "method",
                            "parent": parent_class,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "Java",
                        }
                    )
                if ntype == "method_declaration" and method_name == "main":
                    mods_text = ""
                    for sub in child.children:
                        if sub.type == "modifiers":
                            mods_text = self._node_text(sub, src)
                            break
                    if "static" in mods_text and "public" in mods_text:
                        result.entry_signals.append("ast_java_main_method")

    # ------------------------------------------------------------------
    # JavaScript AST Extractor
    # ------------------------------------------------------------------
    def _extract_javascript(
        self,
        node: Node,
        src: bytes,
        file_path: str,
        result: ParsedFileResult,
        parent_class: str | None = None,
    ) -> None:
        for child in node.children:
            ntype = child.type

            if ntype == "import_statement":
                source_node = child.child_by_field_name("source")
                mod = self._unquote(self._node_text(source_node, src).strip())
                if mod:
                    result.imports.append(
                        {"module": mod, "kind": "es_import", "line": child.start_point.row + 1}
                    )

            elif ntype == "class_declaration":
                name_node = child.child_by_field_name("name")
                cls_name = self._node_text(name_node, src)
                if cls_name:
                    result.classes.append(
                        {
                            "name": cls_name,
                            "kind": "class",
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "JavaScript",
                        }
                    )
                body = child.child_by_field_name("body")
                if body is not None:
                    self._extract_javascript(body, src, file_path, result, parent_class=cls_name or parent_class)

            elif ntype in {"function_declaration", "generator_function_declaration"}:
                name_node = child.child_by_field_name("name")
                fn_name = self._node_text(name_node, src)
                if fn_name:
                    result.functions.append(
                        {
                            "name": fn_name,
                            "kind": "function",
                            "parent": parent_class,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "JavaScript",
                        }
                    )
                body = child.child_by_field_name("body")
                if body is not None:
                    self._extract_javascript(body, src, file_path, result, parent_class=parent_class)

            elif ntype == "method_definition":
                name_node = child.child_by_field_name("name")
                method_name = self._node_text(name_node, src)
                if method_name:
                    result.functions.append(
                        {
                            "name": method_name,
                            "kind": "method",
                            "parent": parent_class,
                            "file": file_path,
                            "line": child.start_point.row + 1,
                            "language": "JavaScript",
                        }
                    )

            elif ntype in {"lexical_declaration", "variable_declaration"}:
                for decl in child.children:
                    if decl.type != "variable_declarator":
                        continue
                    var_name = self._node_text(decl.child_by_field_name("name"), src)
                    value_node = decl.child_by_field_name("value")
                    if value_node is not None and value_node.type in {"arrow_function", "function_expression"} and var_name:
                        result.functions.append(
                            {
                                "name": var_name,
                                "kind": "function",
                                "parent": parent_class,
                                "file": file_path,
                                "line": decl.start_point.row + 1,
                                "language": "JavaScript",
                            }
                        )
                    self._collect_js_require_calls(decl, src, result)

            elif ntype in {"export_statement", "expression_statement", "statement_block"}:
                self._collect_js_require_calls(child, src, result)
                self._extract_javascript(child, src, file_path, result, parent_class=parent_class)

    def _collect_js_require_calls(self, node: Node, src: bytes, result: ParsedFileResult) -> None:
        if node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            if self._node_text(fn_node, src).strip() == "require":
                args = node.child_by_field_name("arguments")
                if args is not None:
                    for arg in args.children:
                        if arg.type == "string":
                            mod = self._unquote(self._node_text(arg, src).strip())
                            if mod:
                                result.imports.append(
                                    {"module": mod, "kind": "commonjs_require", "line": node.start_point.row + 1}
                                )
                            break
        for child in node.children:
            self._collect_js_require_calls(child, src, result)
