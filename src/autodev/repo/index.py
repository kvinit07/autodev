"""Code intelligence: file discovery, AST/regex symbol extraction, chunking, BM25 retrieval and a
PageRank-ranked repository map (inspired by Aider's repo-map) that fits any context budget."""

from __future__ import annotations

import ast
import fnmatch
import logging
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 512_000
MAX_FILES = 20_000
WINDOW = 80
OVERLAP = 15

LANGUAGES: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".vue": "javascript", ".svelte": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".go": "go", ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".scala": "java", ".cs": "csharp",
    ".rs": "rust", ".rb": "ruby", ".php": "php", ".swift": "swift",
    ".c": "c", ".h": "c", ".cc": "c", ".cpp": "c", ".hpp": "c", ".cxx": "c",
    ".sh": "shell", ".bash": "shell", ".sql": "sql", ".html": "html", ".css": "css", ".scss": "css",
    ".md": "text", ".rst": "text", ".txt": "text",
    ".toml": "config", ".yaml": "config", ".yml": "config", ".json": "config", ".cfg": "config", ".ini": "config",
}  # fmt: skip
SPECIAL_FILES = {"Makefile": "config", "Dockerfile": "config", "Gemfile": "ruby", "Rakefile": "ruby"}
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist", "build", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", ".idea", ".vscode", "target", "vendor", ".next", ".nuxt", ".autodev", "coverage",
    ".gradle", "site-packages", ".terraform", "bower_components",
}  # fmt: skip
SKIP_FILE_RE = re.compile(
    r"(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|Cargo\.lock|go\.sum|uv\.lock|composer\.lock|"
    r"Pipfile\.lock|\.min\.(?:js|css)|\.map|\.snap)$"
)
CODE_LANGS = {
    "python",
    "javascript",
    "typescript",
    "go",
    "java",
    "kotlin",
    "csharp",
    "rust",
    "ruby",
    "php",
    "swift",
    "c",
}

# --------------------------------------------------------------------------------------------------
# Tokenisation
# --------------------------------------------------------------------------------------------------
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "then",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "not",
        "no",
        "can",
        "should",
        "must",
        "when",
        "where",
        "which",
        "what",
        "how",
        "we",
        "you",
        "they",
        "he",
        "she",
        "our",
        "your",
        "their",
        "there",
        "def",
        "class",
        "return",
        "import",
        "self",
        "none",
        "true",
        "false",
        "null",
        "nil",
        "var",
        "let",
        "const",
        "function",
        "func",
        "fn",
        "pub",
        "public",
        "private",
        "protected",
        "static",
        "void",
        "int",
        "str",
        "string",
        "bool",
        "new",
        "else",
        "elif",
        "try",
        "except",
        "catch",
        "finally",
        "raise",
        "throw",
        "async",
        "await",
        "yield",
        "pass",
        "break",
        "continue",
        "lambda",
        "while",
        "do",
        "end",
        "use",
        "using",
        "package",
        "namespace",
    ]
)
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d{2,}")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z0-9])|[A-Z]?[a-z0-9]+|[A-Z]+")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/|(?:^|/)test_[^/]*$|_test\.\w+$|\.(?:test|spec)\.\w+$"
)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Code-aware tokens: identifiers plus their camelCase/snake_case parts, lower-cased and lightly stemmed."""
    tokens: list[str] = []
    for match in _WORD_RE.finditer(text):
        word = match.group(0)
        lower = word.lower()
        if len(lower) < 2 or lower in _STOPWORDS:
            continue
        tokens.append(_stem(lower))
        parts = [sub for piece in word.split("_") if piece for sub in _CAMEL_RE.findall(piece)]
        if len(parts) > 1:
            tokens.extend(_stem(p.lower()) for p in parts if len(p) > 1 and p.lower() not in _STOPWORDS)
    return tokens


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_len = [len(d) for d in docs]
        self.avgdl = (sum(self.doc_len) / len(docs)) if docs else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((idx, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: Iterable[str]) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in set(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for idx, tf in postings:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / (self.avgdl or 1.0))
                out[idx] += idf * tf * (self.k1 + 1) / denom
        return out

    def top(self, query: Iterable[str], k: int) -> list[tuple[int, float]]:
        return sorted(self.scores(query).items(), key=lambda kv: (-kv[1], kv[0]))[:k]


# --------------------------------------------------------------------------------------------------
# Symbols & chunks
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Symbol:
    name: str
    kind: str  # class | function | method | variable | interface | type | ...
    path: str
    line: int
    end_line: int
    signature: str
    parent: str | None = None

    @property
    def qualname(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    text: str
    symbol: str | None = None


def _clip(text: str, limit: int = 180) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _py_signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {node.name}({ast.unparse(node.args)})"
    if node.returns is not None:
        sig += f" -> {ast.unparse(node.returns)}"
    return sig


def python_symbols(path: str, source: str) -> list[Symbol]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    out: list[Symbol] = []

    def add(
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, kind: str, parent: str | None = None
    ) -> None:
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        end = node.end_lineno or node.lineno
        out.append(Symbol(node.name, kind, path, start, end, _clip(_py_signature(node)), parent))

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            add(node, "function")
        elif isinstance(node, ast.ClassDef):
            add(node, "class")
            for child in node.body:
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                    add(child, "method", node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and (target.id.isupper() or isinstance(node.value, ast.Call)):
                    line = ast.unparse(node).splitlines()[0]
                    out.append(
                        Symbol(
                            target.id,
                            "variable",
                            path,
                            node.lineno,
                            node.end_lineno or node.lineno,
                            _clip(line, 120),
                        )
                    )
    return out


_JS = [
    (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[<(]", "function"),
    (r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
    (
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][\w$]*\s*=>)",
        "function",
    ),
    (r"^\s*(?:export\s+)?(?:declare\s+)?interface\s+([A-Za-z_$][\w$]*)", "interface"),
    (r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*=", "type"),
    (r"^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][\w$]*)", "enum"),
    (
        r"^\s+(?:(?:public|private|protected|static|async|readonly|override|get|set)\s+)*([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\([^)]*\)\s*(?::\s*[^{=]+)?\{\s*$",
        "method",
    ),
]
_REGEX_RULES: dict[str, list[tuple[str, str]]] = {
    "javascript": _JS,
    "typescript": _JS,
    "go": [
        (r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*[\[(]", "function"),
        (r"^type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b", "class"),
        (r"^type\s+([A-Za-z_]\w*)\b", "type"),
    ],
    "java": [
        (r"^\s*(?:(?:public|private|protected|internal|static|final|abstract|sealed|open|data|partial)\s+)*(?:class|interface|enum|record|object|struct)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:(?:public|private|protected|static|final|abstract|synchronized|override|async|virtual)\s+)+[\w<>\[\],.?\s]*?\s([a-zA-Z_]\w*)\s*\([^;]*$", "method"),
    ],
    "kotlin": [
        (r"^\s*(?:(?:public|private|protected|internal|open|abstract|sealed|data|enum|inner)\s+)*(?:class|interface|object)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:(?:public|private|protected|internal|override|suspend|inline|open)\s+)*fun\s+(?:<[^>]+>\s*)?(?:[\w.]+\.)?([A-Za-z_]\w*)\s*\(", "function"),
    ],
    "csharp": [
        (r"^\s*(?:(?:public|private|protected|internal|static|sealed|abstract|partial)\s+)*(?:class|interface|enum|record|struct)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:(?:public|private|protected|internal|static|virtual|override|async|abstract)\s+)+[\w<>\[\],.?\s]*?\s([A-Za-z_]\w*)\s*\([^;]*$", "method"),
    ],
    "rust": [
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+([A-Za-z_]\w*)", "function"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|union)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*impl(?:<[^>]*>)?\s+(?:[\w:<>]+\s+for\s+)?([A-Za-z_]\w*)", "impl"),
    ],
    "ruby": [
        (r"^\s*def\s+(?:self\.)?([A-Za-z_]\w*[?!=]?)", "function"),
        (r"^\s*(?:class|module)\s+([A-Z]\w*)", "class"),
    ],
    "php": [
        (r"^\s*(?:(?:abstract|final)\s+)?(?:class|interface|trait|enum)\s+([A-Za-z_]\w*)", "class"),
        (r"^\s*(?:(?:public|private|protected|static|final|abstract)\s+)*function\s+&?([A-Za-z_]\w*)", "function"),
    ],
    "swift": [
        (r"^\s*(?:(?:public|private|internal|open|fileprivate|static|override|final)\s+)*func\s+([A-Za-z_]\w*)", "function"),
        (r"^\s*(?:(?:public|private|internal|open|final)\s+)*(?:class|struct|enum|protocol|extension|actor)\s+([A-Za-z_]\w*)", "class"),
    ],
    "c": [
        (r"^\s*(?:class|struct)\s+([A-Za-z_]\w*)\s*(?::[^{;]*)?\{?\s*$", "class"),
        (r"^[A-Za-z_][\w\s\*&:<>,]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{?\s*$", "function"),
    ],
}  # fmt: skip
_COMPILED_RULES = {lang: [(re.compile(p), kind) for p, kind in rules] for lang, rules in _REGEX_RULES.items()}
_KEYWORDS = frozenset(
    [
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "return",
        "function",
        "else",
        "new",
        "throw",
        "typeof",
        "await",
        "sizeof",
        "do",
        "try",
        "with",
        "elif",
    ]
)


def regex_symbols(path: str, source: str, lang: str) -> list[Symbol]:
    rules = _COMPILED_RULES.get(lang)
    if not rules:
        return []
    lines = source.splitlines()
    found: list[tuple[int, str, str, str]] = []
    for lineno, line in enumerate(lines, 1):
        if len(line) > 400:
            continue
        for pattern, kind in rules:
            match = pattern.match(line)
            if match and match.group(1) not in _KEYWORDS:
                found.append((lineno, match.group(1), kind, _clip(line.strip().rstrip("{").strip(), 160)))
                break
    symbols = []
    for i, (lineno, name, kind, sig) in enumerate(found):
        nxt = found[i + 1][0] - 1 if i + 1 < len(found) else len(lines)
        symbols.append(Symbol(name, kind, path, lineno, max(lineno, min(nxt, lineno + 400)), sig))
    return symbols


def language_for(path: str) -> str | None:
    name = path.rsplit("/", 1)[-1]
    if name in SPECIAL_FILES:
        return SPECIAL_FILES[name]
    return LANGUAGES.get(os.path.splitext(name)[1].lower())


def discover_files(root: Path, exclude: Iterable[str] = ()) -> list[str]:
    """Tracked + untracked-but-not-ignored source files (falls back to a filtered walk outside git)."""
    patterns = list(exclude)
    rels: list[str] = []
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, capture_output=True, timeout=120, check=True,
        ).stdout  # fmt: skip
        rels = [p for p in out.decode("utf-8", "replace").split("\0") if p]
    except (subprocess.SubprocessError, OSError):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            rels.extend(
                os.path.relpath(os.path.join(dirpath, f), root).replace(os.sep, "/") for f in filenames
            )
    result: list[str] = []
    for rel in sorted(set(rels)):
        parts = rel.split("/")
        if (
            any(p in SKIP_DIRS for p in parts[:-1])
            or SKIP_FILE_RE.search(parts[-1])
            or language_for(rel) is None
        ):
            continue
        if any(fnmatch.fnmatchcase(rel, pat) for pat in patterns):
            continue
        try:
            full = root / rel
            if not full.is_file() or full.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        result.append(rel)
        if len(result) >= MAX_FILES:
            log.warning("repository has more than %d files; indexing the first %d", MAX_FILES, MAX_FILES)
            break
    return result


def _windows(lines: list[str], start: int, end: int) -> Iterable[tuple[int, int]]:
    """1-based inclusive line windows covering [start, end]."""
    pos = start
    while pos <= end:
        stop = min(end, pos + WINDOW - 1)
        yield pos, stop
        if stop >= end:
            break
        pos = stop - OVERLAP + 1


def make_chunks(path: str, lines: list[str], symbols: list[Symbol]) -> list[Chunk]:
    def text(a: int, b: int) -> str:
        return "\n".join(lines[a - 1 : b])

    top = sorted((s for s in symbols if s.parent is None and s.kind != "variable"), key=lambda s: s.line)
    chunks: list[Chunk] = []
    covered = 0
    for sym in top:
        if sym.line <= covered:
            continue
        if sym.line > covered + 1:
            chunks.extend(
                Chunk(path, a, b, text(a, b)) for a, b in _windows(lines, covered + 1, sym.line - 1)
            )
        end = max(sym.line, min(sym.end_line, len(lines)))
        if end - sym.line + 1 <= WINDOW * 2:
            chunks.append(Chunk(path, sym.line, end, text(sym.line, end), sym.name))
        else:
            methods = sorted(
                (s for s in symbols if s.parent == sym.name and sym.line <= s.line <= end),
                key=lambda s: s.line,
            )
            if methods:
                header_end = max(sym.line, min(methods[0].line - 1, sym.line + WINDOW - 1))
                chunks.append(Chunk(path, sym.line, header_end, text(sym.line, header_end), sym.name))
                for m in methods:
                    m_end = min(m.end_line, end)
                    for a, b in _windows(lines, m.line, m_end):
                        chunks.append(Chunk(path, a, b, text(a, b), f"{sym.name}.{m.name}"))
            else:
                chunks.extend(
                    Chunk(path, a, b, text(a, b), sym.name) for a, b in _windows(lines, sym.line, end)
                )
        covered = max(covered, end)
    if covered < len(lines):
        chunks.extend(Chunk(path, a, b, text(a, b)) for a, b in _windows(lines, covered + 1, len(lines)))
    return [c for c in chunks if c.text.strip()]


def pagerank(
    nodes: list[str],
    edges: dict[str, dict[str, float]],
    personalization: dict[str, float],
    damping: float = 0.85,
    iters: int = 40,
) -> dict[str, float]:
    if not nodes:
        return {}
    total = sum(personalization.get(n, 0.0) for n in nodes)
    pers = (
        {n: personalization.get(n, 0.0) / total for n in nodes}
        if total > 0
        else {n: 1.0 / len(nodes) for n in nodes}
    )
    out_weight = {u: sum(t.values()) for u, t in edges.items()}
    rank = dict(pers)
    for _ in range(iters):
        nxt = {n: (1 - damping) * pers[n] for n in nodes}
        dangling = sum(rank[n] for n in nodes if out_weight.get(n, 0.0) <= 0)
        for u, targets in edges.items():
            weight = out_weight.get(u, 0.0)
            if weight <= 0:
                continue
            share = damping * rank[u] / weight
            for v, w in targets.items():
                nxt[v] += share * w
        for n in nodes:
            nxt[n] += damping * dangling * pers[n]
        rank = nxt
    return rank


# --------------------------------------------------------------------------------------------------
# The index
# --------------------------------------------------------------------------------------------------
class RepoIndex:
    def __init__(self, root: Path, exclude: Iterable[str] = ()) -> None:
        self.root = Path(root).resolve()
        self.exclude = list(exclude)
        self.files: list[str] = []
        self.symbols: dict[str, list[Symbol]] = {}
        self.chunks: list[Chunk] = []
        self.refs: dict[str, Counter[str]] = {}
        self._bm25: BM25 | None = None
        self._file_set: set[str] = set()

    @classmethod
    def build(cls, root: Path, exclude: Iterable[str] = ()) -> RepoIndex:
        index = cls(root, exclude)
        for rel in discover_files(index.root, index.exclude):
            index._ingest(rel)
        index.files.sort()
        log.info(
            "indexed %d files, %d symbols, %d chunks", len(index.files), index.symbol_count, len(index.chunks)
        )
        return index

    @property
    def symbol_count(self) -> int:
        return sum(len(s) for s in self.symbols.values())

    def _ingest(self, rel: str) -> None:
        full = self.root / rel
        try:
            raw = full.read_bytes()
        except OSError:
            return
        if b"\0" in raw[:8192] or len(raw) > MAX_FILE_BYTES:
            return
        source = raw.decode("utf-8", errors="replace")
        lang = language_for(rel) or "text"
        symbols = python_symbols(rel, source) if lang == "python" else regex_symbols(rel, source, lang)
        lines = source.splitlines()
        if rel not in self._file_set:
            self.files.append(rel)
            self._file_set.add(rel)
        self.symbols[rel] = symbols
        self.chunks.extend(make_chunks(rel, lines, symbols))
        if lang in CODE_LANGS:
            self.refs[rel] = Counter(_IDENT_RE.findall(source))
        self._bm25 = None

    def refresh(self, paths: Iterable[str]) -> None:
        """Re-index files after the agent edits/creates/deletes them."""
        targets = set(paths)
        if not targets:
            return
        self.chunks = [c for c in self.chunks if c.path not in targets]
        for rel in targets:
            self.symbols.pop(rel, None)
            self.refs.pop(rel, None)
            if (self.root / rel).is_file() and language_for(rel):
                self._ingest(rel)
            elif rel in self._file_set:
                self._file_set.discard(rel)
                self.files.remove(rel)
        self.files.sort()
        self._bm25 = None

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([tokenize(f"{c.path} {c.symbol or ''} {c.text}") for c in self.chunks])
        return self._bm25

    # --- queries -----------------------------------------------------------------------------
    def search(self, query: str, k: int = 8) -> list[tuple[Chunk, float]]:
        hits = self.bm25.top(tokenize(query), k * 3)
        results: list[tuple[Chunk, float]] = []
        seen: set[tuple[str, int]] = set()
        for idx, score in hits:
            chunk = self.chunks[idx]
            key = (chunk.path, chunk.start // WINDOW)
            if key in seen:
                continue
            seen.add(key)
            results.append((chunk, score))
            if len(results) >= k:
                break
        return results

    def find_symbol(self, name: str) -> list[Symbol]:
        parent, _, short = name.rpartition(".")
        exact = [
            s
            for syms in self.symbols.values()
            for s in syms
            if s.name == short and (not parent or s.parent == parent)
        ]
        if exact:
            return exact
        lowered = short.lower()
        return [s for syms in self.symbols.values() for s in syms if s.name.lower() == lowered]

    def file_ranks(self, focus_text: str = "", focus_files: Iterable[str] = ()) -> dict[str, float]:
        defines: dict[str, set[str]] = defaultdict(set)
        for path, syms in self.symbols.items():
            for sym in syms:
                if len(sym.name) >= 3:
                    defines[sym.name].add(path)
        edges: dict[str, dict[str, float]] = defaultdict(dict)
        for path, counter in self.refs.items():
            for ident, count in counter.items():
                owners = defines.get(ident)
                if not owners or len(owners) > 8:
                    continue
                for owner in owners:
                    if owner != path:
                        edges[path][owner] = edges[path].get(owner, 0.0) + math.sqrt(count)
        personalization: dict[str, float] = defaultdict(float)
        if focus_text.strip():
            per_file: dict[str, list[float]] = defaultdict(list)
            for idx, score in self.bm25.top(tokenize(focus_text), 40):
                per_file[self.chunks[idx].path].append(score)
            for path, scores in per_file.items():
                # best hit dominates; extra weak hits only nudge (summing favours big files with many chunks).
                # Tests mirror their subject's vocabulary, so they rank below the code under change.
                weight = 0.6 if _TEST_PATH_RE.search(path) else 1.0
                personalization[path] += weight * (max(scores) + 0.1 * (sum(scores) - max(scores)))
            lowered = focus_text.lower()
            for path in self.files:
                if path.lower() in lowered or (
                    len(base := path.rsplit("/", 1)[-1]) > 4 and base.lower() in lowered
                ):
                    personalization[path] += 10.0
        boost = max(personalization.values(), default=1.0) * 2
        for path in focus_files:
            if path in self._file_set:
                personalization[path] += boost
        ranks = pagerank(self.files, edges, personalization)
        if not personalization:
            return ranks
        # Damped PageRank alone favours hub files (utilities imported everywhere); blend in direct
        # relevance so files that actually match the ticket lead and their neighbours follow.
        top_rank = max(ranks.values(), default=0.0) or 1.0
        top_focus = max(personalization.values())
        return {
            p: 0.4 * ranks[p] / top_rank + 0.6 * personalization.get(p, 0.0) / top_focus for p in self.files
        }

    def repo_map(self, focus_text: str = "", focus_files: Iterable[str] = (), max_chars: int = 6_000) -> str:
        """Most relevant files with their key signatures, ranked by personalised PageRank, within a budget.

        Under tight budgets the top files keep as many signatures as fit instead of being dropped to a
        bare file list.
        """
        ranks = self.file_ranks(focus_text, focus_files)
        ordered = sorted(self.files, key=lambda p: (-ranks.get(p, 0.0), p))
        blocks: list[str] = []
        listed_only: list[str] = []
        used = 0
        for path in ordered:
            remaining = max_chars - used
            if remaining < len(path) + 3:
                break
            syms = [s for s in self.symbols.get(path, []) if s.kind != "variable"][:25]
            lines = [f"{path}:" if syms else path]
            size = len(lines[0]) + 1
            for sym in syms:
                line = f"  {sym.line:>5}: {'    ' if sym.parent else ''}{sym.signature}"
                if size + len(line) + 1 > remaining:
                    break
                lines.append(line)
                size += len(line) + 1
            if syms and len(lines) == 1:
                cost = len(path) + 2 + (0 if listed_only else len("(other files) "))
                if cost <= remaining:
                    listed_only.append(path)
                    used += cost
                continue
            blocks.append("\n".join(lines))
            used += size
        if listed_only:
            blocks.append("(other files) " + ", ".join(listed_only))
        return "\n".join(blocks)

    def references(self, name: str, limit: int = 15) -> list[tuple[str, int]]:
        counts = [(path, counter[name]) for path, counter in self.refs.items() if counter.get(name)]
        return sorted(counts, key=lambda kv: (-kv[1], kv[0]))[:limit]
