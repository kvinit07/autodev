from pathlib import Path

from autodev.repo.config import RepoConfig, detect_commands, load_repo_config, resolve_commands
from autodev.repo.index import WINDOW, RepoIndex, make_chunks, python_symbols, tokenize
from tests.conftest import make_repo

FILES = {
    "app/__init__.py": "",
    "app/payments.py": (
        '"""Payments."""\n\nTAX_RATE = 0.2\n\n\nclass PaymentProcessor:\n'
        "    def charge(self, amount: float) -> float:\n        return round(amount * (1 + TAX_RATE), 2)\n\n"
        "    def refund(self, payment_id: str) -> None:\n        raise NotImplementedError\n\n\n"
        "def compute_invoice_total(items: list[float]) -> float:\n    return sum(items)\n"
    ),
    "app/api.py": (
        "from app.payments import PaymentProcessor, compute_invoice_total\n\n\n"
        "def checkout(items):\n    processor = PaymentProcessor()\n    return processor.charge(compute_invoice_total(items))\n"
    ),
    "web/cart.ts": (
        "export interface CartItem { price: number }\n"
        "export function cartTotal(items: CartItem[]): number {\n  return items.reduce((s, i) => s + i.price, 0);\n}\n"
        "export const formatPrice = (n: number) => `$${n.toFixed(2)}`;\n"
        "export class CartStore {\n  add(item: CartItem) {\n    return item;\n  }\n}\n"
    ),
    "README.md": "# Shop\nA tiny shop.\n",
    "package-lock.json": "{}\n",
}


def build(tmp_path: Path) -> RepoIndex:
    return RepoIndex.build(make_repo(tmp_path / "repo", FILES))


def test_python_symbols_come_from_the_ast(tmp_path):
    index = build(tmp_path)
    symbols = {(s.qualname, s.kind) for s in index.symbols["app/payments.py"]}
    assert {
        ("PaymentProcessor", "class"),
        ("PaymentProcessor.charge", "method"),
        ("compute_invoice_total", "function"),
        ("TAX_RATE", "variable"),
    } <= symbols
    charge = index.find_symbol("PaymentProcessor.charge")[0]
    assert charge.signature == "def charge(self, amount: float) -> float"
    assert charge.path == "app/payments.py"


def test_regex_symbols_for_other_languages(tmp_path):
    kinds = {s.name: s.kind for s in build(tmp_path).symbols["web/cart.ts"]}
    assert kinds == {
        "CartItem": "interface",
        "cartTotal": "function",
        "formatPrice": "function",
        "CartStore": "class",
        "add": "method",
    }


def test_lockfiles_are_not_indexed(tmp_path):
    assert "package-lock.json" not in build(tmp_path).files


def test_search_ranks_the_relevant_chunk_first(tmp_path):
    hits = build(tmp_path).search("refund a payment", k=3)
    assert hits and hits[0][0].path == "app/payments.py"


def test_tokenize_splits_and_stems_identifiers():
    assert {"comput", "invoic", "total", "pars", "http", "respons"} <= set(
        tokenize("computeInvoiceTotal parse_http_response")
    )


def test_pagerank_and_repo_map(tmp_path):
    index = build(tmp_path)
    ranks = index.file_ranks()
    assert ranks["app/payments.py"] > ranks["README.md"]
    repo_map = index.repo_map(focus_text="checkout flow", max_chars=400)
    assert repo_map.splitlines()[0] == "app/api.py:"
    assert "def checkout(items)" in repo_map
    assert len(repo_map) <= 400


def test_tight_budgets_keep_signatures_for_the_top_file(tmp_path):
    index = build(tmp_path)
    focus = "refund a payment through the PaymentProcessor"
    repo_map = index.repo_map(focus_text=focus, max_chars=120)
    assert repo_map.startswith("app/payments.py:\n") and "class PaymentProcessor" in repo_map
    assert len(repo_map) <= 120


def test_refresh_tracks_created_and_deleted_files(tmp_path):
    index = build(tmp_path)
    new_file = index.root / "app/new_mod.py"
    new_file.write_text("def brand_new_helper():\n    return 1\n")
    index.refresh(["app/new_mod.py"])
    assert index.find_symbol("brand_new_helper")[0].path == "app/new_mod.py"
    new_file.unlink()
    index.refresh(["app/new_mod.py"])
    assert not index.find_symbol("brand_new_helper")
    assert "app/new_mod.py" not in index.files


def test_large_classes_are_chunked_per_method():
    body = "".join(f"    def m{i}(self):\n" + "        x = 1\n" * 70 for i in range(3))
    source = "class Big:\n" + body
    lines = source.splitlines()
    chunks = make_chunks("big.py", lines, python_symbols("big.py", source))
    assert {c.symbol for c in chunks} >= {"Big", "Big.m0", "Big.m1", "Big.m2"}
    assert all(c.end - c.start < WINDOW for c in chunks)


def test_detect_commands_for_common_ecosystems(tmp_path):
    py = tmp_path / "py"
    (py / "tests").mkdir(parents=True)
    (py / "pyproject.toml").write_text(
        '[project]\nname="x"\n[project.optional-dependencies]\ndev=["pytest"]\n'
    )
    assert detect_commands(py) == ('python -m pip install -q -e ".[dev]"', "python -m pytest -q")

    js = tmp_path / "js"
    js.mkdir()
    (js / "package.json").write_text('{"scripts": {"test": "vitest run"}}')
    (js / "pnpm-lock.yaml").write_text("")
    assert detect_commands(js) == ("pnpm install --frozen-lockfile", "pnpm test")

    go = tmp_path / "go"
    go.mkdir()
    (go / "go.mod").write_text("module x\n")
    assert detect_commands(go)[1] == "go test ./..."


def test_repo_config_overrides_detection(tmp_path):
    (tmp_path / "go.mod").write_text("module x\n")
    (tmp_path / ".autodev.yml").write_text(
        "test: make check\nprotected_paths: ['migrations/**']\ninstructions: Use tabs.\n"
    )
    cfg = load_repo_config(tmp_path)
    assert cfg.protected_paths == ["migrations/**"] and cfg.instructions == "Use tabs."
    assert resolve_commands(tmp_path, cfg) == ("go mod download", "make check")
    (tmp_path / ".autodev.yml").write_text("test: [unclosed\n")
    assert load_repo_config(tmp_path) == RepoConfig()
