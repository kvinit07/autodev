"""Episodic memory: lessons from past runs, recalled by BM25 similarity to the new ticket.

Stored as JSONL so it can be persisted for free between GitHub Actions runs with ``actions/cache``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from autodev.repo.index import BM25, tokenize
from autodev.utils import truncate_middle

log = logging.getLogger(__name__)
_lock = threading.Lock()


class EpisodicMemory:
    def __init__(self, path: Path, max_records: int = 500) -> None:
        self.path = path
        self.max_records = max_records

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                out.append(record)
        return out

    def add(self, record: dict[str, Any]) -> None:
        record = {"ts": round(time.time()), **record}
        with _lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            records = [*self.records(), record][-self.max_records :]
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
            )
            tmp.replace(self.path)

    def recall(
        self, text: str, k: int = 3, *, exclude_key: str | None = None, min_shared: int = 2
    ) -> list[dict[str, Any]]:
        """Top-k past runs by BM25, gated on shared distinct terms (absolute BM25 scores are meaningless
        on the tiny corpora a fresh memory has)."""
        records = [r for r in self.records() if r.get("ticket_key") != exclude_key]
        if not records:
            return []
        docs = [
            tokenize(f"{r.get('title', '')} {r.get('summary', '')} {' '.join(r.get('files', []))}")
            for r in records
        ]
        query = tokenize(text)
        terms = set(query)
        hits = BM25(docs).top(query, k * 3)
        return [records[i] for i, _ in hits if len(terms & set(docs[i])) >= min_shared][:k]

    def render(self, text: str, *, exclude_key: str | None = None, max_chars: int = 1_500) -> str:
        recalled = self.recall(text, exclude_key=exclude_key)
        if not recalled:
            return ""
        lines = ["## Lessons from similar past tasks in this repository"]
        for r in recalled:
            files = ", ".join(r.get("files", [])[:6]) or "none"
            line = f"- {r.get('ticket_key')} [{r.get('status')}] {r.get('title', '')}: files {files}. {r.get('summary', '')[:300]}"
            if r.get("lesson"):
                line += f" Lesson: {r['lesson']}"
            lines.append(line)
        return truncate_middle("\n".join(lines), max_chars)
