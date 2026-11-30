"""Run store: SQLite by default, any SQLAlchemy URL (e.g. Neon's free Postgres) via AUTODEV_DATABASE_URL."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Column,
    Float,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    insert,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

metadata = MetaData()

runs = Table(
    "runs",
    metadata,
    Column("id", String(80), primary_key=True),
    Column("ticket_key", String(128), index=True),
    Column("repo", String(256)),
    Column("source", String(32)),
    Column("status", String(32), index=True),
    Column("pr_url", Text),
    Column("summary", Text),
    Column("error", Text),
    Column("metrics", JSON),
    Column("created_at", Float, index=True),
    Column("updated_at", Float),
)

deliveries = Table(
    "deliveries",
    metadata,
    Column("id", String(128), primary_key=True),
    Column("received_at", Float),
)

UPDATABLE = {"status", "pr_url", "summary", "error", "metrics", "ticket_key", "repo", "source"}


def normalize_url(url: str) -> str:
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


class RunStore:
    def __init__(self, url: str) -> None:
        url = normalize_url(url)
        kwargs: dict[str, Any] = {}
        if url.startswith("sqlite"):
            path = url.split(":///", 1)[1] if ":///" in url else ""
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            else:
                kwargs["poolclass"] = StaticPool
            kwargs["connect_args"] = {"check_same_thread": False}
        else:
            kwargs["pool_pre_ping"] = True
        self.engine = create_engine(url, **kwargs)
        metadata.create_all(self.engine)

    def create(self, run_id: str, *, ticket_key: str, repo: str, source: str, status: str = "queued") -> None:
        now = time.time()
        with self.engine.begin() as conn:
            conn.execute(
                insert(runs).values(
                    id=run_id, ticket_key=ticket_key, repo=repo, source=source, status=status,
                    summary="", metrics={}, created_at=now, updated_at=now,
                )
            )  # fmt: skip

    def update(self, run_id: str, **fields: Any) -> None:
        values = {k: v for k, v in fields.items() if k in UPDATABLE}
        values["updated_at"] = time.time()
        with self.engine.begin() as conn:
            conn.execute(update(runs).where(runs.c.id == run_id).values(**values))

    def upsert(self, run_id: str, **fields: Any) -> None:
        if self.get(run_id) is None:
            try:
                self.create(
                    run_id,
                    ticket_key=str(fields.get("ticket_key") or ""),
                    repo=str(fields.get("repo") or ""),
                    source=str(fields.get("source") or "action"),
                )
            except IntegrityError:
                pass
        self.update(run_id, **fields)

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(runs).where(runs.c.id == run_id)).mappings().first()
        return dict(row) if row else None

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(runs).order_by(runs.c.created_at.desc()).limit(limit)).mappings().all()
        return [dict(r) for r in rows]

    def seen_delivery(self, delivery_id: str) -> bool:
        """Record a webhook delivery id; True if it was already processed (GitHub retries deliveries)."""
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(deliveries).values(id=delivery_id, received_at=time.time()))
        except IntegrityError:
            return True
        return False
