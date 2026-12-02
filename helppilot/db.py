"""Business data access for local SQLite and hosted Supabase PostgreSQL."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(id),
    subject TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stored_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT NOT NULL REFERENCES customers(id),
    fact TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(id), item TEXT NOT NULL,
    amount REAL NOT NULL, status TEXT NOT NULL, carrier TEXT, tracking_number TEXT,
    last_scan TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actions_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, customer_id TEXT,
    action TEXT NOT NULL, payload TEXT, result TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT NOT NULL, action TEXT NOT NULL,
    payload TEXT, status TEXT NOT NULL, decided_by TEXT, created_at TEXT NOT NULL, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT NOT NULL, customer_id TEXT,
    ticket_id TEXT, reply TEXT NOT NULL, citations TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS app_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Connection:
    """Small connection adapter: existing query code works with either driver."""
    def __init__(self, raw, postgres: bool):
        self.raw, self.postgres = raw, postgres

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.postgres else sql

    def execute(self, sql: str, params=()):
        return self.raw.execute(self._sql(sql), params)

    def executemany(self, sql: str, seq):
        return self.raw.cursor().executemany(self._sql(sql), seq)
        
    def executescript(self, script: str):
        if self.postgres:
            for statement in script.split(";"):
                if statement.strip():
                    self.raw.execute(statement)
        else:
            self.raw.executescript(script)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type:
                self.raw.rollback()
            else:
                self.raw.commit()
        finally:
            self.raw.close()


def get_conn() -> Connection:
    if config.USE_POSTGRES:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("PostgreSQL support is missing; install requirements.txt") from exc
        raw = psycopg.connect(config.DATABASE_URL, row_factory=dict_row, connect_timeout=15)
        return Connection(raw, postgres=True)
    raw = sqlite3.connect(config.DB_PATH)
    raw.row_factory = sqlite3.Row
    raw.execute("PRAGMA foreign_keys = ON")
    return Connection(raw, postgres=False)


def init_db() -> None:
    """Create tables on the configured database. Safe to call on every start."""
    with get_conn() as conn:
        schema = SCHEMA.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY") if config.USE_POSTGRES else SCHEMA
        conn.executescript(schema)


def is_empty(table: str) -> bool:
    if table not in {"customers", "test_records"}:
        raise ValueError("Unsupported table")
    with get_conn() as conn:
        if table == "test_records":
            return conn.execute("SELECT to_regclass('public.test_records') AS found").fetchone()["found"] is None if config.USE_POSTGRES else not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='test_records'").fetchone()
        return conn.execute("SELECT 1 FROM customers LIMIT 1").fetchone() is None


@contextmanager
def initialization_lock():
    """Serialize first-run demo seeding across app workers on PostgreSQL."""
    if not config.USE_POSTGRES:
        yield
        return
    import psycopg
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True, connect_timeout=15)
    try:
        conn.execute("SELECT pg_advisory_lock(734209581)")
        yield
    finally:
        try:
            conn.execute("SELECT pg_advisory_unlock(734209581)")
        finally:
            conn.close()


def log_action(action: str, payload: dict[str, Any] | None = None,
               result: dict[str, Any] | None = None, thread_id: str | None = None,
               customer_id: str | None = None) -> None:
    with get_conn() as conn:
        conn.execute("INSERT INTO actions_log (thread_id, customer_id, action, payload, result, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                     (thread_id, customer_id, action, json.dumps(payload) if payload is not None else None,
                      json.dumps(result) if result is not None else None, now()))


def record_approval(thread_id: str, action: str, payload: dict[str, Any]) -> int:
    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM approvals WHERE thread_id = ? AND action = ? AND status = 'pending' ORDER BY id DESC LIMIT 1", (thread_id, action)).fetchone()
        if existing:
            return int(existing["id"])
        cur = conn.execute("INSERT INTO approvals (thread_id, action, payload, status, created_at) VALUES (?, ?, ?, 'pending', ?) RETURNING id",
                           (thread_id, action, json.dumps(payload), now()))
        return int(cur.fetchone()["id"])


def get_pending_approvals() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT id, thread_id, action, payload, created_at FROM approvals WHERE status = 'pending' ORDER BY id").fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item["payload"]) if item["payload"] else {}
        out.append(item)
    return out


def latest_response_for_thread(thread_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT reply, citations, created_at FROM responses WHERE thread_id = ? ORDER BY id DESC LIMIT 1", (thread_id,)).fetchone()
    return dict(row) if row else None


def decide_approval(approval_id: int, approved: bool, decided_by: str = "human") -> None:
    with get_conn() as conn:
        conn.execute("UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
                     ("approved" if approved else "rejected", decided_by, now(), approval_id))


def save_response(thread_id: str, reply: str, citations: list[str], customer_id: str | None = None,
                  ticket_id: str | None = None) -> None:
    with get_conn() as conn:
        conn.execute("INSERT INTO responses (thread_id, customer_id, ticket_id, reply, citations, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                     (thread_id, customer_id, ticket_id, reply, json.dumps(citations), now()))


def ensure_escalation_ticket(turn_id: str, thread_id: str, customer_id: str, query: str) -> str:
    ticket_id = "ESC-" + turn_id
    with get_conn() as conn:
        cur = conn.execute("INSERT INTO tickets(id,customer_id,subject,status,created_at) VALUES(?,?,?,'escalated',?) ON CONFLICT(id) DO NOTHING RETURNING id",
                           (ticket_id, customer_id, query[:80], now()))
        inserted = cur.fetchone() is not None
    if inserted:
        log_action("create_ticket", {"query": query, "turn_id": turn_id},
                   {"ticket_id": ticket_id, "status": "escalated"}, thread_id=thread_id, customer_id=customer_id)
    return ticket_id
