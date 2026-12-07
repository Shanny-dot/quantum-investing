"""SQLite persistence layer for projects, optimization runs, backtests, and audit logs.

Designed with JSON-serialized provenance columns so migrating to PostgreSQL
is straightforward while requiring zero external database daemon for local setup.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    benchmark TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    tickers_json TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS optimization_runs (
                    run_id TEXT PRIMARY KEY,
                    project_id TEXT,
                    solver_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    best_objective REAL,
                    feasible_count INTEGER NOT NULL,
                    total_candidates INTEGER NOT NULL,
                    global_optimum_status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    FOREIGN KEY (project_id) REFERENCES projects(project_id)
                );

                CREATE TABLE IF NOT EXISTS backtest_runs (
                    backtest_id TEXT PRIMARY KEY,
                    project_id TEXT,
                    created_at TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    log_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    entity_id TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def log_event(self, event_type: str, entity_id: str | None, details: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_logs (log_id, event_type, entity_id, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), event_type, entity_id, json.dumps(details, default=str), utc_now_iso()),
            )

    def list_audit_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT log_id, event_type, entity_id, details_json, created_at FROM audit_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "log_id": r["log_id"],
                "event_type": r["event_type"],
                "entity_id": r["entity_id"],
                "details": json.loads(r["details_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # --- Projects ---
    def create_project(
        self,
        name: str,
        benchmark: str,
        currency: str,
        provider: str,
        tickers: list[str],
        description: str = "",
    ) -> dict[str, Any]:
        pid = f"proj_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        clean_tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, name, benchmark, currency, provider, tickers_json, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, name, benchmark.upper(), currency.upper(), provider, json.dumps(clean_tickers), description, now, now),
            )
        self.log_event("project_created", pid, {"name": name, "benchmark": benchmark, "tickers": clean_tickers})
        return self.get_project(pid)  # type: ignore[return-value]

    def list_projects(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [self._row_to_project(r) for r in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        return self._row_to_project(row) if row else None

    def update_project(self, project_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_project(project_id)
        if not existing:
            return None
        merged = {**existing}
        for key in ("name", "benchmark", "currency", "provider", "description"):
            if updates.get(key) is not None:
                merged[key] = updates[key]
        if updates.get("tickers") is not None:
            merged["tickers"] = list(dict.fromkeys(t.strip().upper() for t in updates["tickers"] if t.strip()))
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE projects
                SET name = ?, benchmark = ?, currency = ?, provider = ?, tickers_json = ?, description = ?, updated_at = ?
                WHERE project_id = ?
                """,
                (
                    merged["name"],
                    merged["benchmark"].upper(),
                    merged["currency"].upper(),
                    merged["provider"],
                    json.dumps(merged["tickers"]),
                    merged["description"],
                    now,
                    project_id,
                ),
            )
        self.log_event("project_updated", project_id, {"updates": updates})
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
        if cur.rowcount > 0:
            self.log_event("project_deleted", project_id, {})
            return True
        return False

    def _row_to_project(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "project_id": row["project_id"],
            "name": row["name"],
            "benchmark": row["benchmark"],
            "currency": row["currency"],
            "provider": row["provider"],
            "tickers": json.loads(row["tickers_json"]),
            "description": row["description"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # --- Optimization Runs ---
    def save_run(self, run_result: dict[str, Any], request_payload: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO optimization_runs (
                    run_id, project_id, solver_type, status, created_at, duration_ms,
                    best_objective, feasible_count, total_candidates, global_optimum_status,
                    request_json, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_result["run_id"],
                    run_result.get("project_id"),
                    run_result["solver_type"],
                    run_result["status"],
                    run_result["created_at"],
                    run_result["duration_ms"],
                    run_result.get("best_objective"),
                    run_result["feasible_count"],
                    run_result["total_candidates"],
                    run_result["global_optimum_status"],
                    json.dumps(request_payload, default=str),
                    json.dumps(run_result, default=str),
                ),
            )
        self.log_event(
            "optimization_run_completed",
            run_result["run_id"],
            {"solver_type": run_result["solver_type"], "project_id": run_result.get("project_id")},
        )

    def list_runs(self, project_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if project_id:
                rows = conn.execute(
                    """
                    SELECT run_id, project_id, solver_type, status, created_at, duration_ms,
                           best_objective, feasible_count, total_candidates, global_optimum_status
                    FROM optimization_runs WHERE project_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (project_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT run_id, project_id, solver_type, status, created_at, duration_ms,
                           best_objective, feasible_count, total_candidates, global_optimum_status
                    FROM optimization_runs
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT request_json, result_json FROM optimization_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "request": json.loads(row["request_json"]),
            "result": json.loads(row["result_json"]),
        }

    def update_run_result(self, run_id: str, run_result: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE optimization_runs
                SET status = ?, duration_ms = ?, best_objective = ?,
                    feasible_count = ?, total_candidates = ?, result_json = ?
                WHERE run_id = ?
                """,
                (
                    run_result["status"],
                    run_result["duration_ms"],
                    run_result.get("best_objective"),
                    run_result["feasible_count"],
                    run_result["total_candidates"],
                    json.dumps(run_result, default=str),
                    run_id,
                ),
            )

    # --- Backtests ---
    def save_backtest(self, backtest_result: dict[str, Any], request_payload: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO backtest_runs (backtest_id, project_id, created_at, request_json, result_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    backtest_result["backtest_id"],
                    backtest_result.get("project_id"),
                    backtest_result["created_at"],
                    json.dumps(request_payload, default=str),
                    json.dumps(backtest_result, default=str),
                ),
            )
        self.log_event("backtest_completed", backtest_result["backtest_id"], {"project_id": backtest_result.get("project_id")})

    def get_backtest(self, backtest_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT result_json FROM backtest_runs WHERE backtest_id = ?", (backtest_id,)).fetchone()
        return json.loads(row["result_json"]) if row else None


storage = Storage()
