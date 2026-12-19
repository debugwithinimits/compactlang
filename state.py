"""
State Store — the persistent memory layer.
SQLite-backed storage that remembers every optimization, task, and deployment.
This is what makes the system stateful and self-improving.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from transpiler import PromptTemplate


# ─── Data Models ─────────────────────────────────────────────────

@dataclass
class OptimizationRecord:
    """Record of a single optimization execution."""
    id: int | None = None
    deployment_id: str = ""
    task_type: str = ""
    compact_spec: str = ""
    generated_prompt: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    quality_score: float = 0.0
    compression_ratio: float = 1.0
    model_used: str = ""
    latency_ms: int = 0
    template_key: str = ""
    success: bool = True
    error_message: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class TaskProfile:
    """Learned profile for a task type — improves over time."""
    task_type: str
    optimal_template: str = ""
    best_model: str = ""
    avg_input_tokens: int = 0
    avg_output_tokens: int = 0
    avg_quality: float = 0.0
    avg_compression_ratio: float = 1.0
    avg_latency_ms: int = 0
    use_count: int = 0
    success_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class Deployment:
    """A registered deployment."""
    id: str
    api_key_hash: str = ""
    name: str = ""
    default_model: str = "sonnet"
    fallback_model: str = "haiku"
    monthly_token_budget: int = 1_000_000
    monthly_spend_budget: float = 0.0
    preferred_output_format: str = "json"
    token_efficiency_target: float = 0.5  # target ratio (output/input)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_active_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ─── State Store ─────────────────────────────────────────────────

class StateStore:
    """
    Persistent state backend for the compact language system.

    Every execution is recorded. Task profiles are updated from feedback.
    The system gets smarter with every request it processes.

    Thread-safe for concurrent access.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS deployments (
                    id TEXT PRIMARY KEY,
                    api_key_hash TEXT DEFAULT '',
                    name TEXT DEFAULT '',
                    default_model TEXT DEFAULT 'sonnet',
                    fallback_model TEXT DEFAULT 'haiku',
                    monthly_token_budget INTEGER DEFAULT 1000000,
                    monthly_spend_budget REAL DEFAULT 0,
                    preferred_output_format TEXT DEFAULT 'json',
                    token_efficiency_target REAL DEFAULT 0.5,
                    metadata TEXT DEFAULT '{}',
                    created_at TEXT DEFAULT (datetime('now')),
                    last_active_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS task_profiles (
                    task_type TEXT PRIMARY KEY,
                    optimal_template TEXT DEFAULT '',
                    best_model TEXT DEFAULT '',
                    avg_input_tokens INTEGER DEFAULT 0,
                    avg_output_tokens INTEGER DEFAULT 0,
                    avg_quality REAL DEFAULT 0,
                    avg_compression_ratio REAL DEFAULT 1.0,
                    avg_latency_ms INTEGER DEFAULT 0,
                    use_count INTEGER DEFAULT 0,
                    success_count INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS optimizations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    deployment_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    compact_spec TEXT NOT NULL,
                    generated_prompt TEXT NOT NULL,
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    quality_score REAL DEFAULT 0,
                    compression_ratio REAL DEFAULT 1.0,
                    model_used TEXT DEFAULT '',
                    latency_ms INTEGER DEFAULT 0,
                    template_key TEXT DEFAULT '',
                    success INTEGER DEFAULT 1,
                    error_message TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS templates (
                    key TEXT PRIMARY KEY,
                    template_text TEXT NOT NULL,
                    operation_type TEXT DEFAULT '',
                    use_count INTEGER DEFAULT 0,
                    avg_quality REAL DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    deployment_id TEXT NOT NULL,
                    period_start TEXT NOT NULL,
                    period_end TEXT NOT NULL,
                    total_input_tokens INTEGER DEFAULT 0,
                    total_output_tokens INTEGER DEFAULT 0,
                    total_requests INTEGER DEFAULT 0,
                    total_cost REAL DEFAULT 0,
                    created_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS savings_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    deployment_id TEXT NOT NULL,
                    compact_spec TEXT NOT NULL,
                    original_tokens INTEGER DEFAULT 0,
                    optimized_tokens INTEGER DEFAULT 0,
                    tokens_saved INTEGER DEFAULT 0,
                    provider TEXT DEFAULT '',
                    created_at TEXT DEFAULT (datetime('now'))
                );

                -- Indexes for common queries
                CREATE INDEX IF NOT EXISTS idx_opt_deployment ON optimizations(deployment_id);
                CREATE INDEX IF NOT EXISTS idx_opt_task ON optimizations(task_type);
                CREATE INDEX IF NOT EXISTS idx_opt_created ON optimizations(created_at);
                CREATE INDEX IF NOT EXISTS idx_usage_deployment ON usage_log(deployment_id);
                CREATE INDEX IF NOT EXISTS idx_savings_created ON savings_log(created_at);
                CREATE INDEX IF NOT EXISTS idx_savings_deployment ON savings_log(deployment_id);
            """)
            self._conn.commit()

    # ── Deployment Management ────────────────────────────────────

    def register_deployment(self, deployment: Deployment) -> None:
        """Register a new deployment."""
        with self._lock:
            self._conn.execute("""
                INSERT OR REPLACE INTO deployments
                (id, name, default_model, fallback_model, monthly_token_budget,
                 monthly_spend_budget, preferred_output_format, metadata,
                 created_at, last_active_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                deployment.id,
                deployment.name,
                deployment.default_model,
                deployment.fallback_model,
                deployment.monthly_token_budget,
                deployment.monthly_spend_budget,
                deployment.preferred_output_format,
                json.dumps(deployment.metadata),
                deployment.created_at,
                datetime.now().isoformat(),
            ))
            self._conn.commit()

    def get_deployment(self, deployment_id: str) -> Deployment | None:
        """Get a deployment by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM deployments WHERE id = ?", (deployment_id,)
            ).fetchone()
        if row:
            return Deployment(
                id=row["id"],
                api_key_hash=row["api_key_hash"],
                name=row["name"],
                default_model=row["default_model"],
                fallback_model=row["fallback_model"],
                monthly_token_budget=row["monthly_token_budget"],
                monthly_spend_budget=row["monthly_spend_budget"],
                preferred_output_format=row["preferred_output_format"],
                token_efficiency_target=row["token_efficiency_target"],
                metadata=json.loads(row["metadata"]),
                created_at=row["created_at"],
                last_active_at=row["last_active_at"],
            )
        return None

    def update_deployment_activity(self, deployment_id: str) -> None:
        """Update last_active timestamp."""
        with self._lock:
            self._conn.execute(
                "UPDATE deployments SET last_active_at = ? WHERE id = ?",
                (datetime.now().isoformat(), deployment_id)
            )
            self._conn.commit()

    def list_deployments(self) -> list[Deployment]:
        """List all registered deployments."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM deployments").fetchall()
        return [
            Deployment(
                id=r["id"], name=r["name"], default_model=r["default_model"],
                fallback_model=r["fallback_model"],
                monthly_token_budget=r["monthly_token_budget"],
                monthly_spend_budget=r["monthly_spend_budget"],
                preferred_output_format=r["preferred_output_format"],
                metadata=json.loads(r["metadata"]),
                created_at=r["created_at"], last_active_at=r["last_active_at"],
            )
            for r in rows
        ]

    # ── Task Profiles (The Brain) ────────────────────────────────

    def get_task_profile(self, task_type: str) -> TaskProfile | None:
        """Get the learned profile for a task type."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM task_profiles WHERE task_type = ?", (task_type,)
            ).fetchone()
        if row:
            return TaskProfile(
                task_type=row["task_type"],
                optimal_template=row["optimal_template"],
                best_model=row["best_model"],
                avg_input_tokens=row["avg_input_tokens"],
                avg_output_tokens=row["avg_output_tokens"],
                avg_quality=row["avg_quality"],
                avg_compression_ratio=row["avg_compression_ratio"],
                avg_latency_ms=row["avg_latency_ms"],
                use_count=row["use_count"],
                success_count=row["success_count"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
        return None

    def record_task_execution(self, task_type: str, record: OptimizationRecord) -> None:
        """
        Record an execution and update the task profile.
        This is the self-improvement mechanism — profiles get better over time.
        """
        with self._lock:
            # Insert the optimization record
            self._conn.execute("""
                INSERT INTO optimizations
                (deployment_id, task_type, compact_spec, generated_prompt,
                 input_tokens, output_tokens, quality_score, compression_ratio,
                 model_used, latency_ms, template_key, success, error_message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.deployment_id,
                task_type,
                record.compact_spec,
                record.generated_prompt,
                record.input_tokens,
                record.output_tokens,
                record.quality_score,
                record.compression_ratio,
                record.model_used,
                record.latency_ms,
                record.template_key,
                1 if record.success else 0,
                record.error_message,
            ))

            # Update or create task profile with rolling averages
            existing = self._conn.execute(
                "SELECT * FROM task_profiles WHERE task_type = ?", (task_type,)
            ).fetchone()

            now = datetime.now().isoformat()

            if existing:
                old_count = existing["use_count"]
                old_success = existing["success_count"]
                new_count = old_count + 1
                new_success = old_success + (1 if record.success else 0)

                # Rolling averages
                avg_input = self._rolling_avg(
                    existing["avg_input_tokens"], record.input_tokens, new_count
                )
                avg_output = self._rolling_avg(
                    existing["avg_output_tokens"], record.output_tokens, new_count
                )
                avg_quality = self._rolling_avg(
                    existing["avg_quality"], record.quality_score, new_count
                )
                avg_compression = self._rolling_avg(
                    existing["avg_compression_ratio"], record.compression_ratio, new_count
                )
                avg_latency = self._rolling_avg(
                    existing["avg_latency_ms"], record.latency_ms, new_count
                )

                self._conn.execute("""
                    UPDATE task_profiles SET
                        avg_input_tokens = ?,
                        avg_output_tokens = ?,
                        avg_quality = ?,
                        avg_compression_ratio = ?,
                        avg_latency_ms = ?,
                        use_count = ?,
                        success_count = ?,
                        updated_at = ?
                    WHERE task_type = ?
                """, (
                    int(avg_input), int(avg_output), avg_quality,
                    avg_compression, int(avg_latency),
                    new_count, new_success, now, task_type,
                ))
            else:
                self._conn.execute("""
                    INSERT INTO task_profiles
                    (task_type, avg_input_tokens, avg_output_tokens, avg_quality,
                     avg_compression_ratio, avg_latency_ms, use_count, success_count,
                     created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """, (
                    task_type,
                    record.input_tokens,
                    record.output_tokens,
                    record.quality_score,
                    record.compression_ratio,
                    record.latency_ms,
                    1 if record.success else 0,
                    now, now,
                ))

            self._conn.commit()

    def get_all_task_profiles(self) -> list[TaskProfile]:
        """Get all learned task profiles."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM task_profiles").fetchall()
        return [
            TaskProfile(
                task_type=r["task_type"],
                optimal_template=r["optimal_template"],
                best_model=r["best_model"],
                avg_input_tokens=r["avg_input_tokens"],
                avg_output_tokens=r["avg_output_tokens"],
                avg_quality=r["avg_quality"],
                avg_compression_ratio=r["avg_compression_ratio"],
                avg_latency_ms=r["avg_latency_ms"],
                use_count=r["use_count"],
                success_count=r["success_count"],
                created_at=r["created_at"], updated_at=r["updated_at"],
            )
            for r in rows
        ]

    # ── Template Management ──────────────────────────────────────

    def get_template(self, key: str) -> str | None:
        """Get a learned prompt template."""
        with self._lock:
            row = self._conn.execute(
                "SELECT template_text FROM templates WHERE key = ?", (key,)
            ).fetchone()
        return row["template_text"] if row else None

    def save_template(self, key: str, template_text: str,
                      operation_type: str = "", quality_score: float = 0.0) -> None:
        """Save or update a learned template."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM templates WHERE key = ?", (key,)
            ).fetchone()

            now = datetime.now().isoformat()
            if existing:
                # Update with rolling quality average
                old_count = existing["use_count"]
                new_count = old_count + 1
                avg_quality = self._rolling_avg(
                    existing["avg_quality"], quality_score, new_count
                )
                self._conn.execute("""
                    UPDATE templates SET
                        template_text = ?, operation_type = ?,
                        use_count = ?, avg_quality = ?, updated_at = ?
                    WHERE key = ?
                """, (template_text, operation_type, new_count, avg_quality, now, key))
            else:
                self._conn.execute("""
                    INSERT INTO templates (key, template_text, operation_type, use_count, avg_quality)
                    VALUES (?, ?, ?, 1, ?)
                """, (key, template_text, operation_type, quality_score))
            self._conn.commit()

    # ── Usage Tracking ───────────────────────────────────────────

    def record_usage(self, deployment_id: str, input_tokens: int,
                     output_tokens: int, latency_ms: int, cost: float = 0.0) -> None:
        """Record token usage for a deployment."""
        with self._lock:
            self._conn.execute("""
                INSERT INTO usage_log
                (deployment_id, period_start, period_end, total_input_tokens,
                 total_output_tokens, total_requests, total_cost)
                VALUES (?, ?, ?, ?, ?, 1, ?)
            """, (
                deployment_id,
                datetime.now().isoformat(),
                datetime.now().isoformat(),
                input_tokens,
                output_tokens,
                cost,
            ))
            self._conn.commit()

    def get_deployment_usage(self, deployment_id: str,
                             days: int = 30) -> dict[str, Any]:
        """Get usage stats for a deployment over N days."""
        with self._lock:
            rows = self._conn.execute("""
                SELECT
                    SUM(total_input_tokens) as total_input,
                    SUM(total_output_tokens) as total_output,
                    SUM(total_requests) as total_requests,
                    SUM(total_cost) as total_cost
                FROM usage_log
                WHERE deployment_id = ?
                  AND created_at >= datetime('now', ?)
            """, (deployment_id, f"-{days} days")).fetchone()

        if rows and rows["total_input"]:
            return {
                "deployment_id": deployment_id,
                "period_days": days,
                "total_input_tokens": rows["total_input"] or 0,
                "total_output_tokens": rows["total_output"] or 0,
                "total_tokens": (rows["total_input"] or 0) + (rows["total_output"] or 0),
                "total_requests": rows["total_requests"] or 0,
                "total_cost": rows["total_cost"] or 0.0,
                "avg_tokens_per_request": (
                    ((rows["total_input"] or 0) + (rows["total_output"] or 0))
                    / max(rows["total_requests"] or 1, 1)
                ),
            }
        return {
            "deployment_id": deployment_id,
            "period_days": days,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "total_requests": 0,
            "total_cost": 0.0,
            "avg_tokens_per_request": 0,
        }

    def get_optimization_history(self, deployment_id: str,
                                  limit: int = 50) -> list[OptimizationRecord]:
        """Get recent optimization history for a deployment."""
        with self._lock:
            rows = self._conn.execute("""
                SELECT * FROM optimizations
                WHERE deployment_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (deployment_id, limit)).fetchall()

        return [
            OptimizationRecord(
                id=r["id"], deployment_id=r["deployment_id"],
                task_type=r["task_type"], compact_spec=r["compact_spec"],
                generated_prompt=r["generated_prompt"],
                input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                quality_score=r["quality_score"],
                compression_ratio=r["compression_ratio"],
                model_used=r["model_used"], latency_ms=r["latency_ms"],
                template_key=r["template_key"],
                success=bool(r["success"]), error_message=r["error_message"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # ── Savings Tracking (Daily & Monthly) ───────────────────────

    def record_savings(
        self,
        deployment_id: str,
        compact_spec: str,
        original_tokens: int,
        optimized_tokens: int,
        provider: str = "",
    ) -> int:
        """Persist token savings for a single optimization call."""
        saved = max(0, int(original_tokens) - int(optimized_tokens))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO savings_log
                (deployment_id, compact_spec, original_tokens, optimized_tokens, tokens_saved, provider)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (deployment_id, compact_spec, int(original_tokens), int(optimized_tokens), saved, provider),
            )
            self._conn.commit()
        return saved

    def _savings_where(self, deployment_id: str | None) -> tuple[str, tuple[Any, ...]]:
        if deployment_id:
            return "WHERE deployment_id = ?", (deployment_id,)
        return "", ()

    def get_savings_summary(self, deployment_id: str | None = None) -> dict[str, Any]:
        """Get today, this month, and all-time token savings."""
        where, params = self._savings_where(deployment_id)
        and_or_where = "AND" if where else "WHERE"
        with self._lock:
            today = self._conn.execute(
                f"""
                SELECT COALESCE(SUM(tokens_saved), 0) AS saved, COUNT(*) AS calls
                FROM savings_log {where} {and_or_where} date(created_at) = date('now')
                """,
                params,
            ).fetchone()
            month = self._conn.execute(
                f"""
                SELECT COALESCE(SUM(tokens_saved), 0) AS saved, COUNT(*) AS calls
                FROM savings_log {where} {and_or_where} strftime('%Y-%m', created_at) = strftime('%Y-%m', 'now')
                """,
                params,
            ).fetchone()
            total = self._conn.execute(
                f"""
                SELECT COALESCE(SUM(tokens_saved), 0) AS saved,
                       COALESCE(SUM(original_tokens), 0) AS orig,
                       COALESCE(SUM(optimized_tokens), 0) AS opt,
                       COUNT(*) AS calls
                FROM savings_log {where}
                """,
                params,
            ).fetchone()

        orig = total["orig"] or 0
        saved = total["saved"] or 0
        avg_pct = round((saved / orig) * 100, 1) if orig > 0 else 0.0
        return {
            "today_saved": today["saved"],
            "today_calls": today["calls"],
            "month_saved": month["saved"],
            "month_calls": month["calls"],
            "all_time_saved": saved,
            "all_time_calls": total["calls"],
            "original_tokens": orig,
            "optimized_tokens": total["opt"] or 0,
            "avg_percent_saved": avg_pct,
        }

    def get_daily_savings(self, days: int = 30, deployment_id: str | None = None) -> list[dict[str, Any]]:
        """Get day-by-day token savings for the last N days."""
        where, params = self._savings_where(deployment_id)
        and_or_where = "AND" if where else "WHERE"
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT date(created_at) AS day,
                       COUNT(*) AS calls,
                       COALESCE(SUM(original_tokens), 0) AS original_tokens,
                       COALESCE(SUM(optimized_tokens), 0) AS optimized_tokens,
                       COALESCE(SUM(tokens_saved), 0) AS tokens_saved
                FROM savings_log
                {where} {and_or_where} date(created_at) >= date('now', ?)
                GROUP BY date(created_at)
                ORDER BY day DESC
                """,
                params + (f"-{days} days",),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_monthly_savings(self, months: int = 12, deployment_id: str | None = None) -> list[dict[str, Any]]:
        """Get month-by-month token savings for the last N months."""
        where, params = self._savings_where(deployment_id)
        and_or_where = "AND" if where else "WHERE"
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT strftime('%Y-%m', created_at) AS month,
                       COUNT(*) AS calls,
                       COALESCE(SUM(original_tokens), 0) AS original_tokens,
                       COALESCE(SUM(optimized_tokens), 0) AS optimized_tokens,
                       COALESCE(SUM(tokens_saved), 0) AS tokens_saved
                FROM savings_log
                {where} {and_or_where} date(created_at) >= date('now', ?)
                GROUP BY strftime('%Y-%m', created_at)
                ORDER BY month DESC
                """,
                params + (f"-{months} months",),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_system_stats(self) -> dict[str, Any]:
        """Get overall system statistics."""
        with self._lock:
            # Total optimizations
            opt_count = self._conn.execute(
                "SELECT COUNT(*) as c FROM optimizations"
            ).fetchone()["c"]

            # Total tokens saved (estimated from compression ratios)
            total_input = self._conn.execute(
                "SELECT SUM(input_tokens) as t FROM optimizations"
            ).fetchone()["t"] or 0
            total_output = self._conn.execute(
                "SELECT SUM(output_tokens) as t FROM optimizations"
            ).fetchone()["t"] or 0

            # Average quality
            avg_quality = self._conn.execute(
                "SELECT AVG(quality_score) as q FROM optimizations WHERE quality_score > 0"
            ).fetchone()["q"] or 0

            # Task types covered
            task_types = self._conn.execute(
                "SELECT COUNT(DISTINCT task_type) as c FROM optimizations"
            ).fetchone()["c"]

            # Deployments
            deployments = self._conn.execute(
                "SELECT COUNT(*) as c FROM deployments"
            ).fetchone()["c"]

            # Success rate
            successes = self._conn.execute(
                "SELECT COUNT(*) as c FROM optimizations WHERE success = 1"
            ).fetchone()["c"]

        return {
            "total_optimizations": opt_count,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens_processed": total_input + total_output,
            "avg_quality_score": round(avg_quality, 2),
            "task_types_learned": task_types,
            "active_deployments": deployments,
            "success_rate": round(successes / max(opt_count, 1), 3),
        }

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _rolling_avg(old_avg: float, new_value: float, count: int) -> float:
        """Calculate a rolling average."""
        return ((old_avg * (count - 1)) + new_value) / count

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()
