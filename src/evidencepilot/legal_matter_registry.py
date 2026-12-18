"""Local registry for legal matters and their isolated EvidencePilot workspaces."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class MatterRegistry:
    """Store matter metadata separately from each matter's document registry.

    Each matter receives an opaque ``workspace_id`` that can be passed to the
    existing DocumentRegistry, DocumentIndexer and LibraryHybridRetriever.
    This registry does not store client documents or privileged case content.
    """

    STATUSES = {"open", "archived"}

    def __init__(self, project_root: str | Path, database_path: str | Path | None = None):
        self.project_root = Path(project_root).expanduser().resolve()
        self.database_path = (
            Path(database_path).expanduser().resolve()
            if database_path is not None
            else self.project_root / "data" / "legal" / "matters.sqlite3"
        )
        self._initialize()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _text(value: str | None, field: str, limit: int, required: bool = False) -> str | None:
        if value is None:
            if required:
                raise ValueError(f"{field} is required.")
            return None
        if not isinstance(value, str):
            raise TypeError(f"{field} must be a string.")
        cleaned = value.strip()
        if required and not cleaned:
            raise ValueError(f"{field} is required.")
        if len(cleaned) > limit:
            raise ValueError(f"{field} must be at most {limit} characters.")
        return cleaned or None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS legal_matters (
                    matter_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    matter_type TEXT NOT NULL,
                    reference_number TEXT,
                    description TEXT,
                    status TEXT NOT NULL DEFAULT 'open'
                        CHECK(status IN ('open', 'archived')),
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_legal_matters_status_updated
                    ON legal_matters(status, updated_at_utc DESC);

                CREATE TABLE IF NOT EXISTS legal_matter_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    matter_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_at_utc TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY(matter_id) REFERENCES legal_matters(matter_id)
                        ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS idx_legal_matter_events_matter
                    ON legal_matter_events(matter_id, event_at_utc);

                CREATE TRIGGER IF NOT EXISTS legal_matter_events_no_update
                BEFORE UPDATE ON legal_matter_events
                BEGIN
                    SELECT RAISE(ABORT, 'Matter events are append-only.');
                END;

                CREATE TRIGGER IF NOT EXISTS legal_matter_events_no_delete
                BEFORE DELETE ON legal_matter_events
                BEGIN
                    SELECT RAISE(ABORT, 'Matter events are append-only.');
                END;
                """
            )

    @staticmethod
    def _as_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    def create_matter(
        self,
        title: str,
        matter_type: str = "other",
        reference_number: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Create a matter and assign a unique workspace for its documents."""
        title = self._text(title, "title", 200, required=True) or ""
        matter_type = self._text(matter_type, "matter_type", 80, required=True) or ""
        reference_number = self._text(reference_number, "reference_number", 128)
        description = self._text(description, "description", 2000)

        identifier = uuid.uuid4().hex
        matter_id = f"matter_{identifier}"
        workspace_id = f"legal_{identifier}"
        now = self._now()

        with self._connection() as db:
            db.execute(
                """INSERT INTO legal_matters (
                    matter_id, workspace_id, title, matter_type, reference_number,
                    description, status, created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)""",
                (matter_id, workspace_id, title, matter_type, reference_number, description, now, now),
            )
            db.execute(
                """INSERT INTO legal_matter_events
                   (matter_id, event_type, event_at_utc, details_json)
                   VALUES (?, 'matter_created', ?, ?)""",
                (matter_id, now, json.dumps({"matter_type": matter_type})),
            )
            row = db.execute(
                "SELECT * FROM legal_matters WHERE matter_id = ?", (matter_id,)
            ).fetchone()
            return self._as_dict(row)

    def get_matter(self, matter_id: str) -> dict[str, Any] | None:
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM legal_matters WHERE matter_id = ?", (matter_id,)
            ).fetchone()
        return self._as_dict(row) if row else None

    def get_workspace_id(self, matter_id: str) -> str:
        with self._connection() as db:
            row = db.execute(
                "SELECT workspace_id FROM legal_matters WHERE matter_id = ?", (matter_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown legal matter: {matter_id}")
        return str(row["workspace_id"])

    def list_matters(self, include_archived: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM legal_matters"
        if not include_archived:
            query += " WHERE status = 'open'"
        query += " ORDER BY updated_at_utc DESC, matter_id"
        with self._connection() as db:
            rows = db.execute(query).fetchall()
        return [self._as_dict(row) for row in rows]

    def set_status(self, matter_id: str, status: str) -> dict[str, Any]:
        """Archive or reopen a matter; changes are recorded in the event log."""
        if status not in self.STATUSES:
            raise ValueError(f"status must be one of: {', '.join(sorted(self.STATUSES))}.")

        now = self._now()
        with self._connection() as db:
            row = db.execute(
                "SELECT status FROM legal_matters WHERE matter_id = ?", (matter_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown legal matter: {matter_id}")
            if row["status"] != status:
                db.execute(
                    "UPDATE legal_matters SET status = ?, updated_at_utc = ? WHERE matter_id = ?",
                    (status, now, matter_id),
                )
                db.execute(
                    """INSERT INTO legal_matter_events
                       (matter_id, event_type, event_at_utc, details_json)
                       VALUES (?, 'matter_status_changed', ?, ?)""",
                    (matter_id, now, json.dumps({"status": status})),
                )
            updated = db.execute(
                "SELECT * FROM legal_matters WHERE matter_id = ?", (matter_id,)
            ).fetchone()
            return self._as_dict(updated)

    def list_events(self, matter_id: str) -> list[dict[str, Any]]:
        with self._connection() as db:
            exists = db.execute(
                "SELECT 1 FROM legal_matters WHERE matter_id = ?", (matter_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown legal matter: {matter_id}")
            rows = db.execute(
                """SELECT event_id, matter_id, event_type, event_at_utc, details_json
                   FROM legal_matter_events WHERE matter_id = ?
                   ORDER BY event_id""",
                (matter_id,),
            ).fetchall()
        events = [self._as_dict(row) for row in rows]
        for event in events:
            event["details"] = json.loads(event.pop("details_json"))
        return events
