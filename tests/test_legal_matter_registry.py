from __future__ import annotations

import re
import sqlite3

import pytest

from evidencepilot.legal_matter_registry import MatterRegistry


def test_create_matter_assigns_opaque_workspace_and_records_event(tmp_path):
    registry = MatterRegistry(tmp_path)

    matter = registry.create_matter(
        title="Property dispute",
        matter_type="civil / property",
        reference_number="CIV-2026-014",
    )

    assert matter["title"] == "Property dispute"
    assert matter["matter_type"] == "civil / property"
    assert matter["reference_number"] == "CIV-2026-014"
    assert matter["status"] == "open"
    assert re.fullmatch(r"matter_[0-9a-f]{32}", matter["matter_id"])
    assert re.fullmatch(r"legal_[0-9a-f]{32}", matter["workspace_id"])
    assert registry.get_workspace_id(matter["matter_id"]) == matter["workspace_id"]
    assert registry.list_events(matter["matter_id"])[0]["event_type"] == "matter_created"


def test_each_matter_gets_a_different_workspace(tmp_path):
    registry = MatterRegistry(tmp_path)

    first = registry.create_matter("Matter one")
    second = registry.create_matter("Matter two")

    assert first["workspace_id"] != second["workspace_id"]
    assert first["matter_id"] != second["matter_id"]


def test_matters_persist_across_registry_instances(tmp_path):
    first_registry = MatterRegistry(tmp_path)
    created = first_registry.create_matter("Persistent matter")

    second_registry = MatterRegistry(tmp_path)

    assert second_registry.get_matter(created["matter_id"]) == created


def test_archive_and_reopen_are_logged(tmp_path):
    registry = MatterRegistry(tmp_path)
    matter = registry.create_matter("Matter to archive")

    archived = registry.set_status(matter["matter_id"], "archived")
    assert archived["status"] == "archived"
    assert registry.list_matters() == []
    assert registry.list_matters(include_archived=True)[0]["matter_id"] == matter["matter_id"]

    reopened = registry.set_status(matter["matter_id"], "open")
    assert reopened["status"] == "open"
    assert [event["event_type"] for event in registry.list_events(matter["matter_id"])] == [
        "matter_created", "matter_status_changed", "matter_status_changed"
    ]


def test_setting_same_status_does_not_add_duplicate_event(tmp_path):
    registry = MatterRegistry(tmp_path)
    matter = registry.create_matter("Open matter")

    registry.set_status(matter["matter_id"], "open")

    assert len(registry.list_events(matter["matter_id"])) == 1


def test_unknown_matter_behaviour(tmp_path):
    registry = MatterRegistry(tmp_path)

    assert registry.get_matter("missing") is None
    with pytest.raises(KeyError):
        registry.get_workspace_id("missing")
    with pytest.raises(KeyError):
        registry.set_status("missing", "archived")


def test_input_validation(tmp_path):
    registry = MatterRegistry(tmp_path)

    with pytest.raises(ValueError):
        registry.create_matter("   ")
    with pytest.raises(ValueError):
        registry.create_matter("x" * 201)
    with pytest.raises(ValueError):
        registry.create_matter("Valid", description="x" * 2001)
    with pytest.raises(ValueError):
        registry.set_status("missing", "deleted")


def test_database_prevents_matter_deletion_with_event_history(tmp_path):
    registry = MatterRegistry(tmp_path)
    matter = registry.create_matter("Audited matter")

    with sqlite3.connect(registry.database_path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("DELETE FROM legal_matters WHERE matter_id = ?", (matter["matter_id"],))


def test_event_history_cannot_be_updated_or_deleted(tmp_path):
    registry = MatterRegistry(tmp_path)
    matter = registry.create_matter("Protected event history")

    with sqlite3.connect(registry.database_path) as db:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute(
                "UPDATE legal_matter_events SET event_type = 'changed' WHERE matter_id = ?",
                (matter["matter_id"],),
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute(
                "DELETE FROM legal_matter_events WHERE matter_id = ?",
                (matter["matter_id"],),
            )
