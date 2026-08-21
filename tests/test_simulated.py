from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from recoup.adapters.simulated import SimulatedAdapter
from recoup.models import FailedPayment, RecoveryAction
from recoup.policy import PolicyEngine
from helpers import EXAMPLES, FIXTURES, NOW, make_customer, make_event


def test_from_file_loads_list_wrapper() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "events.json")
    rows = adapter.list_failed()
    assert len(rows) == 2
    assert rows[0].event.id == "pay_a"
    assert rows[0].customer.email == "casey@example.com"
    assert rows[1].event.failure_code == "expired_card"
    assert rows[1].event.occurred_at.tzinfo is not None


def test_from_file_loads_single_object() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "event.json")
    rows = adapter.list_failed()
    assert len(rows) == 1
    assert rows[0].event.id == "pay_single"
    assert rows[0].event.is_subscription is False


def test_examples_file_loads() -> None:
    adapter = SimulatedAdapter.from_file(EXAMPLES / "events.json")
    rows = adapter.list_failed(limit=20)
    ids = [row.event.id for row in rows]
    assert "pay_soft_first" in ids
    assert "pay_stolen_card" in ids
    assert "pay_vip_fourth" in ids
    assert len(rows) == 7


def test_limit_and_since_filter() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "events.json")
    assert len(adapter.list_failed(limit=1)) == 1
    later = datetime(2026, 8, 21, 0, 0, 0, tzinfo=timezone.utc)
    rows = adapter.list_failed(since=later)
    assert [row.event.id for row in rows] == ["pay_a"]
    naive = datetime(2026, 8, 21, 0, 0, 0)
    assert [row.event.id for row in adapter.list_failed(since=naive)] == ["pay_a"]


def test_limit_zero() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "events.json")
    assert adapter.list_failed(limit=0) == []


def test_negative_limit_raises() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "events.json")
    with pytest.raises(ValueError, match="limit"):
        adapter.list_failed(limit=-1)


def test_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        SimulatedAdapter.from_file("/tmp/recoup-does-not-exist-xyz.json")


def test_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        SimulatedAdapter.from_file(path)


def test_wrong_root_type(tmp_path: Path) -> None:
    path = tmp_path / "num.json"
    path.write_text("42", encoding="utf-8")
    with pytest.raises(ValueError, match="list or an object"):
        SimulatedAdapter.from_file(path)


def test_record_attempt_appends_history() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "event.json")
    item = adapter.list_failed()[0]
    assert item.history == []
    action = RecoveryAction(
        kind="retry",
        stage="soft",
        scheduled_at=NOW,
        channel="none",
        reason="test",
        delay_hours=1,
    )
    adapter.record_attempt(item.event.id, action)
    assert adapter.recorded == [(item.event.id, action)]
    assert adapter.list_failed()[0].history[0].kind == "retry"
    assert adapter.list_failed()[0].history[0].result == "planned"


def test_record_unknown_id_is_kept_on_recorded_only() -> None:
    adapter = SimulatedAdapter([])
    action = RecoveryAction(
        kind="notify",
        stage="soft",
        scheduled_at=NOW,
        channel="email",
        reason="x",
    )
    adapter.record_attempt("missing", action)
    assert adapter.recorded == [("missing", action)]


def test_from_memory_items() -> None:
    item = FailedPayment(event=make_event(), customer=make_customer())
    adapter = SimulatedAdapter([item])
    assert adapter.list_failed()[0].event.id == item.event.id


def test_list_then_plan_roundtrip() -> None:
    adapter = SimulatedAdapter.from_file(FIXTURES / "events.json")
    engine = PolicyEngine()
    for item in adapter.list_failed():
        planned = engine.plan(item.event, item.customer, item.history, now=NOW)
        adapter.record_attempt(item.event.id, planned.next_action)
    assert len(adapter.recorded) == 2
    kinds = [action.kind for _, action in adapter.recorded]
    assert kinds[0] == "retry"
    assert kinds[1] == "notify"


def test_bare_list_json(tmp_path: Path) -> None:
    payload = [
        {
            "event": {
                "id": "pay_list",
                "amount": 1,
                "currency": "USD",
                "failure_code": "timeout",
                "customer_id": "c1",
                "occurred_at": "2026-08-21T00:00:00+00:00",
            },
            "customer": {"id": "c1", "name": "Pat", "email": "pat@example.com"},
        }
    ]
    path = tmp_path / "list.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    rows = SimulatedAdapter.from_file(path).list_failed()
    assert rows[0].event.id == "pay_list"
    assert rows[0].event.failure_code == "timeout"
