"""Large-input checks: many events, long strings, and bounded runtime."""

from __future__ import annotations

import json
import time
from datetime import timedelta

from recoup.adapters.simulated import SimulatedAdapter
from recoup.cli import main
from recoup.models import FailedPayment, format_money, to_dict
from recoup.policy import PolicyConfig, PolicyEngine, classify_failure
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event


def test_thousands_of_events_plan_quickly() -> None:
    engine = PolicyEngine()
    customer = make_customer()
    items = [
        FailedPayment(
            event=make_event(id=f"pay_{i}", attempt_number=(i % 4) + 1),
            customer=customer,
        )
        for i in range(2500)
    ]
    adapter = SimulatedAdapter(items)
    started = time.perf_counter()
    rows = adapter.list_failed(limit=2500)
    assert len(rows) == 2500
    kinds = []
    for item in rows:
        plan = engine.plan(item.event, item.customer, item.history, now=NOW)
        kinds.append(plan.next_action.kind)
        adapter.record_attempt(item.event.id, plan.next_action)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0
    assert kinds.count("close") == 625
    assert kinds.count("retry") == 1875
    assert len(adapter.recorded) == 2500


def test_very_long_strings_stay_correct() -> None:
    blob = "bank said no " + ("x" * 80_000)
    name = "Ada " + ("名" * 10_000)
    event = make_event(
        failure_code="insufficient_funds",
        failure_reason=blob,
        id="pay_" + ("z" * 5000),
    )
    customer = make_customer(name=name, plan_name="P" * 4000)
    started = time.perf_counter()
    assert classify_failure(event.failure_code, event.failure_reason) == "soft"
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
    assert plan.next_action.kind == "retry"
    assert name in message.body
    assert "P" * 4000 in message.body
    dumped = to_dict(plan)
    assert dumped["event_id"].startswith("pay_z")


def test_huge_amount_formats_and_plans() -> None:
    event = make_event(amount=10**15)
    plan = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert plan.next_action.kind == "retry"
    text = format_money(10**15, "USD")
    assert text.startswith("USD ")
    assert "10000000000000.00" in text or "10000000000000" in text


def test_high_max_attempts_does_not_build_unbounded_schedule() -> None:
    config = PolicyConfig(max_attempts=10_000, retry_schedule_hours=(1.0,))
    started = time.perf_counter()
    plan = PolicyEngine(config).plan(make_event(attempt_number=1), make_customer(), now=NOW)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert plan.next_action.kind == "retry"
    assert plan.max_attempts == 10_000
    assert 1 <= len(plan.retry_schedule) <= 64
    times = [step.scheduled_at for step in plan.retry_schedule]
    assert times == sorted(times)
    assert plan.retry_schedule[0].scheduled_at == NOW + timedelta(hours=1)


def test_cli_handles_large_file(tmp_path, capsys) -> None:
    events = []
    for i in range(200):
        events.append(
            {
                "event": {
                    "id": f"pay_big_{i}",
                    "amount": 100 + i,
                    "currency": "USD",
                    "failure_code": "timeout",
                    "customer_id": f"cus_{i}",
                    "occurred_at": "2026-08-21T00:00:00Z",
                    "attempt_number": 1,
                },
                "customer": {"id": f"cus_{i}", "name": f"User {i}", "email": f"u{i}@example.com"},
            }
        )
    path = tmp_path / "many.json"
    path.write_text(json.dumps({"events": events}), encoding="utf-8")
    started = time.perf_counter()
    code = main(["--json", "--no-agent", "simulate", str(path)])
    elapsed = time.perf_counter() - started
    assert code == 0
    assert elapsed < 5.0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 200
    assert payload[0]["plan"]["event_id"] == "pay_big_0"
    assert payload[-1]["plan"]["event_id"] == "pay_big_199"
