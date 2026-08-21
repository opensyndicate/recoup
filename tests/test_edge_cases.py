"""Empty, malformed, unicode, and boundary inputs for parsers and the planner."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pytest

from recoup.adapters.razorpay import from_payment_entity
from recoup.adapters.simulated import SimulatedAdapter
from recoup.adapters.stripe import from_stripe_object
from recoup.cli import main
from recoup.models import (
    Customer,
    FailedPayment,
    PaymentEvent,
    RecoveryAction,
    format_money,
    parse_dt,
    to_dict,
)
from recoup.policy import (
    FRAUD_CODES,
    HARD_CODES,
    PolicyConfig,
    PolicyEngine,
    SOFT_CODES,
    classify_failure,
)
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event, make_history


def _event_payload(**overrides) -> dict:
    body = {
        "id": "pay_edge",
        "amount": 49900,
        "currency": "INR",
        "failure_code": "insufficient_funds",
        "customer_id": "cus_edge",
        "occurred_at": "2026-08-21T10:00:00Z",
        "attempt_number": 1,
    }
    body.update(overrides)
    return body


def _item_payload(**overrides) -> dict:
    body = {
        "event": _event_payload(),
        "customer": {"id": "cus_edge", "name": "Pat", "email": "pat@example.com"},
        "history": [],
    }
    body.update(overrides)
    return body


# --- missing / empty / wrong types ---


def test_parse_dt_none_uses_default() -> None:
    stamp = datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert parse_dt(None, default=stamp) is stamp


def test_parse_dt_empty_string_raises() -> None:
    with pytest.raises(ValueError, match="empty string"):
        parse_dt("")
    with pytest.raises(ValueError, match="empty string"):
        parse_dt("   ")


def test_parse_dt_rejects_bool_and_garbage() -> None:
    with pytest.raises(ValueError, match="could not parse timestamp"):
        parse_dt(True)
    with pytest.raises(ValueError, match="could not parse timestamp"):
        parse_dt("not-a-date")
    with pytest.raises(ValueError, match="could not parse timestamp"):
        parse_dt("2026-13-40T99:99:99Z")
    with pytest.raises(ValueError, match="could not parse timestamp"):
        parse_dt(math.inf)
    with pytest.raises(ValueError, match="could not parse timestamp"):
        parse_dt(math.nan)


def test_parse_dt_unix_seconds() -> None:
    stamp = parse_dt(1_690_000_000)
    assert stamp == datetime.fromtimestamp(1_690_000_000, tz=timezone.utc)


def test_parse_dt_huge_unix_raises() -> None:
    with pytest.raises(ValueError, match="could not parse timestamp"):
        parse_dt(10**20)


def test_format_money_rejects_none_and_non_numeric() -> None:
    with pytest.raises(ValueError, match="amount"):
        format_money(None, "USD")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="amount"):
        format_money("abc", "USD")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="currency"):
        format_money(100, 12)  # type: ignore[arg-type]


def test_format_money_zero_and_negative_and_missing_currency() -> None:
    assert format_money(0, "USD") == "USD 0.00"
    assert format_money(0, "JPY") == "JPY 0"
    assert format_money(-50, "USD") == "USD -0.50"
    assert format_money(199, None) == "USD 1.99"  # type: ignore[arg-type]


def test_payment_event_missing_fields() -> None:
    with pytest.raises(ValueError, match="missing required field: id"):
        PaymentEvent.from_dict({k: v for k, v in _event_payload().items() if k != "id"})
    with pytest.raises(ValueError, match="missing required field: amount"):
        PaymentEvent.from_dict({k: v for k, v in _event_payload().items() if k != "amount"})
    with pytest.raises(ValueError, match="missing required field: customer_id"):
        PaymentEvent.from_dict({k: v for k, v in _event_payload().items() if k != "customer_id"})


def test_payment_event_wrong_amount_type() -> None:
    with pytest.raises(ValueError, match="amount"):
        PaymentEvent.from_dict(_event_payload(amount=None))
    with pytest.raises(ValueError, match="amount"):
        PaymentEvent.from_dict(_event_payload(amount="12.5"))
    with pytest.raises(ValueError, match="amount"):
        PaymentEvent.from_dict(_event_payload(amount=True))
    with pytest.raises(ValueError, match="amount"):
        PaymentEvent.from_dict(_event_payload(amount=[1]))


def test_payment_event_not_an_object() -> None:
    with pytest.raises(ValueError, match="must be an object"):
        PaymentEvent.from_dict(["id"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an object"):
        PaymentEvent.from_dict(None)  # type: ignore[arg-type]


def test_payment_event_preserves_attempt_zero() -> None:
    event = PaymentEvent.from_dict(_event_payload(attempt_number=0))
    assert event.attempt_number == 0
    history = make_history("retry", "retry")
    plan = PolicyEngine().plan(event, make_customer(), history, now=NOW)
    assert plan.attempt_index == 3


def test_payment_event_empty_attempt_defaults_to_one() -> None:
    event = PaymentEvent.from_dict(_event_payload(attempt_number=""))
    assert event.attempt_number == 1


def test_payment_event_metadata_must_be_object() -> None:
    with pytest.raises(ValueError, match="metadata"):
        PaymentEvent.from_dict(_event_payload(metadata="nope"))


def test_payment_event_extra_fields_are_ignored() -> None:
    event = PaymentEvent.from_dict(_event_payload(bonus="ignored", unexpected=123))
    assert event.id == "pay_edge"
    assert event.metadata == {}


def test_customer_missing_id_and_wrong_flags() -> None:
    with pytest.raises(ValueError, match="missing required field: id"):
        Customer.from_dict({"name": "Pat", "email": "p@example.com"})
    with pytest.raises(ValueError, match="risk_flags"):
        Customer.from_dict({"id": "c", "name": "Pat", "email": "p@example.com", "risk_flags": 1})
    with pytest.raises(ValueError, match="ltv"):
        Customer.from_dict({"id": "c", "name": "Pat", "email": "p@example.com", "ltv": "lots"})


def test_customer_empty_name_and_channel() -> None:
    customer = Customer.from_dict({"id": "c", "name": "", "email": "", "preferred_channel": ""})
    assert customer.name == "there"
    assert customer.preferred_channel == "email"
    assert customer.email == ""


def test_failed_payment_wrong_shapes() -> None:
    with pytest.raises(ValueError, match="must be an object"):
        FailedPayment.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="customer object is required"):
        FailedPayment.from_dict({"event": _event_payload(), "customer": None})
    with pytest.raises(ValueError, match="history must be a list"):
        FailedPayment.from_dict(_item_payload(history={"kind": "retry"}))
    with pytest.raises(ValueError, match="history entry"):
        FailedPayment.from_dict(_item_payload(history=["retry"]))
    with pytest.raises(ValueError, match="must be an object"):
        FailedPayment.from_dict({"event": "pay_x", "customer": {"id": "c", "name": "n", "email": "e"}})


def test_recovery_action_missing_kind_and_bad_delay() -> None:
    with pytest.raises(ValueError, match="missing required field: kind"):
        RecoveryAction.from_dict({"stage": "soft"})
    with pytest.raises(ValueError, match="delay_hours"):
        RecoveryAction.from_dict({"kind": "retry", "delay_hours": "soon"})
    with pytest.raises(ValueError, match="finite"):
        RecoveryAction.from_dict({"kind": "retry", "delay_hours": math.inf})


def test_classify_failure_none_empty_and_wrong_types() -> None:
    assert classify_failure(None, None) == "unknown"
    assert classify_failure("", "") == "unknown"
    assert classify_failure(123, None) == "unknown"
    assert classify_failure(None, 0) == "unknown"


def test_policy_engine_rejects_wrong_types() -> None:
    engine = PolicyEngine()
    with pytest.raises(TypeError, match="PaymentEvent"):
        engine.plan("pay", make_customer(), now=NOW)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Customer"):
        engine.plan(make_event(), "cus", now=NOW)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="history"):
        engine.plan(make_event(), make_customer(), history="retry", now=NOW)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="history items"):
        engine.plan(make_event(), make_customer(), history=[{"kind": "retry"}], now=NOW)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="now"):
        engine.plan(make_event(), make_customer(), now="2026-08-21")  # type: ignore[arg-type]


def test_policy_config_rejects_invalid_knobs() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        PolicyConfig(max_attempts=-1)
    with pytest.raises(ValueError, match="max_attempts"):
        PolicyConfig(max_attempts=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_attempts"):
        PolicyConfig(max_attempts=10_001)
    with pytest.raises(ValueError, match="retry delay hours must be >= 0"):
        PolicyConfig(retry_schedule_hours=(-1.0,))
    with pytest.raises(ValueError, match="finite"):
        PolicyConfig(retry_schedule_hours=(math.inf,))
    with pytest.raises(ValueError, match="finite"):
        PolicyConfig(retry_schedule_hours=(math.nan,))
    with pytest.raises(ValueError, match="too large"):
        PolicyConfig(retry_schedule_hours=(1e20,))
    with pytest.raises(ValueError, match="sequence"):
        PolicyConfig(retry_schedule_hours="1,2")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stages"):
        PolicyConfig(stages="soft")  # type: ignore[arg-type]


def test_max_attempts_zero_closes_immediately() -> None:
    plan = PolicyEngine(PolicyConfig(max_attempts=0)).plan(make_event(), make_customer(), now=NOW)
    assert plan.status == "exhausted"
    assert plan.next_action.kind == "close"


def test_delay_zero_retries_immediately() -> None:
    plan = PolicyEngine(PolicyConfig(retry_schedule_hours=(0.0, 1.0), max_attempts=3)).plan(
        make_event(), make_customer(), now=NOW
    )
    assert plan.next_action.kind == "retry"
    assert plan.next_action.delay_hours == 0.0
    assert plan.next_action.scheduled_at == NOW


# --- unicode, emoji, control characters ---


def test_unicode_and_emoji_in_customer_copy() -> None:
    customer = make_customer(name="Ada  Lovelace", email="ada@exámple.com", plan_name="Pro  monthly")
    event = make_event(failure_reason="बैंक ने मना किया")
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert "Ada  Lovelace" in message.body
    assert "Pro  monthly" in message.body
    assert "बैंक ने मना किया" in message.body
    assert message.to == "ada@exámple.com"


def test_control_characters_are_kept_not_silently_dropped() -> None:
    customer = make_customer(name="Ada\x00Lovelace")
    plan = PolicyEngine().plan(make_event(), customer, now=NOW)
    message = draft_message(make_event(), customer, plan, now=NOW)
    assert "\x00" in message.body


def test_classify_failure_unicode_reason() -> None:
    assert classify_failure("mystery", "卡片被盗 stolen card") == "fraud"
    assert classify_failure("コード", "不明") == "unknown"


# --- boundary datetimes ---


def test_datetime_min_is_usable() -> None:
    earliest = datetime.min.replace(tzinfo=timezone.utc)
    event = make_event(occurred_at=earliest, attempt_number=1)
    plan = PolicyEngine().plan(event, make_customer(), now=earliest)
    assert plan.next_action.kind == "retry"
    message = draft_message(event, make_customer(), plan, now=earliest)
    assert "0001-01-01" in message.body


def test_datetime_max_does_not_overflow_on_retry() -> None:
    latest = datetime.max.replace(tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="datetime range"):
        PolicyEngine().plan(make_event(), make_customer(), now=latest)


# --- malformed loaders (JSON, schema, duplicate keys) ---


def test_simulated_events_null_raises(tmp_path: Path) -> None:
    path = tmp_path / "null.json"
    path.write_text('{"events": null}', encoding="utf-8")
    with pytest.raises(ValueError, match="events must be a list"):
        SimulatedAdapter.from_file(path)


def test_simulated_events_object_raises(tmp_path: Path) -> None:
    path = tmp_path / "obj.json"
    path.write_text('{"events": {"id": "pay_x"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="events must be a list"):
        SimulatedAdapter.from_file(path)


def test_simulated_mixed_rows_raise(tmp_path: Path) -> None:
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps([_item_payload(), "not-an-object"]), encoding="utf-8")
    with pytest.raises(ValueError, match="each event entry"):
        SimulatedAdapter.from_file(path)


def test_simulated_truncated_json(tmp_path: Path) -> None:
    path = tmp_path / "trunc.json"
    path.write_text('{"events": [{"event":', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        SimulatedAdapter.from_file(path)


def test_simulated_html_payload(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text("<html><body>not json</body></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        SimulatedAdapter.from_file(path)


def test_simulated_utf8_bom_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(_item_payload()).encode("utf-8"))
    rows = SimulatedAdapter.from_file(path).list_failed()
    assert rows[0].event.id == "pay_edge"


def test_simulated_latin1_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "latin1.json"
    path.write_bytes(b'{"id": "pay_\xff"}')
    with pytest.raises(ValueError, match="UTF-8"):
        SimulatedAdapter.from_file(path)


def test_simulated_duplicate_json_keys_keep_last(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text(
        '{"event": {"id": "first", "amount": 1, "currency": "USD", "failure_code": "timeout",'
        '"customer_id": "c", "occurred_at": "2026-08-21T00:00:00Z", "id": "second"},'
        '"customer": {"id": "c", "name": "Pat", "email": "p@example.com"}}',
        encoding="utf-8",
    )
    rows = SimulatedAdapter.from_file(path).list_failed()
    assert rows[0].event.id == "second"


def test_simulated_empty_list_is_valid(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")
    assert SimulatedAdapter.from_file(path).list_failed() == []


def test_simulated_naive_occurred_at_compares_as_utc() -> None:
    item = FailedPayment(
        event=make_event(occurred_at=datetime(2026, 8, 21, 12, 0, 0)),
        customer=make_customer(),
    )
    adapter = SimulatedAdapter([item])
    rows = adapter.list_failed(since=datetime(2026, 8, 21, 11, 0, tzinfo=timezone.utc))
    assert len(rows) == 1
    rows = adapter.list_failed(since=datetime(2026, 8, 21, 13, 0, tzinfo=timezone.utc))
    assert rows == []


def test_cli_empty_events_returns_1(tmp_path: Path, capsys) -> None:
    path = tmp_path / "empty.json"
    path.write_text('{"events": []}', encoding="utf-8")
    assert main(["--no-agent", "simulate", str(path)]) == 1
    assert "no failed payments" in capsys.readouterr().err


def test_cli_directory_returns_1(tmp_path: Path, capsys) -> None:
    assert main(["--no-agent", "plan", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "not found" in err.lower() or "recoup:" in err


# --- stripe / razorpay malformed payloads ---


def test_from_stripe_rejects_non_dict() -> None:
    with pytest.raises(ValueError, match="Stripe object"):
        from_stripe_object("not a dict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Stripe object"):
        from_stripe_object([{"id": "pi"}])  # type: ignore[arg-type]


def test_from_stripe_nested_customer_uses_id() -> None:
    item = from_stripe_object(
        {
            "id": "pi_nested",
            "amount": 100,
            "currency": "usd",
            "created": 1_690_000_000,
            "customer": {"id": "cus_nested", "email": "n@example.com", "name": "Nested"},
            "subscription": {"id": "sub_nested"},
            "last_payment_error": {"decline_code": "insufficient_funds"},
        }
    )
    assert item.event.customer_id == "cus_nested"
    assert item.event.subscription_id == "sub_nested"
    assert item.customer.id == "cus_nested"
    assert item.customer.email == "n@example.com"


def test_from_stripe_billing_details_not_dict() -> None:
    item = from_stripe_object(
        {
            "id": "pi_bd",
            "amount": 100,
            "currency": "usd",
            "created": 1_690_000_000,
            "customer": "cus_1",
            "billing_details": "oops",
        }
    )
    assert item.event.customer_id == "cus_1"
    assert item.customer.email == ""


def test_from_stripe_non_integer_amount() -> None:
    with pytest.raises(ValueError, match="amount"):
        from_stripe_object({"id": "pi", "amount": "20.50", "currency": "usd", "created": 1, "customer": "c"})


def test_from_razorpay_rejects_non_dict() -> None:
    with pytest.raises(ValueError, match="Razorpay"):
        from_payment_entity("pay_x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Razorpay"):
        from_payment_entity(["pay_x"])  # type: ignore[arg-type]


def test_from_razorpay_notes_not_dict() -> None:
    item = from_payment_entity(
        {
            "id": "pay_r",
            "amount": 100,
            "currency": "INR",
            "status": "failed",
            "email": "a@example.com",
            "created_at": 1_690_000_000,
            "notes": "not-an-object",
            "contact": 910000000001,
        }
    )
    assert item.event.id == "pay_r"
    assert item.customer.phone == "910000000001"


def test_from_razorpay_missing_entity_in_envelope() -> None:
    with pytest.raises(ValueError, match="Razorpay"):
        from_payment_entity({"payload": {"payment": {"entity": "nope"}}})


def test_code_sets_are_disjoint() -> None:
    assert not (SOFT_CODES & HARD_CODES)
    assert not (SOFT_CODES & FRAUD_CODES)
    assert not (HARD_CODES & FRAUD_CODES)


def test_to_dict_roundtrip_keys() -> None:
    event = PaymentEvent.from_dict(_event_payload())
    dumped = to_dict(event)
    assert dumped["id"] == "pay_edge"
    assert dumped["occurred_at"].endswith("+00:00") or "T" in dumped["occurred_at"]
    restored = PaymentEvent.from_dict(dumped)
    assert restored.id == event.id
    assert restored.amount == event.amount
