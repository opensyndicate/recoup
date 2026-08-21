from __future__ import annotations

from datetime import datetime, timezone

import pytest

from recoup.models import (
    Customer,
    FailedPayment,
    PaymentEvent,
    RecoveryAttempt,
    format_money,
    parse_dt,
    to_dict,
)


def test_parse_dt_z_and_naive() -> None:
    z = parse_dt("2026-08-21T10:00:00Z")
    assert z == datetime(2026, 8, 21, 10, 0, tzinfo=timezone.utc)
    naive = parse_dt("2026-08-21T10:00:00")
    assert naive.tzinfo == timezone.utc
    aware = datetime(2026, 8, 21, 10, 0, tzinfo=timezone.utc)
    assert parse_dt(aware) is aware


def test_format_money() -> None:
    assert format_money(49900, "INR") == "INR 499.00"
    assert format_money(2000, "usd") == "USD 20.00"
    assert format_money(1500, "JPY") == "JPY 1500"


def test_payment_event_from_dict_defaults() -> None:
    event = PaymentEvent.from_dict(
        {
            "id": "pay_1",
            "amount": "1500",
            "currency": "USD",
            "failure_code": "insufficient_funds",
            "customer_id": "cus_1",
            "occurred_at": "2026-08-21T00:00:00Z",
            "subscription_id": "sub_1",
        }
    )
    assert event.attempt_number == 1
    assert event.is_subscription is True
    assert event.gateway == "simulated"
    assert event.amount == 1500


def test_customer_vip_and_channel() -> None:
    vip = Customer.from_dict(
        {
            "id": "c",
            "name": "Ada",
            "email": "ada@example.com",
            "risk_flags": ["VIP"],
            "preferred_channel": "carrier-pigeon",
        }
    )
    assert vip.is_vip is True
    assert vip.preferred_channel == "email"


def test_failed_payment_requires_customer() -> None:
    with pytest.raises(ValueError, match="customer"):
        FailedPayment.from_dict(
            {
                "event": {
                    "id": "pay_1",
                    "amount": 1,
                    "currency": "USD",
                    "failure_code": "x",
                    "customer_id": "c",
                    "occurred_at": "2026-08-21T00:00:00Z",
                }
            }
        )


def test_failed_payment_flat_shape() -> None:
    item = FailedPayment.from_dict(
        {
            "id": "pay_flat",
            "amount": 9,
            "currency": "USD",
            "failure_code": "timeout",
            "customer_id": "c",
            "occurred_at": "2026-08-21T00:00:00Z",
            "customer": {"id": "c", "name": "Pat", "email": "pat@example.com"},
            "history": [{"at": "2026-08-20T00:00:00Z", "kind": "retry", "stage": "soft"}],
        }
    )
    assert item.event.id == "pay_flat"
    assert item.customer.name == "Pat"
    assert item.history[0].kind == "retry"


def test_to_dict_iso_timestamps() -> None:
    event = PaymentEvent.from_dict(
        {
            "id": "pay_1",
            "amount": 1,
            "currency": "USD",
            "failure_code": "x",
            "customer_id": "c",
            "occurred_at": "2026-08-21T00:00:00Z",
        }
    )
    dumped = to_dict(event)
    assert dumped["occurred_at"].startswith("2026-08-21")
    assert dumped["id"] == "pay_1"


def test_recovery_attempt_from_dict() -> None:
    item = RecoveryAttempt.from_dict({"at": "2026-08-21T00:00:00+00:00", "kind": "notify"})
    assert item.stage == "soft"
    assert item.result == "planned"
