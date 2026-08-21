from __future__ import annotations

import pytest

from recoup.adapters.base import GatewayConfigError, GatewayNotImplemented
from recoup.adapters.razorpay import RazorpayAdapter, from_payment_entity
from recoup.adapters.stripe import StripeAdapter, from_stripe_object
from recoup.models import RecoveryAction
from recoup.policy import PolicyEngine, classify_failure
from helpers import NOW, make_customer


def test_stripe_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    with pytest.raises(GatewayConfigError, match="STRIPE_SECRET_KEY"):
        StripeAdapter()


def test_stripe_rejects_live_key() -> None:
    with pytest.raises(GatewayConfigError, match="Live"):
        StripeAdapter(api_key="sk_live_dummy")


def test_stripe_rejects_unknown_prefix() -> None:
    with pytest.raises(GatewayConfigError, match="sk_test_"):
        StripeAdapter(api_key="rk_test_dummy")


def test_stripe_accepts_test_key_but_does_not_list() -> None:
    adapter = StripeAdapter(api_key="sk_test_dummy")
    assert adapter.name == "stripe"
    with pytest.raises(GatewayNotImplemented, match="never charges"):
        adapter.list_failed()
    with pytest.raises(GatewayNotImplemented, match="PaymentIntent"):
        adapter.record_attempt(
            "pi_x",
            RecoveryAction(
                kind="retry",
                stage="soft",
                scheduled_at=NOW,
                channel="none",
                reason="x",
            ),
        )


def test_from_stripe_payment_intent() -> None:
    payload = {
        "id": "pi_123",
        "amount": 2000,
        "currency": "usd",
        "status": "requires_payment_method",
        "created": 1690000000,
        "customer": "cus_123",
        "subscription": "sub_123",
        "attempt_count": 2,
        "last_payment_error": {
            "code": "card_declined",
            "decline_code": "insufficient_funds",
            "message": "Your card has insufficient funds.",
        },
        "payment_method_types": ["card"],
        "metadata": {"plan_name": "Team monthly", "email": "grace@example.com"},
        "billing_details": {"email": "grace@example.com", "name": "Grace Hopper"},
    }
    item = from_stripe_object(payload)
    assert item.event.id == "pi_123"
    assert item.event.gateway == "stripe"
    assert item.event.amount == 2000
    assert item.event.currency == "USD"
    assert item.event.failure_code == "insufficient_funds"
    assert item.event.attempt_number == 2
    assert item.event.is_subscription is True
    assert item.customer.email == "grace@example.com"
    plan = PolicyEngine().plan(item.event, item.customer, now=NOW)
    assert plan.next_action.kind == "retry"
    assert plan.next_action.stage == "firm"


def test_from_stripe_webhook_envelope() -> None:
    payload = {
        "data": {
            "object": {
                "id": "in_999",
                "amount_due": 1500,
                "currency": "eur",
                "created": 1690000000,
                "customer": "cus_9",
                "charge": {
                    "failure_code": "stolen_card",
                    "failure_message": "Stolen card.",
                },
            }
        }
    }
    item = from_stripe_object(payload)
    assert item.event.failure_code == "stolen_card"
    assert classify_failure(item.event.failure_code) == "fraud"


def test_razorpay_requires_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAZORPAY_KEY_ID", raising=False)
    monkeypatch.delenv("RAZORPAY_KEY_SECRET", raising=False)
    with pytest.raises(GatewayConfigError, match="RAZORPAY_KEY"):
        RazorpayAdapter()


def test_razorpay_rejects_live_key() -> None:
    with pytest.raises(GatewayConfigError, match="Live"):
        RazorpayAdapter(key_id="rzp_live_dummy", key_secret="secret")


def test_razorpay_rejects_unknown_prefix() -> None:
    with pytest.raises(GatewayConfigError, match="rzp_test_"):
        RazorpayAdapter(key_id="rzp_prod_dummy", key_secret="secret")


def test_razorpay_accepts_test_key_but_does_not_list() -> None:
    adapter = RazorpayAdapter(key_id="rzp_test_dummy", key_secret="test_secret")
    assert adapter.name == "razorpay"
    with pytest.raises(GatewayNotImplemented, match="never charges"):
        adapter.list_failed()


def test_from_razorpay_payment_entity() -> None:
    payload = {
        "id": "pay_razor",
        "amount": 49900,
        "currency": "INR",
        "status": "failed",
        "method": "card",
        "email": "ada@example.com",
        "contact": "+910000000001",
        "error_code": "GATEWAY_ERROR",
        "error_description": "Payment failed",
        "error_reason": "insufficient_funds",
        "created_at": 1690000000,
        "notes": {
            "customer_id": "cus_ada",
            "name": "Ada Lovelace",
            "plan_name": "Pro monthly",
            "subscription_id": "sub_pro_ada",
            "attempt_number": 1,
        },
    }
    item = from_payment_entity(payload)
    assert item.event.id == "pay_razor"
    assert item.event.gateway == "razorpay"
    assert item.event.failure_code == "insufficient_funds"
    assert item.event.amount == 49900
    assert item.event.is_subscription is True
    assert item.customer.name == "Ada Lovelace"
    plan = PolicyEngine().plan(item.event, item.customer, now=NOW)
    assert plan.next_action.kind == "retry"
    assert plan.notify is not None


def test_from_razorpay_webhook_envelope() -> None:
    payload = {
        "payload": {
            "payment": {
                "entity": {
                    "id": "pay_w",
                    "amount": 100,
                    "currency": "INR",
                    "status": "failed",
                    "email": "a@example.com",
                    "error_reason": "expired_card",
                    "created_at": 1690000000,
                }
            }
        }
    }
    item = from_payment_entity(payload)
    assert item.event.failure_code == "expired_card"
    plan = PolicyEngine().plan(item.event, item.customer or make_customer(), now=NOW)
    assert plan.next_action.kind == "notify"
