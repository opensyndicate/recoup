"""Razorpay adapter stub. Read-and-test-only. Does not charge or refund.

v0 does not call the Razorpay API. Feed test-mode payloads through
``from_payment_entity`` (unit-tested, no network) or use SimulatedAdapter.

Required env:
  RAZORPAY_KEY_ID      must start with rzp_test_
  RAZORPAY_KEY_SECRET  test secret, never a live key

Live keys (rzp_live_) are rejected. Nothing in this module captures a
payment, creates an order, or sends a customer notification.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from recoup.adapters.base import GatewayAdapter, GatewayConfigError, GatewayNotImplemented
from recoup.models import (
    Customer,
    FailedPayment,
    PaymentEvent,
    RecoveryAction,
    as_int,
    parse_dt,
    ref_id,
    _opt_str,
)


def _require_test_keys(
    key_id: str | None = None,
    key_secret: str | None = None,
) -> tuple[str, str]:
    key_id = (key_id if key_id is not None else os.environ.get("RAZORPAY_KEY_ID", "")).strip()
    key_secret = (
        key_secret if key_secret is not None else os.environ.get("RAZORPAY_KEY_SECRET", "")
    ).strip()
    if not key_id or not key_secret:
        raise GatewayConfigError(
            "RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET must be set to test-mode values "
            "(rzp_test_...). Recoup does not accept live keys."
        )
    if key_id.startswith("rzp_live_") or key_secret.startswith("rzp_live_"):
        raise GatewayConfigError(
            "Live Razorpay keys are not accepted. Use rzp_test_ credentials. "
            "v0 never charges a customer."
        )
    if not key_id.startswith("rzp_test_"):
        raise GatewayConfigError(
            "Expected a Razorpay test-mode key id (rzp_test_...). "
            "Live and unknown prefixes are rejected."
        )
    return key_id, key_secret


def from_payment_entity(
    payload: dict[str, Any],
    *,
    customer: Customer | None = None,
) -> FailedPayment:
    """Map a Razorpay payment entity (or payment.failed webhook payload) to Recoup models.

    This is a pure function. It does not call the network.
    """
    if not isinstance(payload, dict):
        raise ValueError("expected a Razorpay payment object")
    body = payload.get("payload", payload)
    if isinstance(body, dict) and "payment" in body and isinstance(body["payment"], dict):
        entity = body["payment"].get("entity", body["payment"])
    else:
        entity = body.get("entity", body) if isinstance(body, dict) else payload
    if not isinstance(entity, dict):
        raise ValueError("expected a Razorpay payment object")

    notes = entity.get("notes") or {}
    if not isinstance(notes, dict):
        notes = {}
    occurred = parse_dt(entity.get("created_at"))

    # Razorpay often wraps the real cause in error_reason, with a generic error_code.
    failure_code = str(
        entity.get("error_reason")
        or entity.get("error_code")
        or entity.get("status")
        or "generic_decline"
    )
    failure_reason = str(
        entity.get("error_description") or entity.get("error_reason") or failure_code
    )
    customer_id = (
        ref_id(entity.get("customer_id"))
        or ref_id(notes.get("customer_id"))
        or str(entity.get("email") or "unknown")
    )
    subscription_id = ref_id(entity.get("subscription_id")) or ref_id(notes.get("subscription_id"))
    event = PaymentEvent(
        id=str(entity.get("id") or entity.get("payment_id") or "pay_unknown"),
        amount=as_int(entity.get("amount"), field="amount", default=0),
        currency=str(entity.get("currency") or "INR"),
        failure_code=failure_code,
        customer_id=customer_id,
        occurred_at=occurred,
        gateway="razorpay",
        status=str(entity.get("status") or "failed"),
        failure_reason=failure_reason,
        payment_method=str(entity.get("method") or "card"),
        subscription_id=subscription_id,
        invoice_id=_opt_str(entity.get("invoice_id")),
        attempt_number=as_int(
            entity.get("attempt_number") or notes.get("attempt_number"),
            field="attempt_number",
            default=1,
        ),
        is_subscription=bool(subscription_id),
        metadata={k: v for k, v in notes.items() if isinstance(k, str)},
    )
    if customer is None:
        plan_name = notes.get("plan_name")
        customer = Customer(
            id=customer_id,
            name=str(notes.get("name") or entity.get("email") or "there"),
            email=str(entity.get("email") or notes.get("email") or ""),
            phone=_opt_str(entity.get("contact") or notes.get("contact")),
            plan_name=None if plan_name is None else str(plan_name),
        )
    return FailedPayment(event=event, customer=customer, history=[])


class RazorpayAdapter(GatewayAdapter):
    """Test-mode stub. Constructor checks keys. list_failed is not implemented in v0."""

    name = "razorpay"

    def __init__(
        self,
        key_id: str | None = None,
        key_secret: str | None = None,
    ) -> None:
        # Secrets are kept on the instance and never logged.
        self._key_id, self._key_secret = _require_test_keys(key_id, key_secret)

    def list_failed(
        self,
        since: datetime | None = None,
        limit: int = 50,
    ) -> list[FailedPayment]:
        raise GatewayNotImplemented(
            "Razorpay list_failed is not implemented in v0. Map a payment.failed "
            "webhook through recoup.adapters.razorpay.from_payment_entity, or run "
            "`recoup simulate examples/events.json`. This stub never charges a card."
        )

    def record_attempt(self, event_id: str, action: RecoveryAction) -> None:
        raise GatewayNotImplemented(
            "Razorpay record_attempt is not implemented in v0. Store RecoveryAction "
            "in your own system. This method will not create a Razorpay payment."
        )
