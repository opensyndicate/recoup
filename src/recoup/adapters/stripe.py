"""Stripe adapter stub. Read-and-test-only. Does not charge or refund.

v0 does not call the Stripe API. Feed test-mode payloads through
``from_stripe_object`` (unit-tested, no network) or use SimulatedAdapter.

Required env:
  STRIPE_SECRET_KEY  must start with sk_test_

Live keys (sk_live_) are rejected. Nothing in this module captures a
PaymentIntent, creates an Invoice, or sends a receipt.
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
)


def _require_test_key(api_key: str | None = None) -> str:
    key = (api_key if api_key is not None else os.environ.get("STRIPE_SECRET_KEY", "")).strip()
    if not key:
        raise GatewayConfigError(
            "STRIPE_SECRET_KEY must be set to a test-mode value (sk_test_...). "
            "Recoup does not accept live keys."
        )
    if key.startswith("sk_live_"):
        raise GatewayConfigError(
            "Live Stripe keys are not accepted. Use a sk_test_ key. "
            "v0 never charges a customer."
        )
    if not key.startswith("sk_test_"):
        raise GatewayConfigError(
            "Expected a Stripe test-mode secret (sk_test_...). "
            "Live and unknown prefixes are rejected."
        )
    return key


def from_stripe_object(
    payload: dict[str, Any],
    *,
    customer: Customer | None = None,
) -> FailedPayment:
    """Map a Stripe PaymentIntent, Charge, or Invoice payment_failed object.

    This is a pure function. It does not call the network.
    """
    if not isinstance(payload, dict):
        raise ValueError("expected a Stripe object")
    body = payload.get("data", payload)
    if isinstance(body, dict) and "object" in body and isinstance(body["object"], dict):
        entity = body["object"]
    else:
        entity = payload
    if not isinstance(entity, dict):
        raise ValueError("expected a Stripe object")

    occurred = parse_dt(entity.get("created") if entity.get("created") not in (None, "") else entity.get("occurred_at"))

    error = entity.get("last_payment_error") or entity.get("outcome") or {}
    if not isinstance(error, dict):
        error = {}
    charge = entity.get("charge")
    if isinstance(charge, dict):
        failure_code = (
            charge.get("failure_code")
            or error.get("decline_code")
            or error.get("code")
            or "generic_decline"
        )
        failure_reason = str(
            charge.get("failure_message")
            or error.get("message")
            or failure_code
        )
    else:
        failure_code = error.get("decline_code") or error.get("code") or entity.get("failure_code") or "generic_decline"
        failure_reason = str(error.get("message") or entity.get("failure_message") or failure_code)

    amount = entity.get("amount")
    if amount in (None, ""):
        amount = entity.get("amount_due")
    if amount in (None, ""):
        amount = entity.get("amount_remaining")
    amount = as_int(amount, field="amount", default=0)

    raw_customer = entity.get("customer")
    billing = entity.get("billing_details")
    billing_email = ""
    if isinstance(billing, dict):
        billing_email = str(billing.get("email") or "")
    customer_id = ref_id(raw_customer) or billing_email or "unknown"

    metadata = entity.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    method_types = entity.get("payment_method_types")
    if isinstance(method_types, list) and method_types:
        payment_method = str(method_types[0] or "card")
    else:
        payment_method = str(entity.get("type") or "card")

    subscription_id = ref_id(entity.get("subscription")) or ref_id(metadata.get("subscription_id"))
    invoice_id = entity.get("invoice") if isinstance(entity.get("invoice"), str) else ref_id(entity.get("invoice"))

    event = PaymentEvent(
        id=str(entity.get("id") or "pi_unknown"),
        amount=amount,
        currency=str(entity.get("currency") or "usd").upper(),
        failure_code=str(failure_code),
        customer_id=customer_id,
        occurred_at=occurred,
        gateway="stripe",
        status=str(entity.get("status") or "failed"),
        failure_reason=str(failure_reason),
        payment_method=payment_method,
        subscription_id=subscription_id,
        invoice_id=invoice_id,
        attempt_number=as_int(
            entity.get("attempt_count") or metadata.get("attempt_number"),
            field="attempt_number",
            default=1,
        ),
        is_subscription=bool(subscription_id),
        metadata={k: v for k, v in metadata.items() if isinstance(k, str)},
    )
    if customer is None:
        email = billing_email
        name = "there"
        if isinstance(billing, dict):
            name = str(billing.get("name") or email or "there")
        elif isinstance(raw_customer, dict):
            email = email or str(raw_customer.get("email") or "")
            name = str(raw_customer.get("name") or email or "there")
        customer = Customer(
            id=customer_id,
            name=name,
            email=email or str(metadata.get("email") or ""),
            plan_name=str(metadata["plan_name"]) if metadata.get("plan_name") is not None else None,
        )
    return FailedPayment(event=event, customer=customer, history=[])


class StripeAdapter(GatewayAdapter):
    """Test-mode stub. Constructor checks keys. list_failed is not implemented in v0."""

    name = "stripe"

    def __init__(self, api_key: str | None = None) -> None:
        # Secret is kept on the instance and never logged.
        self._api_key = _require_test_key(api_key)

    def list_failed(
        self,
        since: datetime | None = None,
        limit: int = 50,
    ) -> list[FailedPayment]:
        raise GatewayNotImplemented(
            "Stripe list_failed is not implemented in v0. Map an invoice.payment_failed "
            "or payment_intent.payment_failed payload through "
            "recoup.adapters.stripe.from_stripe_object, or run "
            "`recoup simulate examples/events.json`. This stub never charges a card."
        )

    def record_attempt(self, event_id: str, action: RecoveryAction) -> None:
        raise GatewayNotImplemented(
            "Stripe record_attempt is not implemented in v0. Store RecoveryAction "
            "in your own system. This method will not create a PaymentIntent or Invoice."
        )
