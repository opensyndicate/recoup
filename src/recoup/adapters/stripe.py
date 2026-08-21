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
from datetime import datetime, timezone
from typing import Any

from recoup.adapters.base import GatewayAdapter, GatewayConfigError, GatewayNotImplemented
from recoup.models import Customer, FailedPayment, PaymentEvent, RecoveryAction, parse_dt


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
    body = payload.get("data", payload)
    if isinstance(body, dict) and "object" in body and isinstance(body["object"], dict):
        entity = body["object"]
    else:
        entity = payload

    created = entity.get("created")
    if isinstance(created, (int, float)):
        occurred = datetime.fromtimestamp(int(created), tz=timezone.utc)
    else:
        occurred = parse_dt(entity.get("created") or entity.get("occurred_at"))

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

    amount = entity.get("amount") or entity.get("amount_due") or entity.get("amount_remaining") or 0
    customer_id = str(
        entity.get("customer")
        or (entity.get("billing_details") or {}).get("email")
        or "unknown"
    )
    if isinstance(customer_id, dict):
        customer_id = str(customer_id.get("id") or "unknown")

    metadata = entity.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    event = PaymentEvent(
        id=str(entity.get("id") or "pi_unknown"),
        amount=int(amount),
        currency=str(entity.get("currency") or "usd").upper(),
        failure_code=str(failure_code),
        customer_id=customer_id,
        occurred_at=occurred,
        gateway="stripe",
        status=str(entity.get("status") or "failed"),
        failure_reason=str(failure_reason),
        payment_method=str(
            (entity.get("payment_method_types") or ["card"])[0]
            if isinstance(entity.get("payment_method_types"), list)
            else entity.get("type") or "card"
        ),
        subscription_id=entity.get("subscription") or metadata.get("subscription_id"),
        invoice_id=entity.get("invoice") if isinstance(entity.get("invoice"), str) else None,
        attempt_number=int(entity.get("attempt_count") or metadata.get("attempt_number") or 1),
        is_subscription=bool(entity.get("subscription") or metadata.get("subscription_id")),
        metadata={k: v for k, v in metadata.items() if isinstance(k, str)},
    )
    if customer is None:
        billing = entity.get("billing_details") or {}
        email = ""
        name = "there"
        if isinstance(billing, dict):
            email = str(billing.get("email") or "")
            name = str(billing.get("name") or email or "there")
        customer = Customer(
            id=customer_id,
            name=name,
            email=email or str(metadata.get("email") or ""),
            plan_name=metadata.get("plan_name"),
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
