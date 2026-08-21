from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from recoup.models import Customer, PaymentEvent, RecoveryAttempt

NOW = datetime(2026, 8, 21, 12, 0, 0, tzinfo=timezone.utc)
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_event(**overrides) -> PaymentEvent:
    base = dict(
        id="pay_x",
        amount=49900,
        currency="INR",
        failure_code="insufficient_funds",
        customer_id="cus_ada",
        occurred_at=NOW,
        gateway="simulated",
        failure_reason="failed",
        payment_method="card",
        attempt_number=1,
        is_subscription=True,
        subscription_id="sub_x",
    )
    base.update(overrides)
    return PaymentEvent(**base)


def make_customer(**overrides) -> Customer:
    base = dict(
        id="cus_ada",
        name="Ada Lovelace",
        email="ada@example.com",
        plan_name="Pro monthly",
        preferred_channel="email",
    )
    base.update(overrides)
    return Customer(**base)


def make_history(*kinds: str) -> list[RecoveryAttempt]:
    rows = []
    for kind in kinds:
        rows.append(
            RecoveryAttempt(
                at=NOW,
                kind=kind,
                stage="soft",
                result="failed",
            )
        )
    return rows
