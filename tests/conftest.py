from __future__ import annotations

from datetime import datetime

import pytest

from helpers import NOW, make_customer, make_event
from recoup.models import Customer, PaymentEvent


@pytest.fixture(autouse=True)
def _no_network_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI and local runs must never call a live API or a live gateway."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("RAZORPAY_KEY_ID", raising=False)
    monkeypatch.delenv("RAZORPAY_KEY_SECRET", raising=False)


@pytest.fixture
def now() -> datetime:
    return NOW


@pytest.fixture
def customer() -> Customer:
    return make_customer()


@pytest.fixture
def event() -> PaymentEvent:
    return make_event()
