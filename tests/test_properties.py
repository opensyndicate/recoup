"""Property-based tests for pure policy, money, and parser helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from hypothesis import given, settings, strategies as st

from recoup.models import (
    PaymentEvent,
    RecoveryAttempt,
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
    delay_hours_for_attempt,
    stage_for_attempt,
)
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event, make_history

KINDS = {"retry", "notify", "escalate", "close"}
CLASSES = {"soft", "hard", "fraud", "unknown"}
STATUSES = {"recovering", "exhausted", "escalate"}

_settings = settings(max_examples=80, deadline=400)


@_settings
@given(st.one_of(st.none(), st.text(max_size=200), st.integers(), st.booleans(), st.floats(allow_nan=True)))
def test_classify_failure_always_returns_a_known_class(code) -> None:
    result = classify_failure(code, None)
    assert result in CLASSES
    again = classify_failure(None, code)
    assert again in CLASSES


@_settings
@given(st.sampled_from(sorted(SOFT_CODES)))
def test_soft_codes_are_soft_regardless_of_case(code: str) -> None:
    assert classify_failure(code, None) == "soft"
    assert classify_failure(code.upper(), None) == "soft"
    assert classify_failure(code.replace("_", "-"), None) == "soft"


@_settings
@given(st.sampled_from(sorted(HARD_CODES)))
def test_hard_codes_are_hard_regardless_of_case(code: str) -> None:
    assert classify_failure(code, None) == "hard"
    assert classify_failure(code.upper(), None) == "hard"


@_settings
@given(st.sampled_from(sorted(FRAUD_CODES)), st.sampled_from(sorted(SOFT_CODES | HARD_CODES)))
def test_fraud_wins_over_other_tokens(fraud: str, other: str) -> None:
    assert classify_failure(fraud, other) == "fraud"
    assert classify_failure(other, fraud.replace("_", " ")) == "fraud"


@_settings
@given(st.integers(min_value=0, max_value=10**9), st.sampled_from(["USD", "INR", "EUR", "usd", "jpy", "JPY"]))
def test_format_money_shape(amount: int, currency: str) -> None:
    text = format_money(amount, currency)
    code = currency.upper()
    assert text.startswith(code + " ")
    rest = text[len(code) + 1 :]
    if code == "JPY":
        assert rest == str(amount)
        assert "." not in rest
    else:
        assert rest.count(".") == 1
        whole, frac = rest.split(".")
        assert len(frac) == 2
        assert whole.lstrip("-").isdigit() or whole == "0" or whole.startswith("-")


@_settings
@given(
    st.datetimes(
        min_value=datetime(1970, 1, 2),
        max_value=datetime(2100, 12, 31),
        timezones=st.just(timezone.utc),
    )
)
def test_parse_dt_roundtrip_isoformat(stamp: datetime) -> None:
    parsed = parse_dt(stamp.isoformat())
    assert parsed == stamp
    assert parsed.tzinfo is not None


@_settings
@given(st.integers(min_value=0, max_value=2_000_000_000))
def test_parse_dt_unix_is_utc(seconds: int) -> None:
    parsed = parse_dt(seconds)
    assert parsed.tzinfo is not None
    assert parsed == datetime.fromtimestamp(seconds, tz=timezone.utc)


@_settings
@given(st.integers(min_value=1, max_value=30), st.integers(min_value=1, max_value=8))
def test_stage_for_attempt_stays_in_config(attempt: int, n_stages: int) -> None:
    stages = tuple(f"s{i}" for i in range(n_stages))
    config = PolicyConfig(stages=stages)
    stage = stage_for_attempt(attempt, config)
    assert stage in stages
    if attempt <= n_stages:
        assert stage == stages[attempt - 1]
    else:
        assert stage == stages[-1]


@_settings
@given(st.integers(min_value=1, max_value=20), st.lists(st.floats(min_value=0, max_value=100, allow_nan=False, allow_infinity=False), min_size=1, max_size=5))
def test_delay_hours_for_attempt_matches_schedule(attempt: int, hours: list[float]) -> None:
    config = PolicyConfig(retry_schedule_hours=tuple(hours))
    delay = delay_hours_for_attempt(attempt, config)
    assert delay is not None
    index = min(attempt, len(hours)) - 1
    assert delay == float(hours[index])


@_settings
@given(
    st.sampled_from(["insufficient_funds", "expired_card", "stolen_card", "mystery_code"]),
    st.integers(min_value=0, max_value=8),
    st.booleans(),
    st.integers(min_value=0, max_value=1_000_000),
    st.sampled_from(["email", "sms"]),
)
def test_plan_invariants(code: str, attempt: int, vip: bool, amount: int, channel: str) -> None:
    event = make_event(failure_code=code, attempt_number=attempt, amount=amount)
    flags = ["vip"] if vip else []
    customer = make_customer(risk_flags=flags, preferred_channel=channel, phone="+10000000000")
    history = make_history("retry") if attempt == 0 else []
    snapshot = list(history)
    plan = PolicyEngine().plan(event, customer, history, now=NOW)
    assert history == snapshot
    assert plan.next_action.kind in KINDS
    assert plan.status in STATUSES
    assert plan.failure_class == classify_failure(code)
    assert plan.event_id == event.id
    assert plan.customer_id == customer.id
    assert plan.attempt_index >= 1
    times = [step.scheduled_at for step in plan.retry_schedule]
    assert times == sorted(times)
    if plan.failure_class == "fraud":
        assert plan.next_action.kind == "escalate"
        assert plan.notify is None
        assert plan.retryable is False
        assert plan.retry_schedule == []
    else:
        cap = 5 if vip else 4
        if plan.attempt_index >= cap:
            assert plan.next_action.kind == "close"
            assert plan.status == "exhausted"
            assert plan.retryable is False
        elif plan.failure_class == "hard":
            assert plan.next_action.kind == "notify"
            assert plan.retryable is False
        else:
            assert plan.next_action.kind == "retry"
            assert plan.retryable is True
            assert plan.notify is not None
            assert plan.notify.channel == channel
    message = draft_message(event, customer, plan, now=NOW)
    lower = (message.subject + " " + message.body).lower()
    assert "we charged" not in lower
    assert "we have sent" not in lower
    if plan.next_action.kind == "escalate":
        assert message.channel == "internal"
        assert message.to == "ops"


_SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc"), blacklist_characters="\x00"),
    min_size=1,
    max_size=40,
).filter(lambda s: s.strip() != "")


@_settings
@given(
    _SAFE_TEXT,
    st.integers(min_value=0, max_value=10**8),
    st.sampled_from(["USD", "INR", "JPY"]),
    _SAFE_TEXT,
)
def test_payment_event_from_dict_roundtrip(event_id: str, amount: int, currency: str, customer_id: str) -> None:
    payload = {
        "id": event_id,
        "amount": amount,
        "currency": currency,
        "failure_code": "timeout",
        "customer_id": customer_id,
        "occurred_at": "2026-08-21T10:00:00+00:00",
        "attempt_number": 2,
    }
    event = PaymentEvent.from_dict(payload)
    dumped = to_dict(event)
    json.dumps(dumped)
    again = PaymentEvent.from_dict(dumped)
    assert again.id == str(event_id)
    assert again.amount == amount
    assert again.currency == currency
    assert again.attempt_number == 2


@_settings
@given(st.lists(st.sampled_from(["retry", "notify", "close", "escalate"]), max_size=8))
def test_resolve_attempt_from_history_when_zero(kinds: list[str]) -> None:
    event = make_event(attempt_number=0)
    history = [
        RecoveryAttempt(at=NOW, kind=kind, stage="soft", result="failed")
        for kind in kinds
    ]
    plan = PolicyEngine().plan(event, make_customer(), history, now=NOW)
    assert plan.attempt_index == kinds.count("retry") + 1
