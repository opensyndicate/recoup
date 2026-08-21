from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from recoup.policy import (
    PolicyConfig,
    PolicyEngine,
    classify_failure,
    delay_hours_for_attempt,
    is_vip,
    next_action,
    plan,
    resolve_attempt_number,
    stage_for_attempt,
)
from helpers import NOW, make_customer, make_event, make_history


@pytest.mark.parametrize(
    "code,reason,expected",
    [
        ("insufficient_funds", "", "soft"),
        ("insufficient_balance", "", "soft"),
        ("generic_decline", "do not honor", "soft"),
        ("processing_error", "", "soft"),
        ("issuer_unavailable", "", "soft"),
        ("try_again_later", "", "soft"),
        ("gateway_error", "", "soft"),
        ("expired_card", "", "hard"),
        ("incorrect_cvc", "", "hard"),
        ("invalid_number", "", "hard"),
        ("card_not_supported", "", "hard"),
        ("authentication_required", "", "hard"),
        ("invalid_vpa", "", "hard"),
        ("stolen_card", "", "fraud"),
        ("lost_card", "", "fraud"),
        ("fraudulent", "", "fraud"),
        ("pickup_card", "", "fraud"),
        ("mystery_code", "no idea", "unknown"),
        ("STOLEN_CARD", "", "fraud"),
        ("Expired card", "", "hard"),
        ("", "insufficient funds in account", "soft"),
        ("lost-card", "", "fraud"),
    ],
)
def test_classify_failure(code: str, reason: str, expected: str) -> None:
    assert classify_failure(code, reason) == expected


def test_fraud_wins_over_other_tokens() -> None:
    assert classify_failure("stolen_card", "insufficient_funds") == "fraud"


def test_soft_first_attempt_retries_in_one_hour() -> None:
    event = make_event(attempt_number=1, failure_code="insufficient_funds")
    customer = make_customer()
    result = PolicyEngine().plan(event, customer, now=NOW)
    assert result.status == "recovering"
    assert result.failure_class == "soft"
    assert result.retryable is True
    assert result.next_action.kind == "retry"
    assert result.next_action.stage == "soft"
    assert result.next_action.delay_hours == 1.0
    assert result.next_action.scheduled_at == NOW + timedelta(hours=1)
    assert result.notify is not None
    assert result.notify.kind == "notify"
    assert result.notify.channel == "email"
    assert result.notify.stage == "soft"
    assert "retry in 1.0h" in result.rationale
    assert len(result.retry_schedule) == 3


def test_second_attempt_is_firm_at_24h() -> None:
    event = make_event(attempt_number=2, failure_code="do_not_honor")
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.next_action.kind == "retry"
    assert result.next_action.stage == "firm"
    assert result.next_action.delay_hours == 24.0
    assert result.next_action.scheduled_at == NOW + timedelta(hours=24)
    assert result.notify is not None and result.notify.stage == "firm"


def test_third_attempt_is_final_at_72h() -> None:
    event = make_event(attempt_number=3, failure_code="processing_error")
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.next_action.kind == "retry"
    assert result.next_action.stage == "final"
    assert result.next_action.delay_hours == 72.0
    assert result.notify is not None and result.notify.stage == "final"


def test_fourth_attempt_closes() -> None:
    event = make_event(attempt_number=4, failure_code="insufficient_funds")
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.status == "exhausted"
    assert result.next_action.kind == "close"
    assert result.retryable is False
    assert result.notify is not None
    assert result.notify.stage == "final"
    assert result.retry_schedule == []


def test_stolen_card_escalates_without_customer_notify() -> None:
    event = make_event(failure_code="stolen_card", attempt_number=1)
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.status == "escalate"
    assert result.next_action.kind == "escalate"
    assert result.next_action.channel == "internal"
    assert result.notify is None
    assert result.retryable is False
    assert "do not email" in result.rationale


def test_lost_card_escalates() -> None:
    event = make_event(failure_code="lost_card")
    action = PolicyEngine().next_action(event, make_customer(), now=NOW)
    assert action.kind == "escalate"


def test_expired_card_notifies_and_does_not_retry() -> None:
    event = make_event(failure_code="expired_card", attempt_number=1)
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.retryable is False
    assert result.next_action.kind == "notify"
    assert result.next_action.stage == "soft"
    assert result.retry_schedule == []
    assert "do not retry the same method" in result.rationale


def test_authentication_required_is_hard() -> None:
    event = make_event(failure_code="authentication_required")
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.failure_class == "hard"
    assert result.next_action.kind == "notify"
    assert result.retryable is False


def test_incorrect_cvc_is_hard() -> None:
    event = make_event(failure_code="incorrect_cvc")
    result = plan(event, make_customer(), now=NOW)
    assert result.next_action.kind == "notify"
    assert result.failure_class == "hard"


def test_unknown_code_is_treated_as_retryable() -> None:
    event = make_event(failure_code="weird_issuer_blip")
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.failure_class == "unknown"
    assert result.retryable is True
    assert result.next_action.kind == "retry"
    assert "treating as retryable" in result.rationale


def test_custom_retry_schedule() -> None:
    config = PolicyConfig(retry_schedule_hours=(0.5, 2.0), max_attempts=3, stages=("soft", "firm"))
    event = make_event(attempt_number=1)
    result = PolicyEngine(config).plan(event, make_customer(), now=NOW)
    assert result.next_action.delay_hours == 0.5
    assert result.next_action.scheduled_at == NOW + timedelta(minutes=30)
    assert result.max_attempts == 3
    second = PolicyEngine(config).plan(make_event(attempt_number=2), make_customer(), now=NOW)
    assert second.next_action.delay_hours == 2.0
    assert second.next_action.stage == "firm"


def test_empty_retry_schedule_notifies_only() -> None:
    config = PolicyConfig(retry_schedule_hours=())
    event = make_event(failure_code="insufficient_funds")
    result = PolicyEngine(config).plan(event, make_customer(), now=NOW)
    assert result.retryable is False
    assert result.next_action.kind == "notify"
    assert "retry schedule is empty" in result.rationale


def test_max_attempts_one_closes_on_first_failure() -> None:
    config = PolicyConfig(max_attempts=1)
    event = make_event(attempt_number=1)
    result = PolicyEngine(config).plan(event, make_customer(), now=NOW)
    assert result.status == "exhausted"
    assert result.next_action.kind == "close"


def test_vip_flag_gets_an_extra_attempt() -> None:
    event = make_event(attempt_number=4, failure_code="insufficient_funds")
    regular = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert regular.status == "exhausted"
    vip = PolicyEngine().plan(event, make_customer(risk_flags=["vip"]), now=NOW)
    assert vip.status == "recovering"
    assert vip.max_attempts == 5
    assert vip.next_action.kind == "retry"
    assert "vip extra attempt" in vip.rationale


def test_high_ltv_counts_as_vip() -> None:
    event = make_event(amount=1000, attempt_number=4)
    customer = make_customer(ltv=10_000, risk_flags=[])
    assert is_vip(customer, event, PolicyConfig()) is True
    result = PolicyEngine().plan(event, customer, now=NOW)
    assert result.status == "recovering"
    assert result.max_attempts == 5


def test_low_ltv_is_not_vip() -> None:
    event = make_event(amount=1000, attempt_number=4)
    customer = make_customer(ltv=5000, risk_flags=[])
    assert is_vip(customer, event, PolicyConfig()) is False
    result = PolicyEngine().plan(event, customer, now=NOW)
    assert result.status == "exhausted"


def test_vip_extra_attempt_can_be_disabled() -> None:
    config = PolicyConfig(extra_vip_attempt=False)
    event = make_event(attempt_number=4)
    result = PolicyEngine(config).plan(event, make_customer(risk_flags=["vip"]), now=NOW)
    assert result.status == "exhausted"
    assert result.max_attempts == 4


def test_sms_preferred_channel() -> None:
    event = make_event()
    customer = make_customer(preferred_channel="sms")
    result = PolicyEngine().plan(event, customer, now=NOW)
    assert result.notify is not None
    assert result.notify.channel == "sms"


def test_naive_now_is_treated_as_utc() -> None:
    naive = datetime(2026, 8, 21, 12, 0, 0)
    result = PolicyEngine().plan(make_event(), make_customer(), now=naive)
    assert result.next_action.scheduled_at.tzinfo is not None
    assert result.next_action.scheduled_at == datetime(2026, 8, 21, 13, 0, 0, tzinfo=timezone.utc)


def test_attempt_number_zero_uses_history() -> None:
    event = make_event(attempt_number=0)
    history = make_history("retry", "retry")
    assert resolve_attempt_number(event, history) == 3
    result = PolicyEngine().plan(event, make_customer(), history, now=NOW)
    assert result.attempt_index == 3
    assert result.next_action.stage == "final"


def test_module_level_next_action() -> None:
    action = next_action(make_event(), make_customer(), now=NOW)
    assert action.kind == "retry"
    assert action.delay_hours == 1.0


def test_one_off_payment_still_retries_on_soft_decline() -> None:
    event = make_event(is_subscription=False, subscription_id=None)
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.next_action.kind == "retry"


def test_stage_and_delay_helpers() -> None:
    config = PolicyConfig()
    assert stage_for_attempt(1, config) == "soft"
    assert stage_for_attempt(2, config) == "firm"
    assert stage_for_attempt(3, config) == "final"
    assert stage_for_attempt(9, config) == "final"
    assert delay_hours_for_attempt(1, config) == 1.0
    assert delay_hours_for_attempt(2, config) == 24.0
    assert delay_hours_for_attempt(3, config) == 72.0
    assert delay_hours_for_attempt(9, config) == 72.0
    empty = PolicyConfig(retry_schedule_hours=())
    assert delay_hours_for_attempt(1, empty) is None


def test_remaining_retry_schedule_is_display_only_and_ordered() -> None:
    result = PolicyEngine().plan(make_event(attempt_number=1), make_customer(), now=NOW)
    times = [step.scheduled_at for step in result.retry_schedule]
    assert times == sorted(times)
    assert times[0] == NOW + timedelta(hours=1)
    assert times[1] == NOW + timedelta(hours=1 + 24)
    assert times[2] == NOW + timedelta(hours=1 + 24 + 72)


def test_plan_does_not_mutate_history() -> None:
    history = make_history("notify")
    snapshot = list(history)
    PolicyEngine().plan(make_event(), make_customer(), history, now=NOW)
    assert history == snapshot


def test_hard_decline_on_later_attempt_keeps_matching_stage() -> None:
    event = make_event(failure_code="expired_card", attempt_number=2)
    result = PolicyEngine().plan(event, make_customer(), now=NOW)
    assert result.next_action.stage == "firm"
    assert result.next_action.kind == "notify"
