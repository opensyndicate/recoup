from __future__ import annotations

from recoup.policy import PolicyEngine
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event


def test_soft_email_names_amount_and_retry() -> None:
    event = make_event(attempt_number=1)
    customer = make_customer()
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert message.channel == "email"
    assert message.to == customer.email
    assert message.tone == "soft"
    assert message.source == "template"
    assert "Ada Lovelace" in message.body
    assert "INR 499.00" in message.body
    assert "Pro monthly" in message.body
    assert "2026-08-21 13:00 UTC" in message.body
    assert "We could not collect" in message.subject


def test_firm_email() -> None:
    event = make_event(attempt_number=2, failure_code="generic_decline")
    customer = make_customer()
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert message.tone == "firm"
    assert "Action needed" in message.subject
    assert "update your payment method" in message.body


def test_final_retry_email() -> None:
    event = make_event(attempt_number=3)
    plan = PolicyEngine().plan(event, make_customer(), now=NOW)
    message = draft_message(event, make_customer(), plan, now=NOW)
    assert message.tone == "final"
    assert "Last retry" in message.subject


def test_exhausted_final_notice() -> None:
    event = make_event(attempt_number=4)
    customer = make_customer()
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert message.tone == "final"
    assert "access will pause" in message.subject
    assert "last notice" in message.body.lower()


def test_escalate_is_internal_and_not_addressed_to_customer() -> None:
    event = make_event(failure_code="stolen_card")
    customer = make_customer()
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert message.channel == "internal"
    assert message.to == "ops"
    assert "Do not send to the customer" in message.body
    assert customer.email in message.body


def test_sms_channel() -> None:
    event = make_event()
    customer = make_customer(preferred_channel="sms", phone="+910000000001")
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert message.channel == "sms"
    assert message.to == "+910000000001"
    assert message.subject == ""
    assert "INR 499.00" in message.body


def test_hard_decline_asks_to_update_not_retry() -> None:
    event = make_event(failure_code="expired_card")
    customer = make_customer()
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    assert "update your payment method" in message.body
    assert "We will try again" not in message.body


def test_templates_never_claim_to_have_sent_or_charged() -> None:
    event = make_event()
    customer = make_customer()
    plan = PolicyEngine().plan(event, customer, now=NOW)
    message = draft_message(event, customer, plan, now=NOW)
    lower = (message.subject + message.body).lower()
    assert "we charged" not in lower
    assert "we have sent" not in lower
    assert "payment captured" not in lower
