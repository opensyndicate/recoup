"""Customer and internal copy for each dunning stage.

These templates are the no-key path. The model layer may replace the body
when an API key is set. Nothing here is sent.
"""

from __future__ import annotations

from datetime import datetime, timezone

from recoup.models import Customer, Message, PaymentEvent, RecoveryPlan, as_aware, format_money


def _when(value: datetime) -> str:
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime")
    return as_aware(value).strftime("%Y-%m-%d %H:%M UTC")


def _plan_label(customer: Customer) -> str:
    return customer.plan_name or "subscription"


def _reason(event: PaymentEvent) -> str:
    text = (event.failure_reason or event.failure_code or "the payment failed").strip()
    return text.replace("_", " ")


def _recipient(customer: Customer, channel: str) -> str:
    if channel == "sms":
        return customer.phone or customer.email or customer.id
    if channel == "internal":
        return "ops"
    return customer.email or customer.id


def _soft_email(event: PaymentEvent, customer: Customer, plan: RecoveryPlan, sender: str) -> tuple[str, str]:
    amount = format_money(event.amount, event.currency)
    retry_at = _when(plan.next_action.scheduled_at) if plan.retryable else None
    product = _plan_label(customer)
    if plan.retryable and retry_at:
        body = (
            f"Hi {customer.name},\n\n"
            f"We tried to collect {amount} for {product} on {_when(event.occurred_at)}, "
            f"and the payment did not go through ({_reason(event)}).\n\n"
            f"We will try again around {retry_at}. You do not need to do anything if you "
            f"expect the funds to be available by then.\n\n"
            f"To use a different payment method, update it from your account.\n\n"
            f"Thanks,\n{sender}\n"
        )
    else:
        body = (
            f"Hi {customer.name},\n\n"
            f"We tried to collect {amount} for {product} on {_when(event.occurred_at)}, "
            f"and the payment did not go through ({_reason(event)}).\n\n"
            f"Please update your payment method from your account so we can keep "
            f"{product} active.\n\n"
            f"Thanks,\n{sender}\n"
        )
    return f"We could not collect your {product} payment", body


def _firm_email(event: PaymentEvent, customer: Customer, plan: RecoveryPlan, sender: str) -> tuple[str, str]:
    amount = format_money(event.amount, event.currency)
    product = _plan_label(customer)
    retry_line = ""
    if plan.retryable:
        retry_line = f" We will try again around {_when(plan.next_action.scheduled_at)}."
    body = (
        f"Hi {customer.name},\n\n"
        f"A further attempt to collect {amount} for {product} failed ({_reason(event)}).\n\n"
        f"Please update your payment method so we can keep your access active."
        f"{retry_line}\n\n"
        f"If you already updated it, you can ignore this note.\n\n"
        f"Thanks,\n{sender}\n"
    )
    return f"Action needed: {product} payment still unpaid", body


def _final_email(event: PaymentEvent, customer: Customer, plan: RecoveryPlan, sender: str) -> tuple[str, str]:
    amount = format_money(event.amount, event.currency)
    product = _plan_label(customer)
    if plan.status == "exhausted":
        body = (
            f"Hi {customer.name},\n\n"
            f"We have not been able to collect {amount} for {product} after several tries "
            f"({_reason(event)}). This is the last notice.\n\n"
            f"Your access to {product} will pause unless the payment method is updated. "
            f"If you still want the plan, update billing from your account.\n\n"
            f"Thanks,\n{sender}\n"
        )
        return f"Last notice: {product} access will pause", body
    retry_at = _when(plan.next_action.scheduled_at) if plan.retryable else "soon"
    body = (
        f"Hi {customer.name},\n\n"
        f"We still have not collected {amount} for {product} ({_reason(event)}). "
        f"This is the last automatic retry, planned around {retry_at}.\n\n"
        f"Update your payment method now if you want to stay on {product}. "
        f"If this retry fails, access will pause.\n\n"
        f"Thanks,\n{sender}\n"
    )
    return f"Last retry: {product} payment", body


def _soft_sms(event: PaymentEvent, customer: Customer, plan: RecoveryPlan) -> str:
    amount = format_money(event.amount, event.currency)
    product = _plan_label(customer)
    if plan.retryable:
        return (
            f"{product}: {amount} did not go through ({_reason(event)}). "
            f"We will retry around {_when(plan.next_action.scheduled_at)}."
        )
    return f"{product}: {amount} did not go through. Please update your payment method."


def _firm_sms(event: PaymentEvent, customer: Customer, plan: RecoveryPlan) -> str:
    amount = format_money(event.amount, event.currency)
    product = _plan_label(customer)
    return (
        f"{product}: {amount} still unpaid ({_reason(event)}). "
        f"Please update your payment method to keep access."
    )


def _final_sms(event: PaymentEvent, customer: Customer, plan: RecoveryPlan) -> str:
    amount = format_money(event.amount, event.currency)
    product = _plan_label(customer)
    return (
        f"Last notice: {product} {amount} still unpaid. "
        f"Update billing or access will pause."
    )


def _internal_note(event: PaymentEvent, customer: Customer, plan: RecoveryPlan) -> tuple[str, str]:
    amount = format_money(event.amount, event.currency)
    subject = f"Escalate {event.id}: {plan.failure_class}"
    body = (
        f"Internal note. Do not send to the customer.\n\n"
        f"Payment {event.id} ({amount}) for {customer.name} <{customer.email}> "
        f"classified as {plan.failure_class} ({event.failure_code}). "
        f"{plan.rationale}.\n\n"
        f"v0 does not retry, refund, or email on this path. A human should review."
    )
    return subject, body


def draft_message(
    event: PaymentEvent,
    customer: Customer,
    plan: RecoveryPlan,
    *,
    now: datetime | None = None,
    sender: str = "Billing",
    source: str = "template",
) -> Message:
    """Fill a template for the plan. Never sends."""
    drafted = now or datetime.now(timezone.utc)
    if drafted.tzinfo is None:
        drafted = drafted.replace(tzinfo=timezone.utc)

    if plan.next_action.kind == "escalate":
        subject, body = _internal_note(event, customer, plan)
        return Message(
            channel="internal",
            to="ops",
            subject=subject,
            body=body,
            tone="none",
            source=source,
            event_id=event.id,
            drafted_at=drafted,
        )

    notify = plan.notify or plan.next_action
    channel = notify.channel if notify.channel in {"email", "sms"} else customer.preferred_channel
    if channel not in {"email", "sms"}:
        channel = "email"
    stage = notify.stage if notify.stage in {"soft", "firm", "final"} else "soft"

    if channel == "sms":
        if stage == "firm":
            body = _firm_sms(event, customer, plan)
        elif stage == "final":
            body = _final_sms(event, customer, plan)
        else:
            body = _soft_sms(event, customer, plan)
        subject = ""
    else:
        if stage == "firm":
            subject, body = _firm_email(event, customer, plan, sender)
        elif stage == "final":
            subject, body = _final_email(event, customer, plan, sender)
        else:
            subject, body = _soft_email(event, customer, plan, sender)

    return Message(
        channel=channel,
        to=_recipient(customer, channel),
        subject=subject,
        body=body,
        tone=stage,
        source=source,
        event_id=event.id,
        drafted_at=drafted,
    )
