"""Deterministic dunning and retry policy.

Given a failed payment and optional history, this module picks the next
action and when it should run. It does not call a network, a model, or a
payment gateway. It does not move money.

Retry schedule defaults (from the current failure): 1 hour, 24 hours, 72 hours.
Dunning stages: soft reminder, firm ask, final notice. After ``max_attempts``
failed charges, recovery stops.

Callers that need judgment (tone, VIP exceptions, odd cases) sit in
``agent.py``. This file stays pure so it can be unit-tested with no API key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from recoup.models import (
    Customer,
    PaymentEvent,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryPlan,
    as_aware,
)

# Display-only remaining retries. The engine is re-run on each new failure.
_MAX_DISPLAY_RETRIES = 64
_MAX_ATTEMPTS_CAP = 10_000
_MAX_DELAY_HOURS = 24.0 * 999999999

SOFT_CODES = frozenset(
    {
        "insufficient_funds",
        "insufficient_balance",
        "insufficient_funds_in_bank",
        "processing_error",
        "issuer_unavailable",
        "try_again_later",
        "do_not_honor",
        "generic_decline",
        "transaction_not_allowed",
        "reenter_transaction",
        "card_velocity_exceeded",
        "withdrawal_count_limit_exceeded",
        "temporarily_unavailable",
        "gateway_error",
        "bank_processing_error",
        "service_unavailable",
        "timeout",
    }
)

HARD_CODES = frozenset(
    {
        "expired_card",
        "invalid_expiry",
        "invalid_number",
        "incorrect_cvc",
        "incorrect_zip",
        "card_not_supported",
        "invalid_account",
        "invalid_card",
        "authentication_required",
        "payment_method_unactivated",
        "invalid_vpa",
        "no_such_customer",
        "card_declined_permanent",
        "incorrect_cvc_or_expiry",
        "invalid_expiry_year",
        "invalid_expiry_month",
    }
)

FRAUD_CODES = frozenset(
    {
        "stolen_card",
        "lost_card",
        "fraudulent",
        "pickup_card",
        "restricted_card",
        "security_violation",
        "pickup_card_special",
        "fraud",
        "lost_or_stolen",
    }
)

PHRASES = {
    "stolen card": "stolen_card",
    "lost card": "lost_card",
    "insufficient funds": "insufficient_funds",
    "do not honor": "do_not_honor",
    "expired card": "expired_card",
    "authentication required": "authentication_required",
    "invalid vpa": "invalid_vpa",
    "processing error": "processing_error",
    "try again later": "try_again_later",
}


@dataclass(frozen=True)
class PolicyConfig:
    """Knobs for the retry clock and dunning copy stage.

    ``max_attempts`` is the number of failed charges after which recovery
    stops. With the default of 4 and schedule (1h, 24h, 72h):

    * attempt 1 -> soft, retry in 1h
    * attempt 2 -> firm, retry in 24h
    * attempt 3 -> final, retry in 72h
    * attempt 4 -> close, no further retry
    """

    retry_schedule_hours: tuple[float, ...] = (1.0, 24.0, 72.0)
    max_attempts: int = 4
    stages: tuple[str, ...] = ("soft", "firm", "final")
    vip_ltv_multiple: float = 10.0
    extra_vip_attempt: bool = True
    sender_name: str = "Billing"

    def __post_init__(self) -> None:
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise ValueError("max_attempts must be an int")
        if self.max_attempts < 0:
            raise ValueError("max_attempts must be >= 0")
        if self.max_attempts > _MAX_ATTEMPTS_CAP:
            raise ValueError(f"max_attempts must be <= {_MAX_ATTEMPTS_CAP}")
        raw_hours = self.retry_schedule_hours
        if raw_hours is None:
            raw_hours = ()
        if isinstance(raw_hours, (str, bytes)) or not isinstance(raw_hours, (list, tuple)):
            raise ValueError("retry_schedule_hours must be a sequence of numbers")
        cleaned: list[float] = []
        for item in raw_hours:
            try:
                value = float(item)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"retry delay is not a number: {item!r}") from exc
            if not math.isfinite(value):
                raise ValueError("retry delay must be a finite number of hours")
            if value < 0:
                raise ValueError("retry delay hours must be >= 0")
            if value > _MAX_DELAY_HOURS:
                raise ValueError("retry delay hours is too large")
            cleaned.append(value)
        object.__setattr__(self, "retry_schedule_hours", tuple(cleaned))
        if isinstance(self.stages, str) or not isinstance(self.stages, (list, tuple)):
            raise ValueError("stages must be a sequence of strings")
        try:
            multiple = float(self.vip_ltv_multiple)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"vip_ltv_multiple is not a number: {self.vip_ltv_multiple!r}") from exc
        if not math.isfinite(multiple) or multiple < 0:
            raise ValueError("vip_ltv_multiple must be a finite number >= 0")
        object.__setattr__(self, "vip_ltv_multiple", multiple)


def _norm(value: str | None) -> str:
    if value is None:
        return ""
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def classify_failure(code: str | None, reason: str | None = None) -> str:
    """Map a gateway failure code or reason to soft, hard, fraud, or unknown.

    * soft: retry the same method on the schedule (insufficient funds, issuer blip).
    * hard: do not retry the same method; ask the customer to update it.
    * fraud: escalate. Do not retry. Do not email the customer.
    * unknown: treated as soft by the planner, labelled as unknown in the rationale.
    """
    tokens: set[str] = set()
    for raw in (code, reason):
        n = _norm(raw)
        if n:
            tokens.add(n)
    blob = f"{code or ''} {reason or ''}".lower()
    for phrase, canon in PHRASES.items():
        if phrase in blob:
            tokens.add(canon)
    if tokens & FRAUD_CODES:
        return "fraud"
    if tokens & HARD_CODES:
        return "hard"
    if tokens & SOFT_CODES:
        return "soft"
    return "unknown"


def resolve_attempt_number(event: PaymentEvent, history: list[RecoveryAttempt] | None) -> int:
    """Prefer ``event.attempt_number``. If it is missing or 0, count prior retries."""
    if event.attempt_number and event.attempt_number > 0:
        return event.attempt_number
    prior = 0
    for item in history or []:
        if item.kind == "retry":
            prior += 1
    return prior + 1


def is_vip(customer: Customer, event: PaymentEvent, config: PolicyConfig) -> bool:
    if customer.is_vip:
        return True
    if customer.ltv is None or event.amount <= 0:
        return False
    return customer.ltv >= config.vip_ltv_multiple * event.amount


def stage_for_attempt(attempt: int, config: PolicyConfig) -> str:
    stages = config.stages or ("soft",)
    index = max(attempt, 1) - 1
    if index >= len(stages):
        return stages[-1]
    return stages[index]


def delay_hours_for_attempt(attempt: int, config: PolicyConfig) -> float | None:
    schedule = config.retry_schedule_hours
    if not schedule:
        return None
    index = max(attempt, 1) - 1
    if index >= len(schedule):
        return schedule[-1]
    return float(schedule[index])


def _aware(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if not isinstance(now, datetime):
        raise TypeError("now must be a datetime")
    return as_aware(now)


def _add_hours(when: datetime, hours: float) -> datetime:
    try:
        return when + timedelta(hours=hours)
    except OverflowError as exc:
        raise ValueError("retry time is outside the datetime range") from exc


def _action(
    *,
    kind: str,
    stage: str,
    when: datetime,
    channel: str,
    reason: str,
    delay_hours: float = 0.0,
) -> RecoveryAction:
    return RecoveryAction(
        kind=kind,
        stage=stage,
        scheduled_at=when,
        channel=channel,
        reason=reason,
        delay_hours=delay_hours,
    )


def _notify_channel(customer: Customer) -> str:
    return "sms" if customer.preferred_channel == "sms" else "email"


class PolicyEngine:
    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def next_action(
        self,
        event: PaymentEvent,
        customer: Customer,
        history: list[RecoveryAttempt] | None = None,
        *,
        now: datetime | None = None,
    ) -> RecoveryAction:
        return self.plan(event, customer, history, now=now).next_action

    def plan(
        self,
        event: PaymentEvent,
        customer: Customer,
        history: list[RecoveryAttempt] | None = None,
        *,
        now: datetime | None = None,
    ) -> RecoveryPlan:
        """Return the next recovery step and the remaining retry clock."""
        if not isinstance(event, PaymentEvent):
            raise TypeError("event must be a PaymentEvent")
        if not isinstance(customer, Customer):
            raise TypeError("customer must be a Customer")
        now = _aware(now)
        config = self.config
        if history is None:
            history = []
        elif not isinstance(history, (list, tuple)):
            raise TypeError("history must be a list of RecoveryAttempt")
        else:
            history = list(history)
        for item in history:
            if not isinstance(item, RecoveryAttempt):
                raise TypeError("history items must be RecoveryAttempt")
        attempt = resolve_attempt_number(event, history)
        failure_class = classify_failure(event.failure_code, event.failure_reason)
        vip = is_vip(customer, event, config)
        max_attempts = config.max_attempts
        if vip and config.extra_vip_attempt:
            max_attempts = config.max_attempts + 1
        stage = stage_for_attempt(attempt, config)
        channel = _notify_channel(customer)
        remaining: list[RecoveryAction] = []

        if failure_class == "fraud":
            action = _action(
                kind="escalate",
                stage="none",
                when=now,
                channel="internal",
                reason="fraud or lost/stolen signal; do not retry and do not email",
            )
            return RecoveryPlan(
                event_id=event.id,
                customer_id=customer.id,
                status="escalate",
                next_action=action,
                notify=None,
                retry_schedule=[],
                attempt_index=attempt,
                max_attempts=max_attempts,
                retryable=False,
                failure_class=failure_class,
                rationale=(
                    f"fraud signal ({event.failure_code or event.failure_reason or 'unspecified'}); "
                    "escalate, do not retry, do not email the customer"
                ),
            )

        if attempt >= max_attempts:
            notify = _action(
                kind="notify",
                stage="final",
                when=now,
                channel=channel,
                reason="attempts exhausted; send a final notice that access will pause",
            )
            action = _action(
                kind="close",
                stage="final",
                when=now,
                channel="none",
                reason="max attempts reached; stop automatic recovery",
            )
            return RecoveryPlan(
                event_id=event.id,
                customer_id=customer.id,
                status="exhausted",
                next_action=action,
                notify=notify,
                retry_schedule=[],
                attempt_index=attempt,
                max_attempts=max_attempts,
                retryable=False,
                failure_class=failure_class,
                rationale=(
                    f"{failure_class} decline ({event.failure_code}) on attempt "
                    f"{attempt} of {max_attempts}; stop recovery and send a final notice"
                ),
            )

        retryable = failure_class in {"soft", "unknown"}
        delay = delay_hours_for_attempt(attempt, config) if retryable else None
        if retryable and delay is None:
            retryable = False

        if retryable and delay is not None:
            retry_at = _add_hours(now, delay)
            retry = _action(
                kind="retry",
                stage=stage,
                when=retry_at,
                channel="none",
                reason=f"retryable {failure_class} decline; next gateway attempt in {delay}h",
                delay_hours=delay,
            )
            remaining.append(retry)
            # Remaining later retries, for display only. They assume later
            # attempts also fail. The engine is re-run on each new failure.
            cursor = attempt + 1
            t = retry_at
            while cursor < max_attempts and len(remaining) < _MAX_DISPLAY_RETRIES:
                later = delay_hours_for_attempt(cursor, config)
                if later is None:
                    break
                try:
                    t = _add_hours(t, later)
                except ValueError:
                    break
                remaining.append(
                    _action(
                        kind="retry",
                        stage=stage_for_attempt(cursor, config),
                        when=t,
                        channel="none",
                        reason=f"if attempt {cursor} fails, retry again in {later}h",
                        delay_hours=later,
                    )
                )
                cursor += 1
            notify = _action(
                kind="notify",
                stage=stage,
                when=now,
                channel=channel,
                reason=f"{stage} dunning notice for a retryable failure",
            )
            unknown_note = ""
            if failure_class == "unknown":
                unknown_note = "unknown failure, treating as retryable; "
            rationale = (
                f"{unknown_note}{failure_class} decline ({event.failure_code}) on attempt "
                f"{attempt} of {max_attempts}; retry in {delay}h and send a {stage} {channel}"
            )
            if vip:
                rationale += " (vip extra attempt in force)"
            return RecoveryPlan(
                event_id=event.id,
                customer_id=customer.id,
                status="recovering",
                next_action=retry,
                notify=notify,
                retry_schedule=remaining,
                attempt_index=attempt,
                max_attempts=max_attempts,
                retryable=True,
                failure_class=failure_class,
                rationale=rationale,
            )

        # Hard decline, or retryable with an empty schedule: notify only.
        notify = _action(
            kind="notify",
            stage=stage,
            when=now,
            channel=channel,
            reason="customer must update the payment method; same-method retry will not work",
        )
        if failure_class == "hard":
            rationale = (
                f"hard decline ({event.failure_code}) on attempt {attempt} of {max_attempts}; "
                f"do not retry the same method, send a {stage} {channel} asking to update it"
            )
        else:
            rationale = (
                f"{failure_class} decline ({event.failure_code}) on attempt {attempt} of {max_attempts}; "
                f"retry schedule is empty, send a {stage} {channel} only"
            )
        return RecoveryPlan(
            event_id=event.id,
            customer_id=customer.id,
            status="recovering",
            next_action=notify,
            notify=notify,
            retry_schedule=[],
            attempt_index=attempt,
            max_attempts=max_attempts,
            retryable=False,
            failure_class=failure_class,
            rationale=rationale,
        )


def plan(
    event: PaymentEvent,
    customer: Customer,
    history: list[RecoveryAttempt] | None = None,
    *,
    now: datetime | None = None,
    config: PolicyConfig | None = None,
) -> RecoveryPlan:
    """Module-level helper around :class:`PolicyEngine`."""
    return PolicyEngine(config).plan(event, customer, history, now=now)


def next_action(
    event: PaymentEvent,
    customer: Customer,
    history: list[RecoveryAttempt] | None = None,
    *,
    now: datetime | None = None,
    config: PolicyConfig | None = None,
) -> RecoveryAction:
    return PolicyEngine(config).next_action(event, customer, history, now=now)
