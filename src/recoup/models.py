"""Domain objects for failed-payment recovery.

v0 decides a plan and drafts a message. It never charges a card, never
captures a payment, and never sends email or SMS.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any

ZERO_DECIMAL = frozenset({"BIF", "CLP", "DJF", "GNF", "JPY", "KMF", "KRW", "MGA", "PYG", "RWF", "UGX", "VND", "VUV", "XAF", "XOF", "XPF"})


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_aware(value: datetime) -> datetime:
    """Treat naive datetimes as UTC. Does not convert between zones."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _require_mapping(value: Any, *, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be an object")
    return value


def _require_field(payload: dict[str, Any], key: str) -> Any:
    if key not in payload:
        raise ValueError(f"missing required field: {key}")
    return payload.pop(key)


def as_int(value: Any, *, field: str, default: int | None = None) -> int:
    """Coerce a JSON value to int. Empty uses default, or raises if none."""
    if value is None or value == "":
        if default is None:
            raise ValueError(f"{field} is required")
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer, got {value!r}") from exc


def parse_dt(value: Any, *, default: datetime | None = None) -> datetime:
    """Parse an ISO timestamp or Unix seconds. Naive values are treated as UTC."""
    if value is None:
        return default if default is not None else utcnow()
    if isinstance(value, datetime):
        return as_aware(value)
    if isinstance(value, bool):
        raise ValueError(f"could not parse timestamp: {value!r}")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"could not parse timestamp: {value!r}")
        try:
            return datetime.fromtimestamp(int(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"could not parse timestamp: {value!r}") from exc
    text = str(value).strip().replace("Z", "+00:00")
    if not text:
        raise ValueError("could not parse timestamp: empty string")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"could not parse timestamp: {value!r}") from exc
    return as_aware(parsed)


def format_money(amount: int, currency: str) -> str:
    """Format a minor-unit amount (paise, cents) for display."""
    minor = as_int(amount, field="amount")
    if currency is None or currency == "":
        code = "USD"
    elif isinstance(currency, str):
        code = currency.upper()
    else:
        raise ValueError(f"currency must be a string, got {type(currency).__name__}")
    if code in ZERO_DECIMAL:
        return f"{code} {minor}"
    return f"{code} {minor / 100:.2f}"


def to_dict(obj: Any) -> Any:
    """JSON-friendly dict, including ISO timestamps."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_dict(v) for k, v in asdict(obj).items()}
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple)):
        raise ValueError(f"expected a string, got {type(value).__name__}")
    text = str(value).strip()
    return text or None


def _opt_int(value: Any, *, field: str) -> int | None:
    if value is None or value == "":
        return None
    return as_int(value, field=field)


def ref_id(value: Any) -> str | None:
    """Id from a string or an expanded {id: ...} object."""
    if value is None or value == "":
        return None
    if isinstance(value, dict):
        value = value.get("id")
        if value is None or value == "":
            return None
    if isinstance(value, (list, tuple)):
        raise ValueError("expected an id string or object")
    return str(value)


@dataclass
class PaymentEvent:
    """A single failed charge or failed subscription renewal."""

    id: str
    amount: int
    currency: str
    failure_code: str
    customer_id: str
    occurred_at: datetime
    gateway: str = "simulated"
    status: str = "failed"
    failure_reason: str = ""
    payment_method: str = "card"
    subscription_id: str | None = None
    invoice_id: str | None = None
    attempt_number: int = 1
    is_subscription: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaymentEvent:
        payload = dict(_require_mapping(data, what="payment event"))
        occurred = parse_dt(payload.pop("occurred_at", None))
        amount = as_int(_require_field(payload, "amount"), field="amount")
        attempt = as_int(payload.pop("attempt_number", 1), field="attempt_number", default=1)
        is_sub = payload.pop("is_subscription", None)
        subscription_id = _opt_str(payload.get("subscription_id"))
        if is_sub is None:
            is_sub = bool(subscription_id)
        meta = payload.pop("metadata", {}) or {}
        if not isinstance(meta, dict):
            raise ValueError("metadata must be an object")
        return cls(
            id=str(_require_field(payload, "id")),
            amount=amount,
            currency=str(payload.pop("currency", "USD") or "USD"),
            failure_code=str(payload.pop("failure_code", "generic_decline") or "generic_decline"),
            customer_id=str(_require_field(payload, "customer_id")),
            occurred_at=occurred,
            gateway=str(payload.pop("gateway", "simulated") or "simulated"),
            status=str(payload.pop("status", "failed") or "failed"),
            failure_reason=str(payload.pop("failure_reason", "") or ""),
            payment_method=str(payload.pop("payment_method", "card") or "card"),
            subscription_id=subscription_id,
            invoice_id=_opt_str(payload.pop("invoice_id", None)),
            attempt_number=max(attempt, 0),
            is_subscription=bool(is_sub),
            metadata=dict(meta),
        )


@dataclass
class Customer:
    id: str
    name: str
    email: str
    phone: str | None = None
    timezone: str | None = None
    locale: str | None = None
    plan_name: str | None = None
    plan_amount: int | None = None
    tenure_months: int | None = None
    ltv: int | None = None
    preferred_channel: str = "email"
    risk_flags: list[str] = field(default_factory=list)
    last_success_at: datetime | None = None
    country: str | None = None

    @property
    def is_vip(self) -> bool:
        flags = {str(f).strip().lower() for f in self.risk_flags}
        return "vip" in flags

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Customer:
        payload = dict(_require_mapping(data, what="customer"))
        last_success = payload.pop("last_success_at", None)
        flags = payload.pop("risk_flags", []) or []
        if isinstance(flags, str):
            flags = [flags]
        elif not isinstance(flags, (list, tuple)):
            raise ValueError("risk_flags must be a list or a string")
        channel = str(payload.pop("preferred_channel", "email") or "email").lower()
        if channel not in {"email", "sms"}:
            channel = "email"
        return cls(
            id=str(_require_field(payload, "id")),
            name=str(payload.pop("name", "") or "there"),
            email=str(payload.pop("email", "") or ""),
            phone=_opt_str(payload.pop("phone", None)),
            timezone=_opt_str(payload.pop("timezone", None)),
            locale=_opt_str(payload.pop("locale", None)),
            plan_name=_opt_str(payload.pop("plan_name", None)),
            plan_amount=_opt_int(payload.pop("plan_amount", None), field="plan_amount"),
            tenure_months=_opt_int(payload.pop("tenure_months", None), field="tenure_months"),
            ltv=_opt_int(payload.pop("ltv", None), field="ltv"),
            preferred_channel=channel,
            risk_flags=[str(f) for f in flags],
            last_success_at=parse_dt(last_success) if last_success else None,
            country=_opt_str(payload.pop("country", None)),
        )


@dataclass
class RecoveryAttempt:
    """A previous recovery step already taken (or planned) for this payment."""

    at: datetime
    kind: str
    stage: str = "soft"
    result: str = "planned"
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecoveryAttempt:
        payload = _require_mapping(data, what="history entry")
        return cls(
            at=parse_dt(payload.get("at")),
            kind=str(payload.get("kind", "notify") or "notify"),
            stage=str(payload.get("stage", "soft") or "soft"),
            result=str(payload.get("result", "planned") or "planned"),
            note=str(payload.get("note", "") or ""),
        )


@dataclass
class RecoveryAction:
    """One step the operator (or their integration) may take next."""

    kind: str
    stage: str
    scheduled_at: datetime
    channel: str
    reason: str
    delay_hours: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecoveryAction:
        payload = _require_mapping(data, what="recovery action")
        kind = payload.get("kind")
        if kind is None or kind == "":
            raise ValueError("missing required field: kind")
        raw_delay = payload.get("delay_hours", 0)
        if raw_delay is None or raw_delay == "":
            delay_hours = 0.0
        else:
            try:
                delay_hours = float(raw_delay)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"delay_hours must be a number, got {raw_delay!r}") from exc
        if not math.isfinite(delay_hours):
            raise ValueError("delay_hours must be a finite number")
        return cls(
            kind=str(kind),
            stage=str(payload.get("stage", "soft") or "soft"),
            scheduled_at=parse_dt(payload.get("scheduled_at")),
            channel=str(payload.get("channel", "none") or "none"),
            reason=str(payload.get("reason", "") or ""),
            delay_hours=delay_hours,
        )


@dataclass
class RecoveryPlan:
    event_id: str
    customer_id: str
    status: str
    next_action: RecoveryAction
    notify: RecoveryAction | None
    retry_schedule: list[RecoveryAction]
    attempt_index: int
    max_attempts: int
    retryable: bool
    failure_class: str
    rationale: str
    overridden: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class Message:
    """A drafted notice. v0 does not send it."""

    channel: str
    to: str
    subject: str
    body: str
    tone: str
    source: str
    event_id: str
    drafted_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class FailedPayment:
    """One failed charge plus the customer and any prior recovery steps."""

    event: PaymentEvent
    customer: Customer
    history: list[RecoveryAttempt] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FailedPayment:
        payload = _require_mapping(data, what="failed payment")
        if "event" in payload:
            event = PaymentEvent.from_dict(payload["event"])
            customer_raw = payload.get("customer")
            if not isinstance(customer_raw, dict):
                raise ValueError("customer object is required")
            customer = Customer.from_dict(customer_raw)
            history_raw = payload.get("history") or []
        else:
            customer_raw = payload.get("customer")
            if not isinstance(customer_raw, dict):
                raise ValueError("customer object is required")
            customer = Customer.from_dict(customer_raw)
            event_raw = {k: v for k, v in payload.items() if k not in {"customer", "history"}}
            event = PaymentEvent.from_dict(event_raw)
            history_raw = payload.get("history") or []
        if not isinstance(history_raw, list):
            raise ValueError("history must be a list")
        history = [RecoveryAttempt.from_dict(item) for item in history_raw]
        if not event.customer_id:
            event.customer_id = customer.id
        return cls(event=event, customer=customer, history=history)


@dataclass
class RecoveryResult:
    plan: RecoveryPlan
    message: Message
    used_model: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "message": self.message.to_dict(),
            "used_model": self.used_model,
        }
