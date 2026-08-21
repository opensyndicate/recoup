"""Domain objects for failed-payment recovery.

v0 decides a plan and drafts a message. It never charges a card, never
captures a payment, and never sends email or SMS.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from typing import Any

ZERO_DECIMAL = frozenset({"BIF", "CLP", "DJF", "GNF", "JPY", "KMF", "KRW", "MGA", "PYG", "RWF", "UGX", "VND", "VUV", "XAF", "XOF", "XPF"})


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_dt(value: Any, *, default: datetime | None = None) -> datetime:
    """Parse an ISO timestamp. Naive values are treated as UTC."""
    if value is None:
        return default if default is not None else utcnow()
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def format_money(amount: int, currency: str) -> str:
    """Format a minor-unit amount (paise, cents) for display."""
    code = (currency or "USD").upper()
    if code in ZERO_DECIMAL:
        return f"{code} {int(amount)}"
    return f"{code} {int(amount) / 100:.2f}"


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
    text = str(value).strip()
    return text or None


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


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
        payload = dict(data)
        occurred = parse_dt(payload.pop("occurred_at", None))
        amount = int(payload.pop("amount"))
        attempt = int(payload.pop("attempt_number", 1) or 1)
        is_sub = payload.pop("is_subscription", None)
        subscription_id = _opt_str(payload.get("subscription_id"))
        if is_sub is None:
            is_sub = bool(subscription_id)
        return cls(
            id=str(payload.pop("id")),
            amount=amount,
            currency=str(payload.pop("currency", "USD")),
            failure_code=str(payload.pop("failure_code", "generic_decline")),
            customer_id=str(payload.pop("customer_id")),
            occurred_at=occurred,
            gateway=str(payload.pop("gateway", "simulated")),
            status=str(payload.pop("status", "failed")),
            failure_reason=str(payload.pop("failure_reason", "") or ""),
            payment_method=str(payload.pop("payment_method", "card") or "card"),
            subscription_id=subscription_id,
            invoice_id=_opt_str(payload.pop("invoice_id", None)),
            attempt_number=max(attempt, 0),
            is_subscription=bool(is_sub),
            metadata=dict(payload.pop("metadata", {}) or {}),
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
        payload = dict(data)
        last_success = payload.pop("last_success_at", None)
        flags = payload.pop("risk_flags", []) or []
        if isinstance(flags, str):
            flags = [flags]
        channel = str(payload.pop("preferred_channel", "email") or "email").lower()
        if channel not in {"email", "sms"}:
            channel = "email"
        return cls(
            id=str(payload.pop("id")),
            name=str(payload.pop("name", "") or "there"),
            email=str(payload.pop("email", "") or ""),
            phone=_opt_str(payload.pop("phone", None)),
            timezone=_opt_str(payload.pop("timezone", None)),
            locale=_opt_str(payload.pop("locale", None)),
            plan_name=_opt_str(payload.pop("plan_name", None)),
            plan_amount=_opt_int(payload.pop("plan_amount", None)),
            tenure_months=_opt_int(payload.pop("tenure_months", None)),
            ltv=_opt_int(payload.pop("ltv", None)),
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
        return cls(
            at=parse_dt(data.get("at")),
            kind=str(data.get("kind", "notify")),
            stage=str(data.get("stage", "soft") or "soft"),
            result=str(data.get("result", "planned") or "planned"),
            note=str(data.get("note", "") or ""),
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
        return cls(
            kind=str(data["kind"]),
            stage=str(data.get("stage", "soft")),
            scheduled_at=parse_dt(data.get("scheduled_at")),
            channel=str(data.get("channel", "none") or "none"),
            reason=str(data.get("reason", "") or ""),
            delay_hours=float(data.get("delay_hours", 0) or 0),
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
        if "event" in data:
            event = PaymentEvent.from_dict(data["event"])
            customer_raw = data.get("customer")
            if not isinstance(customer_raw, dict):
                raise ValueError("customer object is required")
            customer = Customer.from_dict(customer_raw)
            history_raw = data.get("history") or []
        else:
            customer_raw = data.get("customer")
            if not isinstance(customer_raw, dict):
                raise ValueError("customer object is required")
            customer = Customer.from_dict(customer_raw)
            event_raw = {k: v for k, v in data.items() if k not in {"customer", "history"}}
            event = PaymentEvent.from_dict(event_raw)
            history_raw = data.get("history") or []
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
