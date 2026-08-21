"""Optional model layer on top of the deterministic policy engine.

The policy engine always runs. When ``ANTHROPIC_API_KEY`` is set, a short
tool-use loop can inspect the event, re-run the policy, and draft a message
for cases that need judgment (VIP tone, conflicting history, odd decline
codes). When the key is missing, the SDK is missing, the model refuses, or
the loop fails, Recoup falls back to the same templates the tests cover.

v0 never sends the drafted message and never moves money.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any

from recoup.models import (
    Customer,
    FailedPayment,
    Message,
    PaymentEvent,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryPlan,
    RecoveryResult,
    to_dict,
    utcnow,
)
from recoup.policy import PolicyConfig, PolicyEngine
from recoup.templates import draft_message

DEFAULT_MODEL = "claude-opus-5"
MAX_TOOL_STEPS = 8

SYSTEM = (
    "You recover failed payments and failed subscription renewals. "
    "You decide the next action and you draft a customer message. "
    "You never claim that a charge was made or that a message was sent. "
    "Always call run_policy before you decide. Override the policy only when "
    "the default is a poor fit: VIP customers, suspected fraud that the "
    "classifier missed, authentication_required, or conflicting history. "
    "Keep emails short, specific, and human. No marketing filler. "
    "Finish by calling submit_recovery."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_event",
        "description": "Return the failed payment as JSON, including amount, failure code, and attempt number.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_customer",
        "description": "Return the customer as JSON, including plan, LTV, channel, and risk flags.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "run_policy",
        "description": (
            "Run the deterministic dunning policy on the current event and history. "
            "Returns the recommended action, timing, stage, and rationale."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "submit_recovery",
        "description": (
            "Submit the chosen recovery action and the drafted customer (or internal) message. "
            "Call this once and then stop."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["retry", "notify", "escalate", "close"],
                },
                "stage": {
                    "type": "string",
                    "enum": ["soft", "firm", "final", "none"],
                },
                "delay_hours": {"type": "number"},
                "channel": {
                    "type": "string",
                    "enum": ["email", "sms", "internal", "none"],
                },
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "rationale": {"type": "string"},
                "override_policy": {"type": "boolean"},
            },
            "required": ["kind", "rationale"],
        },
    },
]


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _dumps(payload: Any) -> str:
    return json.dumps(to_dict(payload), default=str)


class RecoveryAgent:
    """Policy engine plus an optional Anthropic tool-use loop."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_MODEL,
        config: PolicyConfig | None = None,
        force_templates: bool = False,
        max_steps: int = MAX_TOOL_STEPS,
    ) -> None:
        if api_key is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        self.api_key = (api_key or "").strip()
        self.model = model
        self.engine = PolicyEngine(config)
        self.force_templates = force_templates
        self.max_steps = max_steps
        self.sender_name = (config.sender_name if config else PolicyConfig().sender_name)

    def _should_call_model(self) -> bool:
        return bool(self.api_key) and not self.force_templates

    def recover(
        self,
        event: PaymentEvent,
        customer: Customer,
        history: list[RecoveryAttempt] | None = None,
        *,
        now: datetime | None = None,
    ) -> RecoveryResult:
        """Plan recovery and draft a message. Never sends. Never charges."""
        now = now or utcnow()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        history = list(history or [])
        plan = self.engine.plan(event, customer, history, now=now)
        if not self._should_call_model():
            return RecoveryResult(
                plan=plan,
                message=draft_message(event, customer, plan, now=now, sender=self.sender_name),
                used_model=False,
            )
        try:
            override = self._run_loop(event, customer, history, plan, now)
        except Exception:
            override = None
        if override is None:
            return RecoveryResult(
                plan=plan,
                message=draft_message(event, customer, plan, now=now, sender=self.sender_name),
                used_model=False,
            )
        return override

    def recover_failed(self, item: FailedPayment, *, now: datetime | None = None) -> RecoveryResult:
        return self.recover(item.event, item.customer, item.history, now=now)

    def _user_prompt(self, event: PaymentEvent, customer: Customer) -> str:
        return (
            "Recover this failed payment. Use get_event and get_customer for full context, "
            "run_policy for the default plan, then submit_recovery.\n\n"
            f"event_id: {event.id}\n"
            f"customer_id: {customer.id}\n"
            f"amount: {event.amount} {event.currency}\n"
            f"failure_code: {event.failure_code}\n"
            f"attempt_number: {event.attempt_number}\n"
            f"is_subscription: {event.is_subscription}\n"
        )

    def _run_loop(
        self,
        event: PaymentEvent,
        customer: Customer,
        history: list[RecoveryAttempt],
        plan: RecoveryPlan,
        now: datetime,
    ) -> RecoveryResult | None:
        client = self._make_client()
        if client is None:
            return None
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._user_prompt(event, customer)}
        ]
        submitted: RecoveryResult | None = None
        for _ in range(self.max_steps):
            response = self._create_message(client, messages)
            stop = getattr(response, "stop_reason", None)
            if stop == "refusal":
                # Safety classifier declined. Stay on the deterministic path.
                return None
            content = getattr(response, "content", None) or []
            if stop == "tool_use":
                messages.append({"role": "assistant", "content": content})
                tool_results: list[dict[str, Any]] = []
                for block in content:
                    if _block_get(block, "type") != "tool_use":
                        continue
                    name = str(_block_get(block, "name") or "")
                    tool_id = str(_block_get(block, "id") or "")
                    raw_input = _block_get(block, "input") or {}
                    if not isinstance(raw_input, dict):
                        raw_input = {}
                    output, maybe = self._exec_tool(
                        name, raw_input, event, customer, history, plan, now
                    )
                    if maybe is not None:
                        submitted = maybe
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": output,
                        }
                    )
                messages.append({"role": "user", "content": tool_results})
                if submitted is not None:
                    return submitted
                continue
            break
        return submitted

    def _make_client(self) -> Any:
        try:
            import anthropic
        except ImportError:
            return None
        return anthropic.Anthropic(api_key=self.api_key)

    def _create_message(self, client: Any, messages: list[dict[str, Any]]) -> Any:
        return client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        )

    def _exec_tool(
        self,
        name: str,
        payload: dict[str, Any],
        event: PaymentEvent,
        customer: Customer,
        history: list[RecoveryAttempt],
        plan: RecoveryPlan,
        now: datetime,
    ) -> tuple[str, RecoveryResult | None]:
        if name == "get_event":
            return _dumps(event), None
        if name == "get_customer":
            return _dumps(customer), None
        if name == "run_policy":
            return _dumps(plan), None
        if name == "submit_recovery":
            result = self._from_submit(payload, event, customer, plan, now)
            return json.dumps({"ok": True, "event_id": event.id}), result
        return json.dumps({"error": f"unknown tool: {name}"}), None

    def _from_submit(
        self,
        payload: dict[str, Any],
        event: PaymentEvent,
        customer: Customer,
        plan: RecoveryPlan,
        now: datetime,
    ) -> RecoveryResult:
        kind = str(payload.get("kind") or plan.next_action.kind)
        if kind not in {"retry", "notify", "escalate", "close"}:
            kind = plan.next_action.kind
        stage = str(payload.get("stage") or plan.next_action.stage or "soft")
        if stage not in {"soft", "firm", "final", "none"}:
            stage = plan.next_action.stage
        delay = payload.get("delay_hours")
        if delay is None or delay == "":
            delay = plan.next_action.delay_hours
        try:
            delay_hours = float(delay)
        except (TypeError, ValueError):
            delay_hours = plan.next_action.delay_hours
        if not math.isfinite(delay_hours) or delay_hours < 0:
            delay_hours = plan.next_action.delay_hours
        channel = str(payload.get("channel") or "")
        if channel not in {"email", "sms", "internal", "none"}:
            if kind == "escalate":
                channel = "internal"
            elif kind == "retry":
                channel = "none"
            elif plan.notify is not None:
                channel = plan.notify.channel
            else:
                channel = customer.preferred_channel
        rationale = str(payload.get("rationale") or plan.rationale)
        override = bool(payload.get("override_policy"))
        try:
            scheduled = now + timedelta(hours=delay_hours) if delay_hours else now
        except OverflowError:
            delay_hours = plan.next_action.delay_hours
            try:
                scheduled = now + timedelta(hours=delay_hours) if delay_hours else now
            except OverflowError:
                scheduled = now
                delay_hours = 0.0
        action = RecoveryAction(
            kind=kind,
            stage=stage,
            scheduled_at=scheduled,
            channel=channel,
            reason=rationale,
            delay_hours=delay_hours,
        )
        notify = plan.notify
        if kind in {"notify", "close"}:
            notify = action if channel in {"email", "sms"} else plan.notify
        if kind == "escalate":
            notify = None
        status = plan.status
        if kind == "escalate":
            status = "escalate"
        elif kind == "close":
            status = "exhausted"
        elif kind in {"retry", "notify"}:
            status = "recovering"
        new_plan = RecoveryPlan(
            event_id=event.id,
            customer_id=customer.id,
            status=status,
            next_action=action,
            notify=notify,
            retry_schedule=plan.retry_schedule if kind == "retry" else [],
            attempt_index=plan.attempt_index,
            max_attempts=plan.max_attempts,
            retryable=kind == "retry",
            failure_class=plan.failure_class,
            rationale=rationale if not override else f"model override: {rationale}",
            overridden=override,
        )
        subject = str(payload.get("subject") or "")
        body = str(payload.get("body") or "")
        if body.strip():
            tone = stage if stage in {"soft", "firm", "final"} else "none"
            dest = customer.email if channel == "email" else (customer.phone or customer.email or "ops")
            if channel == "internal":
                dest = "ops"
            message = Message(
                channel=channel if channel != "none" else "email",
                to=dest or customer.id,
                subject=subject,
                body=body,
                tone=tone,
                source="model",
                event_id=event.id,
                drafted_at=now,
            )
        else:
            message = draft_message(
                event, customer, new_plan, now=now, sender=self.sender_name, source="model"
            )
        return RecoveryResult(plan=new_plan, message=message, used_model=True)
