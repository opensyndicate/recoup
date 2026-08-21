"""Optional model layer on top of the deterministic policy engine.

The policy engine always runs. When a provider key is set (or ``LLM_MODEL``
points at a local Ollama / vLLM server), a short tool-use loop can inspect
the event, re-run the policy, and draft a message for cases that need
judgment (VIP tone, conflicting history, odd decline codes). LiteLLM routes
the call from a single model string. When no key is set, the SDK is missing,
the model refuses, or the loop fails, Recoup falls back to the same
templates the tests cover.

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

DEFAULT_MODEL = "gpt-4o-mini"
MAX_TOOL_STEPS = 8

# LiteLLM reads these itself. Recoup only uses them to decide whether to
# leave rule-based mode. A local Ollama / vLLM model needs no key.
PROVIDER_KEY_ENV = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "AZURE_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "COHERE_API_KEY",
    "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY",
    "XAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "HUGGINGFACE_API_KEY",
    "PERPLEXITYAI_API_KEY",
)

LOCAL_MODEL_PREFIXES = (
    "ollama/",
    "ollama_chat/",
    "hosted_vllm/",
    "vllm/",
    "lm_studio/",
)

os.environ.setdefault("LITELLM_TELEMETRY", "False")
os.environ.setdefault("LITELLM_LOG", "ERROR")

try:
    import litellm

    litellm.drop_params = True
    litellm.suppress_debug_info = True
except ImportError:  # pragma: no cover - dependency is declared, keep a fallback
    litellm = None  # type: ignore[assignment]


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


def _openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
        )
    return converted


OPENAI_TOOLS = _openai_tools(TOOLS)


def _block_get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _dumps(payload: Any) -> str:
    return json.dumps(to_dict(payload), default=str)


def _first_provider_key() -> str:
    for name in PROVIDER_KEY_ENV:
        value = os.environ.get(name, "")
        if value and value.strip():
            return value.strip()
    return ""


def is_local_model(model: str) -> bool:
    lowered = (model or "").strip().lower()
    return lowered.startswith(LOCAL_MODEL_PREFIXES)


def resolve_model(model: str | None = None) -> str:
    if model is not None and str(model).strip():
        return str(model).strip()
    env_model = os.environ.get("LLM_MODEL", "").strip()
    if env_model:
        return env_model
    return DEFAULT_MODEL


def _as_payload(arguments: Any) -> dict[str, Any]:
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, (bytes, bytearray)):
        arguments = arguments.decode("utf-8", errors="replace")
    if not isinstance(arguments, str):
        return {}
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalize_tool_calls(raw_calls: Any) -> list[tuple[str, str, dict[str, Any]]]:
    if not raw_calls or not isinstance(raw_calls, (list, tuple)):
        return []
    out: list[tuple[str, str, dict[str, Any]]] = []
    for tc in raw_calls:
        fn = _block_get(tc, "function") or tc
        name = str(_block_get(fn, "name") or _block_get(tc, "name") or "")
        tool_id = str(_block_get(tc, "id") or "")
        arguments = _block_get(fn, "arguments")
        if arguments is None:
            arguments = _block_get(tc, "arguments")
        out.append((name, tool_id, _as_payload(arguments)))
    return out


def _parse_completion(response: Any) -> tuple[str | None, Any, list[tuple[str, str, dict[str, Any]]]]:
    """Return (finish_reason, raw_message, tool calls as name/id/payload)."""
    if response is None:
        return None, None, []
    choices = _block_get(response, "choices")
    if not choices:
        return None, None, []
    try:
        choice = choices[0]
    except (TypeError, IndexError, KeyError):
        return None, None, []
    finish = _block_get(choice, "finish_reason")
    message = _block_get(choice, "message")
    raw_calls = _block_get(message, "tool_calls") if message is not None else None
    return (str(finish) if finish else None), message, _normalize_tool_calls(raw_calls)


def _assistant_message(message: Any) -> dict[str, Any]:
    role = _block_get(message, "role") or "assistant"
    content = _block_get(message, "content")
    raw_calls = _block_get(message, "tool_calls") or []
    serialized: list[dict[str, Any]] = []
    if isinstance(raw_calls, (list, tuple)):
        for tc in raw_calls:
            if isinstance(tc, dict):
                serialized.append(tc)
                continue
            fn = _block_get(tc, "function")
            arguments = _block_get(fn, "arguments") if fn is not None else _block_get(tc, "arguments")
            if isinstance(arguments, dict):
                arguments = json.dumps(arguments)
            serialized.append(
                {
                    "id": _block_get(tc, "id"),
                    "type": _block_get(tc, "type") or "function",
                    "function": {
                        "name": _block_get(fn, "name") if fn is not None else _block_get(tc, "name"),
                        "arguments": arguments if arguments is not None else "{}",
                    },
                }
            )
    data: dict[str, Any] = {"role": role, "content": content}
    if serialized:
        data["tool_calls"] = serialized
    return data


class RecoveryAgent:
    """Policy engine plus an optional LiteLLM tool-use loop."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        config: PolicyConfig | None = None,
        force_templates: bool = False,
        max_steps: int = MAX_TOOL_STEPS,
    ) -> None:
        # Only pass api_key through to LiteLLM when the caller set it.
        # Otherwise LiteLLM reads the provider key that matches LLM_MODEL.
        self._pass_api_key = api_key is not None and bool(str(api_key).strip())
        if api_key is None:
            api_key = _first_provider_key()
        self.api_key = (api_key or "").strip()
        self.model = resolve_model(model)
        self.engine = PolicyEngine(config)
        self.force_templates = force_templates
        self.max_steps = max_steps
        self.sender_name = (config.sender_name if config else PolicyConfig().sender_name)

    def _should_call_model(self) -> bool:
        if self.force_templates:
            return False
        if self.api_key:
            return True
        return is_local_model(self.model)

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

    def _complete(self, messages: list[dict[str, Any]]) -> Any:
        if litellm is None:
            raise ImportError("litellm is not installed")
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": OPENAI_TOOLS,
            "max_tokens": 4096,
        }
        if self._pass_api_key:
            kwargs["api_key"] = self.api_key
        return litellm.completion(**kwargs)

    def _run_loop(
        self,
        event: PaymentEvent,
        customer: Customer,
        history: list[RecoveryAttempt],
        plan: RecoveryPlan,
        now: datetime,
    ) -> RecoveryResult | None:
        if litellm is None:
            return None
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self._user_prompt(event, customer)},
        ]
        submitted: RecoveryResult | None = None
        for _ in range(self.max_steps):
            response = self._complete(messages)
            finish, message, tool_calls = _parse_completion(response)
            if finish in {"refusal", "content_filter"}:
                # Safety classifier declined. Stay on the deterministic path.
                return None
            if not tool_calls:
                break
            messages.append(_assistant_message(message))
            for name, tool_id, payload in tool_calls:
                output, maybe = self._exec_tool(
                    name, payload, event, customer, history, plan, now
                )
                if maybe is not None:
                    submitted = maybe
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_id,
                        "content": output,
                    }
                )
            if submitted is not None:
                return submitted
        return submitted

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
