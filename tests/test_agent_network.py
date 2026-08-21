"""Mocked Anthropic transport: timeouts, HTTP errors, empty and malformed replies."""

from __future__ import annotations

import json
from types import SimpleNamespace

from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)

from recoup.agent import RecoveryAgent
from recoup.models import FailedPayment
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event


class _FakeRequest:
    method = "POST"
    url = "https://api.anthropic.com/v1/messages"


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.request = _FakeRequest()
        self.headers: dict[str, str] = {}


class FakeMessages:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        assert kwargs["model"]
        assert kwargs["tools"]
        result = self._handler(kwargs)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeClient:
    def __init__(self, handler) -> None:
        self.messages = FakeMessages(handler)


def _agent_with(handler) -> RecoveryAgent:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")
    client = FakeClient(handler)
    agent._make_client = lambda: client  # type: ignore[method-assign]
    agent._fake = client  # type: ignore[attr-defined]
    return agent


def _template_body() -> str:
    agent = RecoveryAgent(force_templates=True)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    return result.message.body


def test_timeout_falls_back_to_templates() -> None:
    agent = _agent_with(lambda _k: APITimeoutError(request=_FakeRequest()))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"
    assert result.message.body == _template_body()
    assert agent._fake.messages.calls == 1  # type: ignore[attr-defined]


def test_connection_error_falls_back() -> None:
    agent = _agent_with(
        lambda _k: APIConnectionError(message="dns failed", request=_FakeRequest())
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.plan.next_action.kind == "retry"


def test_http_401_falls_back() -> None:
    agent = _agent_with(
        lambda _k: AuthenticationError("nope", response=_FakeResponse(401), body={"error": "auth"})
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_http_429_falls_back() -> None:
    agent = _agent_with(
        lambda _k: RateLimitError("slow", response=_FakeResponse(429), body=None)
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_http_500_falls_back() -> None:
    agent = _agent_with(
        lambda _k: InternalServerError("down", response=_FakeResponse(500), body=None)
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_http_503_status_error_falls_back() -> None:
    agent = _agent_with(
        lambda _k: APIStatusError("unavailable", response=_FakeResponse(503), body={"type": "error"})
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_empty_response_falls_back() -> None:
    agent = _agent_with(lambda _k: SimpleNamespace(stop_reason=None, content=None))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"


def test_partial_response_without_tool_use_falls_back() -> None:
    agent = _agent_with(
        lambda _k: SimpleNamespace(
            stop_reason="max_tokens",
            content=[SimpleNamespace(type="text", text="I started to call")],
        )
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_malformed_content_type_falls_back() -> None:
    agent = _agent_with(lambda _k: SimpleNamespace(stop_reason="tool_use", content=5))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_malformed_submit_payload_still_returns_a_plan() -> None:
    def handler(_kwargs):
        return SimpleNamespace(
            stop_reason="tool_use",
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="1",
                    name="submit_recovery",
                    input="not-an-object",
                )
            ],
        )

    agent = _agent_with(handler)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is True
    assert result.plan.next_action.kind == "retry"
    assert result.message.body


def test_submit_with_non_finite_delay_uses_policy_delay() -> None:
    def handler(_kwargs):
        return SimpleNamespace(
            stop_reason="tool_use",
            content=[
                SimpleNamespace(
                    type="tool_use",
                    id="1",
                    name="submit_recovery",
                    input={
                        "kind": "retry",
                        "rationale": "ok",
                        "delay_hours": float("inf"),
                        "body": "Hi, we will try again.",
                    },
                )
            ],
        )

    agent = _agent_with(handler)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is True
    assert result.plan.next_action.delay_hours == 1.0


def test_refusal_stop_reason_falls_back() -> None:
    agent = _agent_with(lambda _k: SimpleNamespace(stop_reason="refusal", content=[]))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"


def test_no_key_never_touches_client(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent = RecoveryAgent()

    def boom():
        raise AssertionError("client must not be built without a key")

    agent._make_client = boom  # type: ignore[method-assign]
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_recover_failed_with_mocked_4xx() -> None:
    agent = _agent_with(
        lambda _k: APIStatusError("bad request", response=_FakeResponse(400), body={"error": "schema"})
    )
    item = FailedPayment(event=make_event(), customer=make_customer())
    result = agent.recover_failed(item, now=NOW)
    assert result.used_model is False
    template = draft_message(item.event, item.customer, result.plan, now=NOW)
    assert result.message.body == template.body


def test_unknown_tool_then_end_turn() -> None:
    calls = {"n": 0}

    def handler(_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[SimpleNamespace(type="tool_use", id="x", name="not_a_tool", input={})],
            )
        return SimpleNamespace(stop_reason="end_turn", content=[])

    agent = _agent_with(handler)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert calls["n"] == 2
    # First tool result is an error payload, not a crash.
    # Reconstruct by running exec_tool directly.
    output, extra = agent._exec_tool(
        "not_a_tool", {}, make_event(), make_customer(), [], result.plan, NOW
    )
    assert json.loads(output)["error"].startswith("unknown tool")
    assert extra is None
