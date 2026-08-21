"""Mocked LiteLLM transport: timeouts, HTTP errors, empty and malformed replies."""

from __future__ import annotations

import json
from types import SimpleNamespace

from recoup.agent import RecoveryAgent, litellm
from recoup.models import FailedPayment
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event


def _tool_call(name: str, arguments, tool_id: str = "1") -> SimpleNamespace:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return SimpleNamespace(
        id=tool_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _completion(*, tool_calls=None, finish: str = "stop") -> SimpleNamespace:
    if tool_calls:
        finish = "tool_calls"
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish,
                message=SimpleNamespace(
                    role="assistant",
                    content=None,
                    tool_calls=tool_calls or [],
                ),
            )
        ]
    )


def _agent_with(monkeypatch, handler) -> tuple[RecoveryAgent, dict]:
    calls = {"n": 0}

    def completion(**kwargs):
        calls["n"] += 1
        assert kwargs["model"]
        assert kwargs["tools"]
        result = handler(kwargs)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(litellm, "completion", completion)
    agent = RecoveryAgent(api_key="sk-test-dummy")
    return agent, calls


def _template_body() -> str:
    agent = RecoveryAgent(force_templates=True)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    return result.message.body


def test_timeout_falls_back_to_templates(monkeypatch) -> None:
    agent, calls = _agent_with(monkeypatch, lambda _k: TimeoutError("timed out"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"
    assert result.message.body == _template_body()
    assert calls["n"] == 1


def test_connection_error_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: ConnectionError("dns failed"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.plan.next_action.kind == "retry"


def test_http_401_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: PermissionError("401"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_http_429_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: RuntimeError("429 rate limit"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_http_500_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: RuntimeError("500"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_http_503_status_error_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: RuntimeError("503 unavailable"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_empty_response_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(
        monkeypatch, lambda _k: SimpleNamespace(choices=None)
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"


def test_partial_response_without_tool_use_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(
        monkeypatch,
        lambda _k: SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(
                        role="assistant",
                        content="I started to call",
                        tool_calls=None,
                    ),
                )
            ]
        ),
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_malformed_content_type_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: SimpleNamespace(choices=5))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_malformed_submit_payload_still_returns_a_plan(monkeypatch) -> None:
    def handler(_kwargs):
        return _completion(
            tool_calls=[_tool_call("submit_recovery", "not-an-object", "1")]
        )

    agent, _calls = _agent_with(monkeypatch, handler)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is True
    assert result.plan.next_action.kind == "retry"
    assert result.message.body


def test_submit_with_non_finite_delay_uses_policy_delay(monkeypatch) -> None:
    def handler(_kwargs):
        return _completion(
            tool_calls=[
                _tool_call(
                    "submit_recovery",
                    {
                        "kind": "retry",
                        "rationale": "ok",
                        "delay_hours": float("inf"),
                        "body": "Hi, we will try again.",
                    },
                    "1",
                )
            ]
        )

    agent, _calls = _agent_with(monkeypatch, handler)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is True
    assert result.plan.next_action.delay_hours == 1.0


def test_refusal_stop_reason_falls_back(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: _completion(finish="refusal"))
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"


def test_no_key_never_touches_client(monkeypatch) -> None:
    def boom(**_k):
        raise AssertionError("completion must not be called without a key")

    monkeypatch.setattr(litellm, "completion", boom)
    result = RecoveryAgent().recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_recover_failed_with_mocked_4xx(monkeypatch) -> None:
    agent, _calls = _agent_with(monkeypatch, lambda _k: RuntimeError("400 bad request"))
    item = FailedPayment(event=make_event(), customer=make_customer())
    result = agent.recover_failed(item, now=NOW)
    assert result.used_model is False
    template = draft_message(item.event, item.customer, result.plan, now=NOW)
    assert result.message.body == template.body


def test_unknown_tool_then_end_turn(monkeypatch) -> None:
    calls = {"n": 0}

    def handler(_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _completion(tool_calls=[_tool_call("not_a_tool", {}, "x")])
        return _completion(finish="stop")

    agent, _counted = _agent_with(monkeypatch, handler)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert calls["n"] == 2
    output, extra = agent._exec_tool(
        "not_a_tool", {}, make_event(), make_customer(), [], result.plan, NOW
    )
    assert json.loads(output)["error"].startswith("unknown tool")
    assert extra is None


def test_completion_receives_llm_model(monkeypatch) -> None:
    seen = {}

    def handler(kwargs):
        seen.update(kwargs)
        return _completion(finish="stop")

    monkeypatch.setenv("LLM_MODEL", "openrouter/openai/gpt-4o-mini")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-dummy")
    agent, _calls = _agent_with(monkeypatch, handler)
    # Re-read env after the helper constructed the agent with an explicit key.
    agent = RecoveryAgent()
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: handler(kwargs))
    agent.recover(make_event(), make_customer(), now=NOW)
    assert seen["model"] == "openrouter/openai/gpt-4o-mini"
    assert "api_key" not in seen
