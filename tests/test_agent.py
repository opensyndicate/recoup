from __future__ import annotations

from types import SimpleNamespace

import pytest

from recoup.agent import DEFAULT_MODEL, RecoveryAgent
from recoup.templates import draft_message
from helpers import NOW, make_customer, make_event


def test_default_model_name() -> None:
    assert DEFAULT_MODEL == "claude-opus-5"
    assert RecoveryAgent().model == "claude-opus-5"


def test_no_key_uses_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent = RecoveryAgent()
    called = {"n": 0}

    def boom(*_a, **_k):
        called["n"] += 1
        raise AssertionError("model should not be called without a key")

    agent._create_message = boom  # type: ignore[method-assign]
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.plan.next_action.kind == "retry"
    assert result.message.source == "template"
    assert "Ada Lovelace" in result.message.body
    assert called["n"] == 0


def test_force_templates_skips_model_even_with_key() -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy", force_templates=True)

    def boom(*_a, **_k):
        raise AssertionError("force_templates must skip the model")

    agent._make_client = boom  # type: ignore[method-assign]
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"


def test_whitespace_key_is_treated_as_missing() -> None:
    agent = RecoveryAgent(api_key="   ")
    assert agent._should_call_model() is False


def test_refusal_falls_back_to_templates() -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")
    agent._make_client = lambda: object()  # type: ignore[method-assign]
    agent._create_message = lambda *_a, **_k: SimpleNamespace(  # type: ignore[method-assign]
        stop_reason="refusal",
        content=[],
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"
    assert result.plan.next_action.kind == "retry"


def test_tool_loop_submit_recovery_override() -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")
    agent._make_client = lambda: object()  # type: ignore[method-assign]
    event = make_event()
    customer = make_customer(risk_flags=["vip"])

    get_event = SimpleNamespace(
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", id="1", name="get_event", input={})],
    )
    run_policy = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="tool_use", id="2", name="get_customer", input={}),
            SimpleNamespace(type="tool_use", id="3", name="run_policy", input={}),
        ],
    )
    submit = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(
                type="tool_use",
                id="4",
                name="submit_recovery",
                input={
                    "kind": "retry",
                    "stage": "soft",
                    "delay_hours": 6,
                    "channel": "email",
                    "subject": "A note about your Pro monthly payment",
                    "body": "Hi Ada, we will try again this evening. No extra steps needed.",
                    "rationale": "VIP, give a longer pause than the default 1h",
                    "override_policy": True,
                },
            )
        ],
    )
    queue = [get_event, run_policy, submit]

    def _create(_client, _messages):
        assert queue, "unexpected extra model call"
        return queue.pop(0)

    agent._create_message = _create  # type: ignore[method-assign]
    result = agent.recover(event, customer, now=NOW)
    assert result.used_model is True
    assert result.plan.overridden is True
    assert result.plan.next_action.kind == "retry"
    assert result.plan.next_action.delay_hours == 6
    assert result.message.source == "model"
    assert result.message.body.startswith("Hi Ada")
    assert "model override" in result.plan.rationale
    assert queue == []


def test_unknown_tool_does_not_crash() -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")
    agent._make_client = lambda: object()  # type: ignore[method-assign]
    calls = {"n": 0}

    def _create(_client, _messages):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[SimpleNamespace(type="tool_use", id="9", name="explode", input={})],
            )
        return SimpleNamespace(stop_reason="end_turn", content=[])

    agent._create_message = _create  # type: ignore[method-assign]
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert calls["n"] == 2


def test_model_exception_falls_back() -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")
    agent._make_client = lambda: object()  # type: ignore[method-assign]

    def _create(_client, _messages):
        raise RuntimeError("network down")

    agent._create_message = _create  # type: ignore[method-assign]
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    template = draft_message(
        make_event(), make_customer(), result.plan, now=NOW
    )
    assert result.message.body == template.body


def test_missing_sdk_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")

    def _import_fail():
        raise ImportError("anthropic")

    monkeypatch.setattr(agent, "_make_client", lambda: None)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False


def test_end_turn_without_submit_uses_templates() -> None:
    agent = RecoveryAgent(api_key="sk-ant-test-dummy")
    agent._make_client = lambda: object()  # type: ignore[method-assign]
    agent._create_message = lambda *_a, **_k: SimpleNamespace(  # type: ignore[method-assign]
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="I decline to use tools")],
    )
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
