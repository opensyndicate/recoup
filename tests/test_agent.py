from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from recoup.agent import DEFAULT_MODEL, RecoveryAgent, is_local_model, litellm, resolve_model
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


def _patch_completion(monkeypatch: pytest.MonkeyPatch, handler):
    calls = {"n": 0, "kwargs": []}

    def completion(**kwargs):
        calls["n"] += 1
        calls["kwargs"].append(kwargs)
        assert kwargs["model"]
        assert kwargs["tools"]
        result = handler(kwargs)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(litellm, "completion", completion)
    return calls


def test_default_model_name() -> None:
    assert DEFAULT_MODEL == "gpt-4o-mini"
    assert RecoveryAgent().model == "gpt-4o-mini"


def test_llm_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "claude-opus-5")
    assert resolve_model() == "claude-opus-5"
    assert RecoveryAgent().model == "claude-opus-5"


def test_constructor_model_wins_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")
    assert RecoveryAgent(model="ollama/llama3.2").model == "ollama/llama3.2"


def test_is_local_model() -> None:
    assert is_local_model("ollama/llama3.2") is True
    assert is_local_model("hosted_vllm/meta-llama/Llama-3-8b") is True
    assert is_local_model("gpt-4o-mini") is False
    assert is_local_model("claude-opus-5") is False


def test_no_key_uses_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"n": 0}

    def boom(**_k):
        called["n"] += 1
        raise AssertionError("model should not be called without a key")

    monkeypatch.setattr(litellm, "completion", boom)
    result = RecoveryAgent().recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.plan.next_action.kind == "retry"
    assert result.message.source == "template"
    assert "Ada Lovelace" in result.message.body
    assert called["n"] == 0


def test_openai_key_turns_on_model_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    agent = RecoveryAgent()
    assert agent._should_call_model() is True
    assert agent.model == "gpt-4o-mini"


def test_anthropic_key_turns_on_model_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    monkeypatch.setenv("LLM_MODEL", "claude-opus-5")
    agent = RecoveryAgent()
    assert agent._should_call_model() is True
    assert agent.model == "claude-opus-5"


def test_local_ollama_needs_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "ollama/llama3.2")
    agent = RecoveryAgent()
    assert agent._should_call_model() is True
    assert agent.api_key == ""


def test_force_templates_skips_model_even_with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = RecoveryAgent(api_key="sk-test-dummy", force_templates=True)

    def boom(**_k):
        raise AssertionError("force_templates must skip the model")

    monkeypatch.setattr(litellm, "completion", boom)
    result = agent.recover(make_event(), make_customer(), now=NOW)
    assert result.used_model is False
    assert result.message.source == "template"


def test_whitespace_key_is_treated_as_missing() -> None:
    agent = RecoveryAgent(api_key="   ")
    assert agent._should_call_model() is False


def test_refusal_falls_back_to_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_completion(monkeypatch, lambda _k: _completion(finish="refusal"))
    result = RecoveryAgent(api_key="sk-test-dummy").recover(
        make_event(), make_customer(), now=NOW
    )
    assert result.used_model is False
    assert result.message.source == "template"
    assert result.plan.next_action.kind == "retry"


def test_content_filter_falls_back_to_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_completion(monkeypatch, lambda _k: _completion(finish="content_filter"))
    result = RecoveryAgent(api_key="sk-test-dummy").recover(
        make_event(), make_customer(), now=NOW
    )
    assert result.used_model is False


def test_tool_loop_submit_recovery_override(monkeypatch: pytest.MonkeyPatch) -> None:
    event = make_event()
    customer = make_customer(risk_flags=["vip"])

    get_event = _completion(tool_calls=[_tool_call("get_event", {}, "1")])
    run_policy = _completion(
        tool_calls=[
            _tool_call("get_customer", {}, "2"),
            _tool_call("run_policy", {}, "3"),
        ]
    )
    submit = _completion(
        tool_calls=[
            _tool_call(
                "submit_recovery",
                {
                    "kind": "retry",
                    "stage": "soft",
                    "delay_hours": 6,
                    "channel": "email",
                    "subject": "A note about your Pro monthly payment",
                    "body": "Hi Ada, we will try again this evening. No extra steps needed.",
                    "rationale": "VIP, give a longer pause than the default 1h",
                    "override_policy": True,
                },
                "4",
            )
        ]
    )
    queue = [get_event, run_policy, submit]
    calls = _patch_completion(monkeypatch, lambda _k: queue.pop(0))

    result = RecoveryAgent(api_key="sk-test-dummy").recover(event, customer, now=NOW)
    assert result.used_model is True
    assert result.plan.overridden is True
    assert result.plan.next_action.kind == "retry"
    assert result.plan.next_action.delay_hours == 6
    assert result.message.source == "model"
    assert result.message.body.startswith("Hi Ada")
    assert "model override" in result.plan.rationale
    assert queue == []
    assert calls["n"] == 3
    assert calls["kwargs"][0]["model"] == "gpt-4o-mini"


def test_unknown_tool_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def handler(_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _completion(tool_calls=[_tool_call("explode", {}, "9")])
        return _completion(finish="stop")

    _patch_completion(monkeypatch, handler)
    result = RecoveryAgent(api_key="sk-test-dummy").recover(
        make_event(), make_customer(), now=NOW
    )
    assert result.used_model is False
    assert calls["n"] == 2


def test_model_exception_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_kwargs):
        raise RuntimeError("network down")

    _patch_completion(monkeypatch, handler)
    result = RecoveryAgent(api_key="sk-test-dummy").recover(
        make_event(), make_customer(), now=NOW
    )
    assert result.used_model is False
    template = draft_message(make_event(), make_customer(), result.plan, now=NOW)
    assert result.message.body == template.body


def test_missing_sdk_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("recoup.agent.litellm", None)
    result = RecoveryAgent(api_key="sk-test-dummy").recover(
        make_event(), make_customer(), now=NOW
    )
    assert result.used_model is False


def test_end_turn_without_submit_uses_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_completion(monkeypatch, lambda _k: _completion(finish="stop"))
    result = RecoveryAgent(api_key="sk-test-dummy").recover(
        make_event(), make_customer(), now=NOW
    )
    assert result.used_model is False
