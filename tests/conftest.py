from __future__ import annotations

from datetime import datetime

import pytest

from helpers import NOW, make_customer, make_event
from recoup.models import Customer, PaymentEvent


_LLM_ENV = (
    "LLM_MODEL",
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
    "OPENAI_API_BASE",
    "OLLAMA_API_BASE",
)


@pytest.fixture(autouse=True)
def _no_network_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI and local runs must never call a live API or a live gateway."""
    for name in _LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("RAZORPAY_KEY_ID", raising=False)
    monkeypatch.delenv("RAZORPAY_KEY_SECRET", raising=False)


@pytest.fixture
def now() -> datetime:
    return NOW


@pytest.fixture
def customer() -> Customer:
    return make_customer()


@pytest.fixture
def event() -> PaymentEvent:
    return make_event()
