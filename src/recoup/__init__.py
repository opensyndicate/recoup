"""Recoup: decide a recovery plan for a failed payment and draft the message.

v0 does not send messages, charge cards, or move money.
"""

from recoup.adapters import (
    GatewayAdapter,
    GatewayConfigError,
    GatewayNotImplemented,
    RazorpayAdapter,
    SimulatedAdapter,
    StripeAdapter,
)
from recoup.agent import DEFAULT_MODEL, RecoveryAgent, is_local_model, resolve_model
from recoup.models import (
    Customer,
    FailedPayment,
    Message,
    PaymentEvent,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryPlan,
    RecoveryResult,
)
from recoup.policy import PolicyConfig, PolicyEngine, classify_failure, next_action, plan
from recoup.templates import draft_message

__version__ = "0.1.0"

__all__ = [
    "Customer",
    "DEFAULT_MODEL",
    "FailedPayment",
    "GatewayAdapter",
    "GatewayConfigError",
    "GatewayNotImplemented",
    "Message",
    "PaymentEvent",
    "PolicyConfig",
    "PolicyEngine",
    "RazorpayAdapter",
    "RecoveryAction",
    "RecoveryAgent",
    "RecoveryAttempt",
    "RecoveryPlan",
    "RecoveryResult",
    "SimulatedAdapter",
    "StripeAdapter",
    "__version__",
    "classify_failure",
    "draft_message",
    "is_local_model",
    "next_action",
    "plan",
    "resolve_model",
]
