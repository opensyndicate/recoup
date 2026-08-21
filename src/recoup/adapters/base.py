"""Gateway adapter contract.

v0 is decide-and-draft only. Adapters may list failed payments and record
that a plan was produced. They must not capture, charge, refund, or void.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from recoup.models import FailedPayment, RecoveryAction


class GatewayConfigError(ValueError):
    """Missing or live-mode credentials. Recoup only accepts test-mode keys."""


class GatewayNotImplemented(NotImplementedError):
    """Live listing is not part of v0. Use SimulatedAdapter, or map webhooks yourself."""


class GatewayAdapter(ABC):
    """Read failed payments from a provider and record planned attempts.

    Implementations must be read-and-test-only. A live secret key is a
    configuration error, not a switch to production charging.
    """

    name: str = "base"

    @abstractmethod
    def list_failed(
        self,
        since: datetime | None = None,
        limit: int = 50,
    ) -> list[FailedPayment]:
        """Return recent failed charges / failed renewals."""

    @abstractmethod
    def record_attempt(self, event_id: str, action: RecoveryAction) -> None:
        """Remember that a recovery step was planned for ``event_id``.

        This is bookkeeping on the Recoup side. It must not capture or
        create a charge on the gateway.
        """
