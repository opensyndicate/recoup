"""File-backed adapter for demos and tests. No live gateway."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from recoup.adapters.base import GatewayAdapter
from recoup.models import FailedPayment, RecoveryAction, RecoveryAttempt, as_aware


def _load_items(payload: object) -> list[FailedPayment]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        if "events" in payload:
            rows = payload["events"]
        elif "event" in payload or "id" in payload:
            rows = [payload]
        else:
            raise ValueError("JSON must be a list, {events: [...]}, or a single event object")
    else:
        raise ValueError("JSON root must be a list or an object")
    if not isinstance(rows, list):
        raise ValueError("events must be a list of objects")
    items = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each event entry must be an object")
        items.append(FailedPayment.from_dict(row))
    return items


class SimulatedAdapter(GatewayAdapter):
    """Emit fake failed payments from a JSON file or an in-memory list."""

    name = "simulated"

    def __init__(self, items: list[FailedPayment] | None = None) -> None:
        self._items = list(items or [])
        self.recorded: list[tuple[str, RecoveryAction]] = []

    @classmethod
    def from_file(cls, path: str | Path) -> SimulatedAdapter:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"event file not found: {file_path}")
        try:
            text = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"event file is not valid UTF-8: {file_path}") from exc
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {file_path}: {exc}") from exc
        return cls(_load_items(payload))

    def list_failed(
        self,
        since: datetime | None = None,
        limit: int = 50,
    ) -> list[FailedPayment]:
        rows = self._items
        if since is not None:
            if not isinstance(since, datetime):
                raise TypeError("since must be a datetime")
            since = as_aware(since)
            matched = []
            for row in rows:
                occurred = row.event.occurred_at
                if not isinstance(occurred, datetime):
                    raise ValueError(f"event {row.event.id} has an invalid occurred_at")
                if as_aware(occurred) >= since:
                    matched.append(row)
            rows = matched
        if limit < 0:
            raise ValueError("limit must be >= 0")
        return rows[:limit]

    def record_attempt(self, event_id: str, action: RecoveryAction) -> None:
        self.recorded.append((event_id, action))
        for row in self._items:
            if row.event.id == event_id:
                row.history.append(
                    RecoveryAttempt(
                        at=action.scheduled_at,
                        kind=action.kind,
                        stage=action.stage,
                        result="planned",
                        note=action.reason,
                    )
                )
                return
