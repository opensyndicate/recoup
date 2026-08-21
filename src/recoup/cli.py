"""Command line for Recoup.

``recoup demo`` runs the sample failed payment with zero setup.
``recoup simulate <file>`` runs the planner over simulated events.
``recoup plan <event.json>`` plans a single failure.

None of these commands charge a card or send a message. They print a plan
and a draft. Wire sending and retries in your own integration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from recoup import __version__
from recoup.adapters.simulated import SimulatedAdapter
from recoup.agent import RecoveryAgent
from recoup.models import FailedPayment, RecoveryResult

# Same payload as examples/event.json. Used when the file is not on disk
# (for example after a plain pip install without the repo tree).
_DEMO_EVENT: dict = {
    "event": {
        "id": "pay_one_shot",
        "gateway": "simulated",
        "amount": 49900,
        "currency": "INR",
        "status": "failed",
        "failure_code": "insufficient_funds",
        "failure_reason": "Not enough balance",
        "occurred_at": "2026-08-21T10:00:00+00:00",
        "payment_method": "card",
        "subscription_id": "sub_pro_ada",
        "customer_id": "cus_ada",
        "attempt_number": 1,
        "is_subscription": True,
    },
    "customer": {
        "id": "cus_ada",
        "name": "Ada Lovelace",
        "email": "ada@example.com",
        "plan_name": "Pro monthly",
        "preferred_channel": "email",
        "country": "IN",
    },
    "history": [],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recoup",
        description=(
            "Decide a recovery plan for a failed payment and draft the customer "
            "message. Does not charge cards or send messages."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON instead of text",
    )
    parser.add_argument(
        "--no-agent",
        action="store_true",
        help="use the policy engine and templates only; skip the model even if a key is set",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"recoup {__version__}",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "demo",
        help="run the sample failed payment (no file, no key required)",
    )

    sim = sub.add_parser(
        "simulate",
        help="run recovery over events from a JSON file (no live gateway)",
    )
    sim.add_argument("file", help="path to events JSON")

    one = sub.add_parser(
        "plan",
        help="plan recovery for a single event JSON file",
    )
    one.add_argument("file", help="path to one event JSON object")
    return parser


def _print_text(result: RecoveryResult, *, stream=None) -> None:
    if stream is None:
        stream = sys.stdout
    plan = result.plan
    message = result.message
    action = plan.next_action
    source = "model" if result.used_model else "template"
    print(f"=== {plan.event_id} ===", file=stream)
    print(f"status:        {plan.status}", file=stream)
    print(f"failure_class: {plan.failure_class}", file=stream)
    print(
        f"attempt:       {plan.attempt_index} of {plan.max_attempts}",
        file=stream,
    )
    print(
        f"next_action:   {action.kind}  stage={action.stage}  "
        f"in {action.delay_hours}h  at {action.scheduled_at.isoformat()}",
        file=stream,
    )
    if plan.notify is not None and plan.notify.kind == "notify":
        print(
            f"notify:        {plan.notify.channel}  stage={plan.notify.stage}",
            file=stream,
        )
    if plan.retry_schedule:
        later = ", ".join(
            f"{step.stage}@{step.scheduled_at.isoformat()} ({step.delay_hours}h)"
            for step in plan.retry_schedule[1:]
        )
        if later:
            print(f"later_retries: {later}", file=stream)
    print(f"rationale:     {plan.rationale}", file=stream)
    print(f"draft ({source}, {message.channel} to {message.to}):", file=stream)
    if message.subject:
        print(f"  subject: {message.subject}", file=stream)
    for line in message.body.splitlines() or [""]:
        print(f"  {line}", file=stream)
    print(file=stream)


def _print_json(results: list[RecoveryResult], *, stream=None) -> None:
    if stream is None:
        stream = sys.stdout
    payload = [item.to_dict() for item in results]
    json.dump(payload if len(payload) != 1 else payload[0], stream, indent=2)
    stream.write("\n")


def _run_items(
    items: list[FailedPayment],
    *,
    force_templates: bool,
    as_json: bool,
) -> int:
    agent = RecoveryAgent(force_templates=force_templates)
    results: list[RecoveryResult] = []
    adapter = SimulatedAdapter(items)
    for item in adapter.list_failed(limit=max(len(items), 1)):
        result = agent.recover_failed(item)
        results.append(result)
        adapter.record_attempt(item.event.id, result.plan.next_action)
    if as_json:
        _print_json(results)
    else:
        if not results:
            print("no failed payments in file", file=sys.stderr)
            return 1
        for result in results:
            _print_text(result)
    return 0


def _load_error(exc: BaseException) -> int:
    print(f"recoup: {exc}", file=sys.stderr)
    return 1


def _demo_item() -> FailedPayment:
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "examples" / "event.json",
        here.parents[2] / "examples" / "event.json",
    ]
    for path in candidates:
        if path.is_file():
            items = SimulatedAdapter.from_file(path).list_failed(limit=1)
            if items:
                return items[0]
    return FailedPayment.from_dict(_DEMO_EVENT)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return _run_items(
            [_demo_item()],
            force_templates=args.no_agent,
            as_json=args.json,
        )
    path = Path(args.file)
    try:
        adapter = SimulatedAdapter.from_file(path)
    except (OSError, ValueError) as exc:
        return _load_error(exc)
    items = adapter.list_failed(limit=10_000)
    if args.cmd == "plan":
        if not items:
            return _load_error(ValueError(f"no event found in {path}"))
        items = items[:1]
    return _run_items(items, force_templates=args.no_agent, as_json=args.json)


if __name__ == "__main__":
    sys.exit(main())
