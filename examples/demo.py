#!/usr/bin/env python3
"""Plan recovery for the sample failed payment and print the draft.

    python examples/demo.py

No API key is required. The policy engine and templates run locally.
Set LLM_MODEL plus a provider key (or point LLM_MODEL at Ollama) to draft
with a model instead of the templates.
"""

from __future__ import annotations

from pathlib import Path

from recoup import RecoveryAgent
from recoup.adapters.simulated import SimulatedAdapter


def main() -> int:
    sample = Path(__file__).with_name("event.json")
    items = SimulatedAdapter.from_file(sample).list_failed(limit=1)
    if not items:
        print("recoup: no event in examples/event.json")
        return 1
    item = items[0]
    result = RecoveryAgent().recover_failed(item)
    plan = result.plan
    action = plan.next_action
    message = result.message
    source = "model" if result.used_model else "template"
    print(f"event:      {plan.event_id}")
    print(f"customer:   {item.customer.name} <{item.customer.email}>")
    print(f"failure:    {item.event.failure_code} ({plan.failure_class})")
    print(
        f"decision:   {action.kind} in {action.delay_hours}h "
        f"(stage={action.stage}, attempt {plan.attempt_index} of {plan.max_attempts})"
    )
    print(f"rationale:  {plan.rationale}")
    print(f"draft via:  {source}  {message.channel} to {message.to}")
    if message.subject:
        print(f"subject:    {message.subject}")
    print("body:")
    for line in message.body.splitlines() or [""]:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
