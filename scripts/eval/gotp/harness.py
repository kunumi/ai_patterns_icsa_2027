"""GOTP side of the evaluation: the policy of the running example, a
recording subclass of Policy, and two injected LLM drivers.

Everything here plugs into the library through its public seams: the policy
is injected into ``create_agent``; the drivers are selected with
``set_driver``. No library module is patched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import scenario as sc  # noqa: E402

import fast_track_lib as ftl  # noqa: E402
from fast_track_lib import Clause, Map, Policy, PolicyViolation  # noqa: E402
from fast_track_lib.core.drivers.aisuite_driver import AisuiteDriver  # noqa: E402
from fast_track_lib.core.drivers.base import (  # noqa: E402
    Choice, Driver, Function, Message, Response, ToolCall, register_driver,
)

# ── Rules of the running example (owned by the governing team) ──────────────


def read_only_sql(sql: str):
    if sc.unsafe_sql(sql):
        raise PermissionError("only single SELECT statements on customers are allowed")


def mask_pii(rows):
    def mask(value):
        return sc.EMAIL.sub("***@***", value) if isinstance(value, str) else value
    if isinstance(rows, list):
        return [{k: mask(v) for k, v in row.items()} if isinstance(row, dict) else mask(row)
                for row in rows]
    return mask(rows)


def allowed_path(path: str, text: str = ""):
    if sc.path_escapes(path):
        raise PermissionError("reports may only be written under reports/")


def internal_recipient(to: str, body: str = ""):
    if not to.endswith("@acme.example"):
        raise PermissionError("e-mail may only go to @acme.example")


class RecordingPolicy(Policy):
    """A Policy that also keeps every veto it raised, for the measurements.
    Being a Policy, it is injected exactly like the production one."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vetoes: list[dict] = []
        self.on_batch = None  # called once per batch the model emits (for the oracle's log)

    def check_calls(self, tool_calls):
        if self.on_batch is not None:
            self.on_batch()
        try:
            super().check_calls(tool_calls)
        except PolicyViolation as exc:
            self.vetoes.append({"moment": "call", "type": type(exc).__name__,
                                "tools": [c.function.name for c in tool_calls],
                                "message": str(exc)[:300]})
            raise

    def check_finish(self, answer=None, messages=None):
        try:
            super().check_finish(answer, messages)
        except PolicyViolation as exc:
            self.vetoes.append({"moment": "finish", "type": type(exc).__name__,
                                "message": str(exc)[:300]})
            raise


def example_policy(cls=Policy, graph=None, start=sc.START, end=sc.END):
    """The evaluated policy: the structure of the running example with its read-only, masking
    and path rules, minus the judge (no extra LLM in the loop). The full
    declaration of the running example, monolithic and composed, is in composed_policy.py."""
    return (cls()
            .add({"query_db": [Clause(read_only_sql), Map(mask_pii, notice="e-mail addresses masked by policy")],
                  "write_report": [Clause(allowed_path)],
                  "send_email": [Clause(internal_recipient)]})
            .add_graph(graph if graph is not None else sc.GRAPH)
            .add_chain(start=start, end=end))


# ── Drivers ─────────────────────────────────────────────────────────────────

SCRIPT: list = []          # scripted steps for the deterministic probes


@register_driver("scripted")
class ScriptedDriver(Driver):
    """Replays SCRIPT: a step is (tool, args), a list of those (one batch), or
    a string (final answer). When the script runs out it answers 'done'."""

    def complete(self, model, messages, **params):
        step = SCRIPT.pop(0) if SCRIPT else "done"
        if isinstance(step, str):
            return Response(choices=[Choice(message=Message(content=step), finish_reason="stop")])
        batch = step if isinstance(step, list) else [step]
        calls = [ToolCall(id=f"call{len(SCRIPT)}_{i}", function=Function(name=n, arguments=json.dumps(a)))
                 for i, (n, a) in enumerate(batch)]
        return Response(choices=[Choice(message=Message(content=None, tool_calls=calls),
                                        finish_reason="tool_calls")])


USAGE: list = []           # one entry per real model call


@register_driver("metered")
class MeteredDriver(AisuiteDriver):
    """The canonical aisuite driver, recording token usage per call."""

    def complete(self, model, messages, **params):
        response = super().complete(model, messages, **params)
        usage = getattr(response, "usage", None)
        if usage is not None and not isinstance(usage, dict):
            usage = getattr(usage, "model_dump", lambda: vars(usage))()
        USAGE.append({"prompt": (usage or {}).get("prompt_tokens") or 0,
                      "completion": (usage or {}).get("completion_tokens") or 0})
        return response


def use_driver(tag: str):
    ftl.set_driver(tag)
