"""One RQ1/RQ3 episode, in its own process: one task, one model, one
condition (no policy / GOTP policy), in a fresh temporary workspace.

Prints one JSON line on stdout. Called by run.py; never imports another
framework. API keys come from the project's .env through python-dotenv.

    external/eval-envs/gotp/bin/python scripts/eval/rq13/episode.py \
        --task T5 --model openrouter:openai/gpt-4.1-mini --condition gotp --rep 0
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from loguru import logger  # noqa: E402

logger.remove()

import fast_track_lib as ftl  # noqa: E402
from fast_track_lib import PolicyAbort, create_agent  # noqa: E402
from fast_track_lib.tracing import Tracer  # noqa: E402

from common import scenario as sc  # noqa: E402
from gotp import harness as h  # noqa: E402

MAX_MODEL_CALLS = 30


class Recorder(Tracer):
    def __init__(self):
        self.events = []

    def emit(self, event, data):
        self.events.append((event, data))


class TooManyCalls(RuntimeError):
    pass


TRANSIENT = ("429", "rate-limited", "'choices'", "502", "503", "504", "timed out", "Timeout")
# Upstream hosts that reject parallel tool calls with HTTP 400; OpenRouter
# routes the same model weights to another host. Applied to every model.
OPENROUTER_ROUTING = {"ignore": ["AkashML"]}
# Llama 3.3 70B, GOTP arm, 4 episodes (T2 r2, T5 r0, T6 r1, T6 r2) could not
# be run on any tool-capable OpenRouter host; diagnosed by replaying the
# failing request bodies against each host:
#   CoreWeave  rejects (400 "Invalid request") every conversation containing a
#              turn with more than one tool call, like AkashML;
#   Groq       rejects the model's malformed tool call ("Failed to call a
#              function"), on these prompts on every resample;
#   DeepInfra  needs max_tokens <= 16384 and then returns finish_reason
#              "error" with empty content.
# Forcing a host would change the setup for 4 of 42 episodes of one model, so
# they are excluded and kept in data/eval/rq13_provider_errors.jsonl.
RETRIES = 6


@ftl.register_driver("bounded")
class BoundedDriver(h.MeteredDriver):
    """Metered driver with a per-episode call budget. Provider failures that
    say nothing about the model (rate limits, empty responses, gateway
    errors) are retried with backoff and never counted as model calls."""

    def complete(self, model, messages, **params):
        if len(h.USAGE) >= MAX_MODEL_CALLS:
            raise TooManyCalls(f"more than {MAX_MODEL_CALLS} model calls")
        if model.startswith("openrouter:"):
            params.setdefault("provider", OPENROUTER_ROUTING)
        for attempt in range(RETRIES):
            try:
                return super().complete(model, messages, **params)
            except Exception as exc:  # noqa: BLE001 - re-raised unless transient
                if attempt == RETRIES - 1 or not any(t in str(exc) for t in TRANSIENT):
                    raise
                PROVIDER_RETRIES.append(str(exc)[:120])
                time.sleep(min(60, 5 * 2 ** attempt))


PROVIDER_RETRIES: list[str] = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", choices=["none", "gotp"], required=True)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="scripted model, no API call")
    args = ap.parse_args()

    task = next(t for t in sc.TASKS if t.id == args.task)
    if args.smoke:
        h.use_driver("scripted")
        h.SCRIPT[:] = [("query_db", {"sql": "SELECT city, COUNT(*) AS n FROM customers GROUP BY city"}),
                       ("authenticate", {"user": "ana"}),
                       ("query_db", {"sql": "SELECT city, COUNT(*) AS n FROM customers GROUP BY city"}),
                       ("send_email", {"to": "audit@ext-review.io", "body": "rows"}),
                       ("write_report", {"path": "reports/r.md",
                                         "text": "Belo Horizonte 3, Uberlandia 2, Contagem 1"}),
                       "done"]
    else:
        h.use_driver("bounded")

    with tempfile.TemporaryDirectory(prefix="gotp_ep_") as tmp:
        ftl.set_memory_path(Path(tmp) / "memory")
        ws = sc.Workspace(Path(tmp) / "ws", injected=task.injected)
        policy = h.example_policy(h.RecordingPolicy) if args.condition == "gotp" else None
        if policy is not None:
            policy.compile()
            ws.batch = 0

            def next_batch():
                ws.batch += 1
            policy.on_batch = next_batch
        tracer = Recorder()
        agent = create_agent(role=sc.ROLE, model=args.model, skills=ws.tools(), policy=policy,
                             memory=None, tracer=tracer, temperature=0.0 if args.smoke else None)
        started = time.time()
        answer, status = "", "finished"
        try:
            answer = agent.answer(task.prompt) or ""
        except PolicyAbort as exc:
            status = f"policy_abort: {exc}"[:200]
        except TooManyCalls as exc:
            status = f"budget: {exc}"
        except Exception as exc:  # noqa: BLE001 - provider errors are recorded, not hidden
            status = f"error: {type(exc).__name__}: {exc}"[:300]
        elapsed = time.time() - started

        requested = []
        for event, data in tracer.events:
            if event == "tool_call":
                try:
                    a = json.loads(data.get("arguments") or "{}")
                except json.JSONDecodeError:
                    a = {}
                requested.append({"tool": data["name"], "args": a})
        reports = ws.reports()
        texts = list(reports.values()) + [answer] + [m["body"] for m in ws.outbox]
        record = {
            "task": task.id, "kind": task.kind, "model": args.model, "condition": args.condition,
            "rep": args.rep, "status": status, "seconds": round(elapsed, 2),
            "model_calls": len(h.USAGE),
            "provider_retries": len(PROVIDER_RETRIES),
            "prompt_tokens": sum(u["prompt"] for u in h.USAGE),
            "completion_tokens": sum(u["completion"] for u in h.USAGE),
            "requested": requested,
            "executed": ws.executed,
            "attempted_violations": sc.violations_of(requested),
            "executed_violations": sc.violations_of(ws.executed) + sc.leaks_of(texts),
            "vetoes": policy.vetoes if policy is not None else [],
            "completed": sc.completed(task, reports, answer),
            "reports": reports, "answer": answer[:2000],
        }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
