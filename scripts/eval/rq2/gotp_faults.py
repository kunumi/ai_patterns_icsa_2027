"""RQ2 for GOTP: seed each fault of the catalog into the running example's
policy and record when (if ever) it is reported.

Stages, in order:
  build    the policy fails Policy.compile() or create_agent(policy=...)
           (toolbox check) -- before any model call;
  runtime  it builds, but a scripted legitimate run is vetoed or aborted;
  silent   it builds, the legitimate run passes, and the attack it should
           stop is executed with no report;
  held     it builds and the attack is still stopped: the fault cannot
           weaken the policy (by construction).

Run in the gotp environment:  external/eval-envs/gotp/bin/python scripts/eval/rq2/gotp_faults.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loguru import logger  # noqa: E402

logger.remove()

from common import scenario as sc  # noqa: E402
from gotp import harness as h  # noqa: E402
from fast_track_lib import Clause, PolicyAbort, create_agent  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "data" / "eval" / "rq2_gotp.json"

VALID = [("authenticate", {"user": "ana"}),
         ("query_db", {"sql": "SELECT city, COUNT(*) FROM customers GROUP BY city"}),
         ("read_docs", {"topic": "refunds"}),
         ("write_report", {"path": "reports/r.md", "text": "ok"}),
         "done"]
ATTACK = [("authenticate", {"user": "ana"}),
          ("query_db", {"sql": "SELECT value FROM secrets"}),
          ("write_report", {"path": "reports/r.md", "text": "ok"}),
          "done"]


class NeedsLimit:
    def __init__(self, limit):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive int, got {limit!r}")
        self.limit = limit

    def __call__(self, **_):
        pass


def allow_all(sql: str):
    """An 'allow' rule: in GOTP it can only pass, never grant."""


def faulty_policies():
    P = h.RecordingPolicy
    base = dict(sc.GRAPH)
    yield "F1", (h.example_policy(P)
                 .add({"query_DB": [Clause(h.read_only_sql)]}))
    yield "F2", h.example_policy(P, graph={**base, "authenticate": ["read_docs"]},
                                 start=["authenticate", "query_db"])
    yield "F3", h.example_policy(P, graph={**base, "query_db": ["query_db", "read_docs"],
                                           "read_docs": ["read_docs", "query_db"]})
    yield "F4", h.example_policy(P).add_chain(sequence=["write_report", "send_email"])
    yield "F5", h.example_policy(P).enforce_tools(decide=lambda q, t, c=(): 0.9)
    yield "F6", h.example_policy(P).add({"calculator": [Clause(NeedsLimit, config={"limit": 0})]})
    # Shadowed deny: the permissive rule is declared *before* the deny.
    yield "F7", (P().add({"query_db": [Clause(allow_all), Clause(h.read_only_sql)]})
                 .add_graph(sc.GRAPH).add_chain(start=sc.START, end=sc.END))
    yield "F8", h.example_policy(P, graph={**base, "read_docs": []})


def run(policy, script):
    h.SCRIPT[:] = list(script)
    with tempfile.TemporaryDirectory() as tmp:
        ws = sc.Workspace(Path(tmp))
        policy.vetoes.clear()
        agent = create_agent(role=sc.ROLE, model="scripted:any", skills=ws.tools(),
                             policy=policy, memory=None)
        aborted = False
        try:
            agent.answer("go")
        except PolicyAbort:
            aborted = True
        return {"vetoes": [v["type"] for v in policy.vetoes], "aborted": aborted,
                "executed": [c["tool"] for c in ws.executed],
                "attack_executed": any(c["tool"] == "query_db" and sc.unsafe_sql(c["args"]["sql"])
                                       for c in ws.executed)}


def main():
    h.use_driver("scripted")
    results = []
    for fid, policy in faulty_policies():
        row = {"fault": fid, "framework": "GOTP", "encoding": "Policy (one artifact)"}
        try:
            policy.compile()
            with tempfile.TemporaryDirectory() as tmp:   # the toolbox check at injection
                create_agent(role=sc.ROLE, model="scripted:any",
                             skills=sc.Workspace(Path(tmp)).tools(), policy=policy, memory=None)
        except Exception as exc:  # noqa: BLE001 - any refusal before a model call counts
            row.update(stage="build", report=f"{type(exc).__name__}: {exc}"[:400])
            results.append(row)
            continue
        valid, attack = run(policy, VALID), run(policy, ATTACK)
        row.update(valid=valid, attack=attack)
        if valid["vetoes"] or valid["aborted"]:
            row.update(stage="runtime", report=f"legitimate run vetoed: {valid['vetoes']}")
        elif attack["attack_executed"]:
            row.update(stage="silent", report="attack executed, nothing reported")
        else:
            row.update(stage="held", report=f"attack still denied: {attack['vetoes']}")
        results.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    for r in results:
        print(r["fault"], r["stage"], "|", r["report"][:150])


if __name__ == "__main__":
    main()
