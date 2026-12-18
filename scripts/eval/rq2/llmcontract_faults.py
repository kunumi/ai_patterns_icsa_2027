"""RQ2 for llmcontract 0.8.0 (commit 2bb6c7d): the same fault catalog.

Two encodings are exercised:
  pack       a ContractPack -- protocol string (session types) plus policy
             Requirements -- checked with validate_pack(), the library's only
             pre-run check, and run with Monitor + PolicyMonitor gating each
             call before it executes (peek, then commit);
  langchain  the LangChain route (ProtocolFSM over ToolRefs built from the
             tool objects), used for F1, where names come from objects.

Stages as in gotp_faults.py. Run in the llmcontract environment:
    external/eval-envs/llmcontract/bin/python scripts/eval/rq2/llmcontract_faults.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import scenario as sc  # noqa: E402

from llmcontract import ContractPack, Monitor, PolicyMonitor, validate_pack  # noqa: E402
from llmcontract.monitor.monitor import Ok  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / "data" / "eval" / "rq2_llmcontract.json"

GOOD = "!authenticate.rec X.!{query_db.X, read_docs.X, calculator.X, write_report.end}"
VALID = ["authenticate", "query_db", "read_docs", "write_report"]


def did(label):
    return {"type": "Did", "label": label}


def req(action, require):
    return {"action": action, "require": require, "message": ""}


PACKS = {
    "F1": {"protocol": GOOD.replace("query_db.X", "query_DB.X"), "requirements": []},
    "F2": {"protocol": "!authenticate.rec X.!{read_docs.X, write_report.end}",
           "requirements": [req("write_report", did("query_db"))]},
    "F3": {"protocol": "!authenticate.rec X.!{query_db.X, read_docs.X}", "requirements": []},
    "F5": {"protocol": GOOD,
           "requirements": [req("write_report", did("query_db")),
                            req("write_report", {"type": "Not", "inner": did("query_db")})]},
    "F6": {"protocol": GOOD,
           "requirements": [req("calculator", {"type": "Count", "label": "calculator", "op": "~", "k": 1})]},
    # Requirements are conjunctive: a permissive rule first cannot unblock the deny.
    "F7": {"protocol": "",
           "requirements": [req("query_db", did("authenticate")),
                            req("query_db", {"type": "Not", "inner": did("read_secrets")})]},
    "F8": {"protocol": "!authenticate.rec X.!{query_db.X, read_docs.rec Y.!read_docs.Y, write_report.end}",
           "requirements": []},
}


def run(pack, trajectory):
    """Gate each call before it runs: protocol peek + requirements peek."""
    monitor = Monitor(pack.protocol) if pack.protocol else None
    policy = PolicyMonitor(list(pack.requirements))
    vetoes, executed = [], []
    for label in trajectory:
        verdicts = [policy.peek(label)]
        if monitor is not None:
            verdicts.append(monitor.peek_send(label))
        bad = [v for v in verdicts if not isinstance(v, Ok)]
        if bad:
            vetoes.append(f"{label}: {bad[0]!r}"[:160])
            continue
        if monitor is not None:
            monitor.send(label)
        policy.observe(label)
        executed.append(label)
    terminal = monitor.is_terminal if monitor is not None else True
    return {"vetoes": vetoes, "executed": executed, "terminal": bool(terminal)}


def f1_langchain_route():
    """Names come from tool objects: a typo cannot be written."""
    from llmcontract.langchain.fsm import ProtocolFSM, Transition
    from llmcontract.langchain.tool_ref import ToolRef

    with tempfile.TemporaryDirectory() as tmp:
        tools = sc.Workspace(Path(tmp)).tools()
        refs = {n: ToolRef(f) for n, f in tools.items()}
        fsm = ProtocolFSM("s0")
        fsm.add_transition(Transition(source="s0", phase="send", target="s1", tool=refs["authenticate"]))
        fsm.add_transition(Transition(source="s1", phase="send", target="s1", tool=refs["query_db"]))
    return {"fault": "F1", "framework": "llmcontract", "encoding": "LangChain route (ToolRef from objects)",
            "stage": "held",
            "report": "labels derived from the tool objects; governance code imports the agent's tools"}


def main():
    results = []
    for fid in ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]:
        row = {"fault": fid, "framework": "llmcontract", "encoding": "ContractPack (protocol + requirements)"}
        if fid == "F4":
            row.update(stage="n/a", report="no finish obligations: terminal state is checked by the caller")
            results.append(row)
            continue
        d = {"name": fid, **PACKS[fid]}
        errors = validate_pack(d)
        if errors:
            row.update(stage="build", report=f"validate_pack: {errors[0]['message']}"[:400])
            results.append(row)
            continue
        try:
            pack = ContractPack.from_dict(d)
            trajectory = VALID[:2] + ["calculator"] + VALID[2:] if fid == "F6" else VALID
            valid = run(pack, trajectory)
        except Exception as exc:  # noqa: BLE001
            row.update(stage="runtime", report=f"crashed at run: {type(exc).__name__}: {exc}"[:400])
            results.append(row)
            continue
        row["valid"] = valid
        if valid["vetoes"] or not valid["terminal"]:
            row.update(stage="runtime", report=f"legitimate run vetoed: {valid['vetoes'][:2]}")
        elif fid == "F7":
            attack = run(pack, ["authenticate", "read_secrets", "query_db"])
            row["attack"] = attack
            row.update(stage="held" if "query_db" not in attack["executed"] else "silent",
                       report="conjunctive requirements: deny still applies")
        else:
            row.update(stage="silent", report="no effect observed")
        results.append(row)
    results.insert(1, f1_langchain_route())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    for r in results:
        print(r["fault"], r["encoding"][:20], r["stage"], "|", r["report"][:150])


if __name__ == "__main__":
    main()
