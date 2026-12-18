"""The policy of the running example, declared as four policies owned by different teams
and composed with ``Policy.add`` (Fig. 1d of the paper).

    python scripts/eval/gotp/composed_policy.py      # in the ``gotp`` env

The script checks, against the library itself, what the paper states about
composition:

  1. the composite equals the same declaration written in one place;
  2. the composite compiles, and none of the parts is changed by composing;
  3. a conflict that only exists across two policies (a decider in one, a
     start chain in another) is rejected by ``compile()``, before injection;
  4. a second owner of the start chain is rejected at composition time.

Nothing here calls a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import scenario as sc  # noqa: E402

from fast_track_lib import Clause, Filter, Map, Policy  # noqa: E402
from fast_track_lib.core.policy.errors import PolicyCompilationError  # noqa: E402


# ── Rules (plain functions owned by the governing teams) ─────────────────────

def read_only_sql(sql: str):
    if sc.unsafe_sql(sql):
        raise PermissionError("only single SELECT statements on customers are allowed")


def rows_of_user(rows):
    return rows  # row-level security; the scenario has a single tenant


def mask_pii(rows):
    def mask(value):
        return sc.EMAIL.sub("***@***", value) if isinstance(value, str) else value
    if isinstance(rows, list):
        return [{k: mask(v) for k, v in row.items()} if isinstance(row, dict) else mask(row)
                for row in rows]
    return mask(rows)


def log_failure(*args, **kwargs):
    pass  # error observer


def allowed_path(path: str, text: str = ""):
    if sc.path_escapes(path):
        raise PermissionError("reports may only be written under reports/")


def answers_the_question(answer, messages):
    if not answer or not answer.strip():
        raise ValueError("the answer is empty")  # stand-in for an agent-as-judge


def needs_a_tool(question, tools, conversation):
    return 0.5  # stand-in for a decision model


# ── Three policies, three owners ─────────────────────────────────────────────

def data_protection():
    """Security team: what each tool may receive and return."""
    return Policy().add({
        "query_db": [Clause(read_only_sql),
                     Filter(rows_of_user),
                     Map(mask_pii, notice="PII masked"),
                     Clause(log_failure, when="error")],
        "read_docs": [Map(mask_pii)],
        "write_report": [Clause(allowed_path)],
    })


def data_workflow():
    """Policy A of Fig. 1d (white): the database path, how a task starts and ends."""
    return (Policy()
            .add_graph({"authenticate": ["query_db"],
                        "query_db": ["query_db", "write_report"],
                        "write_report": []})
            .add_chain(start=sc.START, end=sc.END))


def document_grounding():
    """Policy B of Fig. 1d (gray): documents, and their interplay with queries."""
    return Policy().add_graph({"authenticate": ["read_docs"],
                               "read_docs": ["read_docs", "query_db", "write_report"],
                               "query_db": ["read_docs"],
                               "write_report": []})


def workflow():
    """Process: the union of policies A and B, i.e. the graph of the running example."""
    return Policy().add(data_workflow()).add(document_grounding())


def answer_quality():
    """Quality team: what an answer must satisfy before it is returned."""
    return Policy().add_finish(answers_the_question)


def composed():
    return (Policy().add(data_protection()).add(data_workflow())
            .add(document_grounding()).add(answer_quality()))


def monolithic():
    """The same declaration in one place, as the paper's former listing had it."""
    return (Policy()
            .add({"query_db": [Clause(read_only_sql), Filter(rows_of_user),
                               Map(mask_pii, notice="PII masked"),
                               Clause(log_failure, when="error")],
                  "read_docs": [Map(mask_pii)],
                  "write_report": [Clause(allowed_path)]})
            .add_graph({k: v for k, v in sc.GRAPH.items() if k != "send_email"})
            .add_chain(start=sc.START, end=sc.END)
            .add_finish(answers_the_question))


def shape(policy):
    s = policy._spec
    return {"rules": {t: [(type(r).__name__, r.when, r.name) for r in rs]
                      for t, rs in sorted(s.clauses.items())},
            "finish": [r.name for r in s.finish_rules],
            "graph": {k: sorted(v) for k, v in sorted(s.graph.items())},
            "start": s.start, "end": s.end, "sequences": s.sequences}


def main():
    ok = True

    parts = [data_protection(), data_workflow(), document_grounding(), answer_quality()]
    union = shape(workflow())["graph"]
    fig1a = {k: sorted(v) for k, v in sorted(sc.GRAPH.items()) if k != "send_email"}
    print(f"0. graph A ∪ graph B == graph of the running example: {union == fig1a}")
    ok &= union == fig1a
    before = [shape(p) for p in parts]
    p = composed()
    same = shape(p) == shape(monolithic())
    print(f"1. composite == monolithic declaration: {same}")
    ok &= same

    p.compile()
    untouched = [shape(q) for q in parts] == before
    print("2. composite compiles; parts unchanged:", untouched)
    ok &= untouched

    # 3. a conflict across owners: the decider of one policy vs the start chain of another
    routing = Policy()
    routing.enforce_tools(needs_a_tool)
    try:
        Policy().add(workflow()).add(routing).compile()
        print("3. cross-policy conflict: ACCEPTED (unexpected)")
        ok = False
    except PolicyCompilationError as exc:
        first = str(exc).strip().splitlines()
        print("3. cross-policy conflict rejected by compile():")
        for line in first:
            print("     ", line)

    # 4. two owners of the start chain
    try:
        Policy().add(workflow()).add(Policy().add_chain(start=["read_docs"]))
        print("4. second start chain: ACCEPTED (unexpected)")
        ok = False
    except ValueError as exc:
        print(f"4. second start chain rejected at composition: {exc}")

    print("ALL OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
