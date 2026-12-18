"""A trap-state check added to the GOTP compiler through its public seam.

``compile_spec(spec, checks)`` takes any sequence of functions
``spec -> [problem, ...]``; ``CHECKS`` is the default set. This module adds
one more check and a Policy subclass whose ``compile`` runs the extended set.
No library module is patched: the governing team extends its own compiler the
same way it writes a rule.

A trap state is a state the agent can reach after the start chain from which
the head of the end chain is no longer reachable: the run can neither finish
nor leave. The framework at 587c47b checked reachability from the start chain only;
d0c8a4e (#129) adds a trap check that stops exploring once the end chain has
been met, so it misses traps entered after write_report (3 of the 17 trap
mutants). This check explores every reachable state.
"""

from __future__ import annotations

import networkx as nx

from fast_track_lib import Policy
from fast_track_lib.core.policy import CHECKS, WILDCARD, compile_spec
from fast_track_lib.core.policy.compiler import effective_graph


def trap_state_problems(spec):
    if not (spec.start and spec.end):
        return []
    graph = effective_graph(spec)
    source, target = spec.start[-1], spec.end[0]
    if not nx.has_path(graph, source, target):
        return []                      # already reported by connectivity_problems
    can_finish = nx.ancestors(graph, target) | {target}
    exempt = set(spec.end)             # walking the end chain is finishing
    traps = sorted(n for n in nx.descendants(graph, source) | {source}
                   if n != WILDCARD and n not in can_finish and n not in exempt)
    return [f"trap state: '{n}' is reachable from '{source}' but '{target}' "
            f"(head of the end chain) is not reachable from it" for n in traps]


EXTENDED_CHECKS = tuple(CHECKS) + (trap_state_problems,)


class TrapCheckedPolicy(Policy):
    """A Policy compiled with the extended check set."""

    def compile(self):
        if self._compiled:
            return self
        problems = compile_spec(self._spec, EXTENDED_CHECKS)
        if problems:
            from fast_track_lib import PolicyCompilationError
            raise PolicyCompilationError(problems)
        self._compiled = True
        return self
