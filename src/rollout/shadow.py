"""Shadow mode: the agent proposes silently, humans decide, nothing executes.

Everything is written in one transaction, so a failed run leaves the database untouched.
"""
from __future__ import annotations

from .agent import Agent
from .generator import CaseGenerator
from .humans import SimulatedHuman
from .storage import Store


def run_shadow(store: Store, agent: Agent, human: SimulatedHuman, generator: CaseGenerator,
               n: int, workflow_id: str = "refunds") -> int:
    with store.transaction():
        for labeled in generator.cases(n):
            store.add_case(labeled, workflow_id)
            store.log_human_decision(human.decide(labeled))
            # The agent receives only the Case. It never sees truth, difficulty or tier.
            store.log_proposal(agent.propose(labeled.case))
    return n
