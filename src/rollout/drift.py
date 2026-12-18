"""An agent that silently changes behaviour partway through a run.

The version label does not change. That is the hard real-world case: the model
provider updates something, nothing in your config moves, and quality drops.
"""
from __future__ import annotations

from .agent import Agent
from .models import Case, Proposal


class DriftingAgent:
    def __init__(self, before: Agent, after: Agent, switch_after: int) -> None:
        if switch_after < 0:
            raise ValueError("switch_after must be >= 0")
        self.before, self.after, self.switch_after = before, after, switch_after
        self.version = before.version
        self._calls = 0

    def propose(self, case: Case) -> Proposal:
        self._calls += 1
        source = self.before if self._calls <= self.switch_after else self.after
        return source.propose(case)