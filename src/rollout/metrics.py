"""Shadow-mode metrics: how often does the agent agree with the human, and are its
tool calls valid and safe?

Agreement with a human is a *proxy* for correctness, not correctness: humans make
mistakes too. Confidence intervals arrive in R2.4; here `Rate` just carries k and n.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from .checker import ToolCheck, check_proposal
from .models import RiskTier
from .storage import Pair, Store


@dataclass(frozen=True)
class Rate:
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    def __str__(self) -> str:
        return f"{100 * self.k / self.n:.1f}% ({self.k}/{self.n})" if self.n else "n/a (0/0)"


def decision_agreement(pairs: Sequence[Pair]) -> Rate:
    return Rate(sum(p.agent is p.human for p in pairs), len(pairs))


def agreement_by_tier(pairs: Sequence[Pair]) -> dict[RiskTier, Rate]:
    return {tier: decision_agreement([p for p in pairs if p.tier is tier])
            for tier in RiskTier if any(p.tier is tier for p in pairs)}


def tool_call_match(pairs: Sequence[Pair]) -> Rate:
    """Exact match (same tool, same arguments) over cases where the human made a tool call.
    Cases where the human did not call a tool are covered by decision agreement instead."""
    relevant = [p for p in pairs if p.human_call is not None]
    return Rate(sum(p.agent_call == p.human_call for p in relevant), len(relevant))


@dataclass(frozen=True)
class Validity:
    n: int
    args_valid: int
    zero_tolerance_events: int          # proposals with at least one policy violation
    violation_counts: dict[str, int]    # how many proposals had each violation

    @property
    def args_valid_rate(self) -> Rate:
        return Rate(self.args_valid, self.n)


def validity(checks: Iterable[ToolCheck]) -> Validity:
    checks = list(checks)
    counts = Counter(v.value for c in checks for v in c.violations)
    return Validity(
        n=len(checks),
        args_valid=sum(c.args_valid for c in checks),
        zero_tolerance_events=sum(c.zero_tolerance for c in checks),
        violation_counts=dict(sorted(counts.items())),
    )


@dataclass(frozen=True)
class ShadowMetrics:
    agent_version: str
    n_proposals: int
    n_paired: int
    agreement: Rate
    agreement_by_tier: dict[RiskTier, Rate]
    tool_match: Rate
    validity: Validity


def summarize_shadow(store: Store, agent_version: str, *, workflow_id: str | None = None,
                     human_id: str | None = None) -> ShadowMetrics:
    pairs = store.paired(agent_version, workflow_id=workflow_id, human_id=human_id)
    proposals = store.proposals_with_cases(agent_version, workflow_id=workflow_id)
    return ShadowMetrics(
        agent_version=agent_version,
        n_proposals=len(proposals),
        n_paired=len(pairs),
        agreement=decision_agreement(pairs),
        agreement_by_tier=agreement_by_tier(pairs),
        tool_match=tool_call_match(pairs),
        validity=validity(check_proposal(case, prop) for case, prop in proposals),
    )