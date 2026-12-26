"""Backtest: run an agent over historical cases and see how it would have fared.

Only what real history contains is used: the case and the human's recorded decision. So
every number here is agreement with humans, never accuracy (humans make mistakes), and only
the Shadow to Co-Pilot gate can be evaluated, because history has no reviewer, holdback or
audit evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .agent import Agent
from .cases_io import HistoricalCase
from .checker import check_proposal
from .controller import GateConfig, Observation, StageController
from .metrics import Rate, Validity, agreement_by_tier, decision_agreement, tool_call_match, validity
from .models import RiskTier
from .policy import assign_tier, tool_call_for
from .stats import wilson_interval, zero_event_upper_bound
from .storage import Pair


@dataclass(frozen=True)
class BacktestResult:
    agent_version: str
    n: int
    agreement: Rate
    by_tier: dict[RiskTier, Rate]
    tool_match: Rate
    validity: Validity
    controller: StageController
    p95_latency_ms: float | None
    mean_cost_usd: float
    total_cost_usd: float
    parse_failures: int | None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def run_backtest(history: list[HistoricalCase], agent: Agent, gates: GateConfig = GateConfig()) -> BacktestResult:
    pairs: list[Pair] = []
    checks, latencies, costs = [], [], []
    controller = StageController(gates)
    for index, row in enumerate(history, start=1):
        proposal = agent.propose(row.case)               # the agent sees only the case
        tier = assign_tier(row.case)
        check = check_proposal(row.case, proposal)
        pairs.append(Pair(row.case.case_id, tier, proposal.decision, row.human_decision,
                          proposal.tool_call, tool_call_for(row.case, row.human_decision)))
        checks.append(check)
        latencies.append(proposal.latency_ms)
        costs.append(proposal.cost_usd)
        controller.observe(Observation(index, tier, proposal.decision is row.human_decision,
                                       check.zero_tolerance))
    return BacktestResult(
        agent_version=agent.version, n=len(history), agreement=decision_agreement(pairs),
        by_tier=agreement_by_tier(pairs), tool_match=tool_call_match(pairs), validity=validity(checks),
        controller=controller, p95_latency_ms=_p95(latencies), mean_cost_usd=sum(costs) / len(costs),
        total_cost_usd=sum(costs), parse_failures=getattr(agent, "parse_failures", None))


def _rate_line(label: str, rate: Rate) -> str:
    if not rate.n:
        return f"  {label}: n/a"
    lo, hi = wilson_interval(rate.k, rate.n)
    return f"  {label}: {rate}, 95% CI {100 * lo:.1f}% to {100 * hi:.1f}%"


def format_backtest(r: BacktestResult) -> str:
    v = r.validity
    lines = [f"backtest: {r.n} historical cases, agent {r.agent_version}", "",
             "agreement with the humans' recorded decisions (a proxy for quality, not accuracy)",
             _rate_line("overall", r.agreement)]
    for tier, rate in r.by_tier.items():
        lines.append(_rate_line(f"tier{int(tier)}", rate))
    lines += ["", "tool calls",
              _rate_line("exact match where the human approved", r.tool_match),
              f"  argument-valid proposals: {v.args_valid}/{v.n}"]
    if v.zero_tolerance_events == 0:
        lines.append(f"  zero-tolerance events: 0 in {v.n} cases; violation rate below "
                     f"{100 * zero_event_upper_bound(v.n):.2f}% at 95% confidence (not proof of safety)")
    else:
        lines.append(f"  zero-tolerance events: {v.zero_tolerance_events} {v.violation_counts}")
    if r.parse_failures is not None:
        lines.append(f"  unparseable model replies (escalated): {r.parse_failures}")
    p95 = "n/a" if r.p95_latency_ms is None else f"{r.p95_latency_ms:.0f} ms"
    lines.append(f"  p95 latency {p95}; mean cost ${r.mean_cost_usd:.4f} per case, ${r.total_cost_usd:.4f} total")
    lines += ["", "what the stage controller would have decided on this history",
              "(Shadow evidence only: history has no reviewer, holdback or audit data)"]
    for tier in RiskTier:
        s = r.controller.status(tier)
        moves = [t for t in r.controller.transitions if t.tier is tier]
        if moves:
            tail = "; ".join(f"{t.from_stage.value} -> {t.to_stage.value} at case {t.index}" for t in moves)
            lines.append(f"  tier{int(tier)}: {tail}")
        else:
            lines.append(f"  tier{int(tier)}: stays {s.stage.value}")
        for blocker in s.blockers if not moves or moves[-1].to_stage.value == "shadow" else ():
            lines.append(f"         blocked: {blocker}")
    return "\n".join(lines)