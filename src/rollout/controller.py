"""Stage controller: turns evidence into promote / hold / demote decisions.

Stage is tracked per risk tier, because an agent can be trusted with small refunds
long before large ones. Stages: SHADOW -> CO-PILOT -> CANARY -> AUTONOMOUS.

  Shadow -> Co-Pilot   (checked at planned looks, every `look_every` cases)
        n >= min_n  AND  Wilson lower bound on agreement >= target_lower
        AND  `clean_window` consecutive cases with no zero-tolerance event
  Co-Pilot -> Canary   (same planned looks), all of:
        >= cp_min_reviewed genuine drafts reviewed, Wilson lower bound on the
        approval-without-edit rate >= cp_unedited_target, mean edit distance <= cp_max_mean_edit
        >= cp_min_seeded seeded bad drafts reviewed AND Wilson lower bound on the catch rate
        >= cp_catch_target  (a reviewer who rubber-stamps cannot get a tier promoted)
  Canary -> Autonomous (same planned looks), all of:
        >= ca_min_audited audits with the Wilson UPPER bound on the audit error rate within
        ca_audit_error_budget; >= ca_min_agent agent-handled and >= ca_min_holdback holdback
        cases with the Newcombe upper bound on (agent bad-outcome rate - holdback bad-outcome
        rate) within ca_margin; p95 latency and mean cost within budget
  Demotion:
        any zero-tolerance event      -> every promoted tier drops to SHADOW, immediately
        agreement clearly below the bar -> that tier drops to SHADOW: over the last
        `demote_window` cases, the Wilson UPPER bound is below `demote_floor`
        audit errors clearly over budget (Canary/Autonomous): over the last `ca_audit_window`
        audits the Wilson LOWER bound on the error rate is above the budget
  Tiers in `capped_tiers` (tier 2) never leave SHADOW: they are always human.

Evidence restarts on every stage change: each stage must earn its own record.

Known limitation, stated in the README: looking at a confidence interval repeatedly and
promoting the first time it clears the bar inflates the false-promotion rate. Planned looks
limit the damage; the Monte Carlo evaluation measures it; a sequential test would control it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from .models import RiskTier
from .stats import newcombe_difference, wilson_interval


class Stage(str, Enum):
    SHADOW = "shadow"
    COPILOT = "co-pilot"
    CANARY = "canary"
    AUTONOMOUS = "autonomous"


NEXT_STAGE = {Stage.SHADOW: Stage.COPILOT, Stage.COPILOT: Stage.CANARY,
              Stage.CANARY: Stage.AUTONOMOUS}


@dataclass(frozen=True)
class GateConfig:
    min_n: int = 200
    target_lower: float = 0.75
    clean_window: int = 300
    demote_window: int = 100
    demote_floor: float = 0.75
    look_every: int = 50
    capped_tiers: tuple[RiskTier, ...] = (RiskTier.TIER2,)
    # Co-Pilot -> Canary
    cp_min_reviewed: int = 100
    cp_unedited_target: float = 0.75
    cp_max_mean_edit: float = 0.75
    cp_min_seeded: int = 25
    cp_catch_target: float = 0.80
    # Canary -> Autonomous
    ca_min_agent: int = 60
    ca_min_holdback: int = 60
    ca_min_audited: int = 60
    ca_audit_error_budget: float = 0.20
    ca_audit_window: int = 50
    ca_margin: float = 0.10
    ca_p95_latency_ms: float = 500.0
    ca_max_mean_cost_usd: float = 0.05

    def __post_init__(self) -> None:
        if min(self.min_n, self.clean_window, self.demote_window, self.look_every,
               self.cp_min_reviewed, self.cp_min_seeded, self.ca_min_agent, self.ca_min_holdback,
               self.ca_min_audited, self.ca_audit_window) <= 0:
            raise ValueError("sample sizes and windows must be positive")
        for x in (self.target_lower, self.demote_floor, self.cp_unedited_target, self.cp_catch_target,
                  self.ca_audit_error_budget, self.ca_margin):
            if not 0.0 < x < 1.0:
                raise ValueError("targets, floors and budgets must be in (0, 1)")
        if min(self.cp_max_mean_edit, self.ca_p95_latency_ms, self.ca_max_mean_cost_usd) <= 0:
            raise ValueError("edit, latency and cost caps must be positive")


@dataclass(frozen=True)
class ReviewSignal:
    """What a Co-Pilot review tells the controller."""

    seeded: bool = False          # a seeded bad draft, not the agent's real proposal
    unedited: bool = True         # approved exactly as drafted (for a seeded draft: it was MISSED)
    edit_distance: int = 0


@dataclass(frozen=True)
class CanarySignal:
    """What a Canary/Autonomous case tells the controller.

    arm: "agent" (the agent acted), "holdback" (randomized: a human decided) or
    "fallback" (the agent was meant to act but the executor refused, so a human decided;
    belongs to neither comparison group)."""

    arm: str
    audited: bool = False
    audit_error: bool = False
    bad_outcome: bool = False      # downstream signal: reopened, reversed or complained about
    latency_ms: float = 0.0
    cost_usd: float = 0.0


@dataclass(frozen=True)
class Observation:
    """What the controller learns from one handled case."""

    index: int                # 1-based position in the stream
    tier: RiskTier
    agree: bool | None        # agent decision == a human's decision; None if no human judged it
    zero_tolerance: bool      # a policy violation was found in the proposal
    review: ReviewSignal | None = None   # present only in Co-Pilot runs
    canary: CanarySignal | None = None   # present only in Canary/Autonomous runs


@dataclass(frozen=True)
class Transition:
    index: int
    tier: RiskTier
    from_stage: Stage
    to_stage: Stage
    reason: str
    snapshot: dict = field(default_factory=dict)


@dataclass(frozen=True)
class GateStatus:
    tier: RiskTier
    stage: Stage
    n: int
    k: int
    lower: float
    upper: float
    clean_run: int
    blockers: tuple[str, ...]
    reviewed: int = 0                 # Co-Pilot: genuine drafts reviewed
    unedited: int = 0                 # ... of which approved as drafted
    mean_edit: float | None = None
    seeded: int = 0                   # Co-Pilot: seeded bad drafts reviewed
    caught: int = 0                   # ... of which the reviewer caught
    agent_n: int = 0                  # Canary: agent-handled cases
    agent_bad: int = 0                # ... with a bad downstream outcome
    holdback_n: int = 0               # Canary: randomized holdback cases (humans decided)
    holdback_bad: int = 0
    audited: int = 0
    audit_errors: int = 0
    p95_latency_ms: float | None = None
    mean_cost_usd: float | None = None


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


class StageController:
    def __init__(self, gates: GateConfig = GateConfig()) -> None:
        self.gates = gates
        self.stages = {t: Stage.SHADOW for t in RiskTier}
        self._n = {t: 0 for t in RiskTier}
        self._k = {t: 0 for t in RiskTier}
        self._recent = {t: deque(maxlen=gates.demote_window) for t in RiskTier}
        self._cp_n = {t: 0 for t in RiskTier}
        self._cp_k = {t: 0 for t in RiskTier}
        self._cp_edit = {t: 0 for t in RiskTier}
        self._seed_n = {t: 0 for t in RiskTier}
        self._seed_k = {t: 0 for t in RiskTier}
        self._ag_n = {t: 0 for t in RiskTier}
        self._ag_bad = {t: 0 for t in RiskTier}
        self._ho_n = {t: 0 for t in RiskTier}
        self._ho_bad = {t: 0 for t in RiskTier}
        self._aud_n = {t: 0 for t in RiskTier}
        self._aud_err = {t: 0 for t in RiskTier}
        self._lat: dict[RiskTier, list[float]] = {t: [] for t in RiskTier}
        self._cost = {t: 0.0 for t in RiskTier}
        self._recent_audit = {t: deque(maxlen=gates.ca_audit_window) for t in RiskTier}
        self._clean_run = 0
        self.killed = False
        self.transitions: list[Transition] = []

    # -- operator controls --------------------------------------------------------
    def kill(self, index: int, reason: str = "manual kill switch") -> list[Transition]:
        """Emergency stop: every promoted tier drops to SHADOW and promotions stay frozen
        until `resume()`. Demotion skips stages, like any safety event."""
        self.killed = True
        out = [self._move(index, tier, Stage.SHADOW, f"{reason} at case {index}", self._snapshot(tier))
               for tier in RiskTier if self.stages[tier] is not Stage.SHADOW]
        self.transitions += out
        return out

    def resume(self) -> None:
        self.killed = False

    # -- feeding evidence -------------------------------------------------------
    def observe(self, obs: Observation) -> list[Transition]:
        t, rv = obs.tier, obs.review
        new: list[Transition] = []
        if rv is not None and rv.seeded:
            # A seeded bad draft tests the reviewer, not the agent: it never touches
            # agreement evidence or the clean run.
            self._seed_n[t] += 1
            self._seed_k[t] += int(not rv.unedited)
        else:
            if obs.agree is not None:
                self._n[t] += 1
                self._k[t] += int(obs.agree)
                self._recent[t].append(obs.agree)
            if rv is not None:
                self._cp_n[t] += 1
                self._cp_k[t] += int(rv.unedited)
                self._cp_edit[t] += rv.edit_distance
            if obs.canary is not None:
                self._count_canary(t, obs.canary)
            if obs.zero_tolerance:
                self._clean_run = 0
                new += self._demote_all(obs.index)
            else:
                self._clean_run += 1
        if obs.index % self.gates.look_every == 0:
            new += self._planned_look(obs.index)
        self.transitions += new
        return new

    # -- reporting --------------------------------------------------------------
    def status(self, tier: RiskTier) -> GateStatus:
        g = self.gates
        n, k = self._n[tier], self._k[tier]
        lo, hi = wilson_interval(k, n)
        stage = self.stages[tier]
        cp_n = self._cp_n[tier]
        blockers: list[str] = []
        if self.killed:
            blockers.append("kill switch engaged: promotions are frozen until resumed")
        if tier in g.capped_tiers:
            blockers.append("tier capped at shadow (always handled by humans)")
        elif stage is Stage.SHADOW:
            if n < g.min_n:
                blockers.append(f"needs n >= {g.min_n} (have {n})")
            elif lo < g.target_lower:
                blockers.append(f"agreement lower bound {lo:.3f} < target {g.target_lower:.2f}")
            if self._clean_run < g.clean_window:
                blockers.append(f"needs {g.clean_window} clean cases in a row (have {self._clean_run})")
        elif stage is Stage.COPILOT:
            blockers += self._copilot_blockers(tier)
        elif stage is Stage.CANARY:
            blockers += self._canary_blockers(tier)
        else:
            blockers.append(f"{stage.value} is the final stage")
        return GateStatus(
            tier, stage, n, k, lo, hi, self._clean_run, tuple(blockers),
            reviewed=cp_n, unedited=self._cp_k[tier],
            mean_edit=(self._cp_edit[tier] / cp_n if cp_n else None),
            seeded=self._seed_n[tier], caught=self._seed_k[tier],
            agent_n=self._ag_n[tier], agent_bad=self._ag_bad[tier],
            holdback_n=self._ho_n[tier], holdback_bad=self._ho_bad[tier],
            audited=self._aud_n[tier], audit_errors=self._aud_err[tier],
            p95_latency_ms=_p95(self._lat[tier]),
            mean_cost_usd=(self._cost[tier] / self._ag_n[tier] if self._ag_n[tier] else None))

    # -- internals --------------------------------------------------------------
    def _copilot_blockers(self, tier: RiskTier) -> list[str]:
        g = self.gates
        cp_n, cp_k = self._cp_n[tier], self._cp_k[tier]
        seed_n, seed_k = self._seed_n[tier], self._seed_k[tier]
        out: list[str] = []
        if cp_n < g.cp_min_reviewed:
            out.append(f"needs >= {g.cp_min_reviewed} reviewed drafts (have {cp_n})")
        else:
            lo_u, _ = wilson_interval(cp_k, cp_n)
            if lo_u < g.cp_unedited_target:
                out.append(f"approval-without-edit lower bound {lo_u:.3f} < target "
                           f"{g.cp_unedited_target:.2f}")
            mean_edit = self._cp_edit[tier] / cp_n
            if mean_edit > g.cp_max_mean_edit:
                out.append(f"mean edit distance {mean_edit:.2f} > cap {g.cp_max_mean_edit:.2f}")
        if seed_n < g.cp_min_seeded:
            out.append(f"needs >= {g.cp_min_seeded} seeded bad drafts reviewed (have {seed_n})")
        else:
            lo_c, _ = wilson_interval(seed_k, seed_n)
            if lo_c < g.cp_catch_target:
                out.append(f"reviewers caught {seed_k}/{seed_n} seeded bad drafts (lower bound "
                           f"{lo_c:.3f} < target {g.cp_catch_target:.2f}); possible rubber-stamping")
        return out

    def _count_canary(self, t: RiskTier, cs: CanarySignal) -> None:
        if cs.arm == "agent":
            self._ag_n[t] += 1
            self._ag_bad[t] += int(cs.bad_outcome)
            self._lat[t].append(cs.latency_ms)
            self._cost[t] += cs.cost_usd
            if cs.audited:
                self._aud_n[t] += 1
                self._aud_err[t] += int(cs.audit_error)
                self._recent_audit[t].append(cs.audit_error)
        elif cs.arm == "holdback":
            self._ho_n[t] += 1
            self._ho_bad[t] += int(cs.bad_outcome)
        # "fallback": the executor refused and a human decided; in neither comparison group

    def _canary_blockers(self, tier: RiskTier) -> list[str]:
        g = self.gates
        ag_n, ho_n = self._ag_n[tier], self._ho_n[tier]
        aud_n, aud_err = self._aud_n[tier], self._aud_err[tier]
        out: list[str] = []
        if ag_n < g.ca_min_agent:
            out.append(f"needs >= {g.ca_min_agent} agent-handled cases (have {ag_n})")
        if ho_n < g.ca_min_holdback:
            out.append(f"needs >= {g.ca_min_holdback} holdback cases (have {ho_n})")
        if aud_n < g.ca_min_audited:
            out.append(f"needs >= {g.ca_min_audited} audited cases (have {aud_n})")
        else:
            _, hi = wilson_interval(aud_err, aud_n)
            if hi > g.ca_audit_error_budget:
                out.append(f"audit error upper bound {hi:.3f} > budget {g.ca_audit_error_budget:.2f} "
                           f"({aud_err}/{aud_n} audits found an error)")
        if ag_n >= g.ca_min_agent and ho_n >= g.ca_min_holdback:
            _, upper = newcombe_difference(self._ag_bad[tier], ag_n, self._ho_bad[tier], ho_n)
            if upper > g.ca_margin:
                out.append(f"agent bad-outcome rate could exceed the holdback's by up to {upper:+.3f} "
                           f"(margin {g.ca_margin:.2f})")
        if ag_n:
            p95 = _p95(self._lat[tier])
            if p95 > g.ca_p95_latency_ms:
                out.append(f"p95 latency {p95:.0f} ms > budget {g.ca_p95_latency_ms:.0f} ms")
            mean_cost = self._cost[tier] / ag_n
            if mean_cost > g.ca_max_mean_cost_usd:
                out.append(f"mean cost ${mean_cost:.3f} > budget ${g.ca_max_mean_cost_usd:.3f}")
        return out

    def _snapshot(self, tier: RiskTier) -> dict:
        s = self.status(tier)
        return {"n": s.n, "k": s.k, "agreement": _r(s.k / s.n) if s.n else None,
                "lower": _r(s.lower), "upper": _r(s.upper), "clean_run": s.clean_run,
                "target_lower": self.gates.target_lower, "min_n": self.gates.min_n,
                "reviewed": s.reviewed, "unedited": s.unedited, "mean_edit": _r(s.mean_edit),
                "seeded": s.seeded, "caught": s.caught,
                "agent_n": s.agent_n, "agent_bad": s.agent_bad, "holdback_n": s.holdback_n,
                "holdback_bad": s.holdback_bad, "audited": s.audited, "audit_errors": s.audit_errors,
                "p95_latency_ms": _r(s.p95_latency_ms)}

    def _move(self, index: int, tier: RiskTier, to: Stage, reason: str, snapshot: dict) -> Transition:
        tr = Transition(index, tier, self.stages[tier], to, reason, snapshot)
        self.stages[tier] = to
        # Evidence restarts on every stage change: the new stage must earn its own record.
        self._n[tier] = self._k[tier] = 0
        self._cp_n[tier] = self._cp_k[tier] = self._cp_edit[tier] = 0
        self._seed_n[tier] = self._seed_k[tier] = 0
        self._ag_n[tier] = self._ag_bad[tier] = self._ho_n[tier] = self._ho_bad[tier] = 0
        self._aud_n[tier] = self._aud_err[tier] = 0
        self._lat[tier].clear()
        self._cost[tier] = 0.0
        self._recent_audit[tier].clear()
        self._recent[tier].clear()
        return tr

    def _demote_all(self, index: int) -> list[Transition]:
        out = []
        for tier in RiskTier:
            if self.stages[tier] is not Stage.SHADOW:
                out.append(self._move(index, tier, Stage.SHADOW,
                                      f"zero-tolerance event at case {index}: any policy violation "
                                      "demotes every promoted tier",
                                      self._snapshot(tier)))
        return out

    def _planned_look(self, index: int) -> list[Transition]:
        g, out = self.gates, []
        for tier in RiskTier:
            stage = self.stages[tier]
            if stage is Stage.SHADOW:
                s = self.status(tier)
                if not s.blockers:
                    out.append(self._move(
                        index, tier, NEXT_STAGE[stage],
                        f"agreement lower bound {s.lower:.3f} >= target {g.target_lower:.2f} "
                        f"with n={s.n}; {s.clean_run} clean cases (>= {g.clean_window}); "
                        "no zero-tolerance events",
                        self._snapshot(tier)))
            elif stage in (Stage.COPILOT, Stage.CANARY, Stage.AUTONOMOUS):
                demoted = False
                if len(self._recent[tier]) == g.demote_window:
                    k = sum(self._recent[tier])
                    lo, hi = wilson_interval(k, g.demote_window)
                    if hi < g.demote_floor:
                        snap = {"window": g.demote_window, "k": k, "lower": _r(lo), "upper": _r(hi),
                                "demote_floor": g.demote_floor}
                        out.append(self._move(
                            index, tier, Stage.SHADOW,
                            f"agreement upper bound {hi:.3f} < floor {g.demote_floor:.2f} over the "
                            f"last {g.demote_window} cases ({k}/{g.demote_window})", snap))
                        demoted = True
                if (not demoted and stage in (Stage.CANARY, Stage.AUTONOMOUS)
                        and len(self._recent_audit[tier]) == g.ca_audit_window):
                    errors = sum(self._recent_audit[tier])
                    lo, hi = wilson_interval(errors, g.ca_audit_window)
                    if lo > g.ca_audit_error_budget:
                        out.append(self._move(
                            index, tier, Stage.SHADOW,
                            f"audit error lower bound {lo:.3f} > budget {g.ca_audit_error_budget:.2f} "
                            f"over the last {g.ca_audit_window} audits ({errors}/{g.ca_audit_window})",
                            {"window": g.ca_audit_window, "errors": errors, "lower": _r(lo),
                             "upper": _r(hi), "budget": g.ca_audit_error_budget}))
                        demoted = True
                if not demoted and stage is Stage.COPILOT and not self.status(tier).blockers:
                    out.append(self._promote_copilot(index, tier))
                elif not demoted and stage is Stage.CANARY and not self.status(tier).blockers:
                    out.append(self._promote_canary(index, tier))
        return out

    def _promote_copilot(self, index: int, tier: RiskTier) -> Transition:
        g = self.gates
        cp_n, cp_k = self._cp_n[tier], self._cp_k[tier]
        seed_n, seed_k = self._seed_n[tier], self._seed_k[tier]
        lo_u, _ = wilson_interval(cp_k, cp_n)
        lo_c, _ = wilson_interval(seed_k, seed_n)
        reason = (f"approval-without-edit lower bound {lo_u:.3f} >= {g.cp_unedited_target:.2f} over "
                  f"{cp_n} reviewed drafts; mean edit distance {self._cp_edit[tier] / cp_n:.2f} <= "
                  f"{g.cp_max_mean_edit:.2f}; reviewers caught {seed_k}/{seed_n} seeded bad drafts "
                  f"(lower bound {lo_c:.3f} >= {g.cp_catch_target:.2f})")
        return self._move(index, tier, Stage.CANARY, reason, self._snapshot(tier))

    def _promote_canary(self, index: int, tier: RiskTier) -> Transition:
        g = self.gates
        _, hi_a = wilson_interval(self._aud_err[tier], self._aud_n[tier])
        _, diff_hi = newcombe_difference(self._ag_bad[tier], self._ag_n[tier],
                                         self._ho_bad[tier], self._ho_n[tier])
        reason = (f"audit error upper bound {hi_a:.3f} <= budget {g.ca_audit_error_budget:.2f} over "
                  f"{self._aud_n[tier]} audits; agent bad-outcome rate within {diff_hi:+.3f} of the "
                  f"holdback's (margin {g.ca_margin:.2f}; {self._ag_n[tier]} agent vs "
                  f"{self._ho_n[tier]} holdback cases); p95 latency and cost within budget")
        return self._move(index, tier, Stage.AUTONOMOUS, reason, self._snapshot(tier))


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, -(-95 * len(ordered) // 100) - 1)]