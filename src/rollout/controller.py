"""Stage controller: turns evidence into promote / hold / demote decisions.

Stage is tracked per risk tier, because an agent can be trusted with small refunds
long before large ones. This is the first, deliberately small version:

  * stages in play: SHADOW -> CO-PILOT (CANARY and AUTONOMOUS arrive in R5/R6)
  * promotion gate (checked at planned looks, every `look_every` cases):
        n >= min_n  AND  Wilson lower bound on agreement >= target_lower
        AND  `clean_window` consecutive cases with no zero-tolerance event
  * demotion:
        any zero-tolerance event      -> every promoted tier drops to SHADOW, immediately
        agreement clearly below the bar -> that tier drops to SHADOW: over the last
        `demote_window` cases, the Wilson UPPER bound is below `demote_floor`
  * tiers in `capped_tiers` (tier 2) never leave SHADOW: they are always human

Known limitation, on purpose and stated in the README: looking at a confidence
interval repeatedly and promoting the first time it clears the bar inflates the
false-promotion rate (the "peeking problem"). Planned looks limit the damage; R6
replaces this gate with a sequential test (SPRT) and R8 measures the difference.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from .models import RiskTier
from .stats import wilson_interval


class Stage(str, Enum):
    SHADOW = "shadow"
    COPILOT = "co-pilot"
    CANARY = "canary"
    AUTONOMOUS = "autonomous"


NEXT_STAGE = {Stage.SHADOW: Stage.COPILOT}  # gates beyond Co-Pilot arrive later


@dataclass(frozen=True)
class GateConfig:
    min_n: int = 200
    target_lower: float = 0.75
    clean_window: int = 300
    demote_window: int = 100
    demote_floor: float = 0.75
    look_every: int = 50
    capped_tiers: tuple[RiskTier, ...] = (RiskTier.TIER2,)

    def __post_init__(self) -> None:
        if min(self.min_n, self.clean_window, self.demote_window, self.look_every) <= 0:
            raise ValueError("min_n, clean_window, demote_window and look_every must be positive")
        if not (0.0 < self.target_lower < 1.0 and 0.0 < self.demote_floor < 1.0):
            raise ValueError("target_lower and demote_floor must be in (0, 1)")


@dataclass(frozen=True)
class Observation:
    """What the controller learns from one handled case."""

    index: int                # 1-based position in the stream
    tier: RiskTier
    agree: bool               # agent decision == human decision
    zero_tolerance: bool      # a policy violation was found in the proposal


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


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


class StageController:
    def __init__(self, gates: GateConfig = GateConfig()) -> None:
        self.gates = gates
        self.stages = {t: Stage.SHADOW for t in RiskTier}
        self._n = {t: 0 for t in RiskTier}
        self._k = {t: 0 for t in RiskTier}
        self._recent = {t: deque(maxlen=gates.demote_window) for t in RiskTier}
        self._clean_run = 0
        self.transitions: list[Transition] = []

    # -- feeding evidence -------------------------------------------------------
    def observe(self, obs: Observation) -> list[Transition]:
        t = obs.tier
        self._n[t] += 1
        self._k[t] += int(obs.agree)
        self._recent[t].append(obs.agree)

        new: list[Transition] = []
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
        blockers: list[str] = []
        if tier in g.capped_tiers:
            blockers.append("tier capped at shadow (always handled by humans)")
        elif stage not in NEXT_STAGE:
            blockers.append(f"no gate defined beyond {stage.value} yet")
        else:
            if n < g.min_n:
                blockers.append(f"needs n >= {g.min_n} (have {n})")
            elif lo < g.target_lower:
                blockers.append(f"agreement lower bound {lo:.3f} < target {g.target_lower:.2f}")
            if self._clean_run < g.clean_window:
                blockers.append(f"needs {g.clean_window} clean cases in a row (have {self._clean_run})")
        return GateStatus(tier, stage, n, k, lo, hi, self._clean_run, tuple(blockers))

    # -- internals --------------------------------------------------------------
    def _snapshot(self, tier: RiskTier) -> dict:
        s = self.status(tier)
        return {"n": s.n, "k": s.k, "agreement": _r(s.k / s.n) if s.n else None,
                "lower": _r(s.lower), "upper": _r(s.upper), "clean_run": s.clean_run,
                "target_lower": self.gates.target_lower, "min_n": self.gates.min_n}

    def _move(self, index: int, tier: RiskTier, to: Stage, reason: str, snapshot: dict) -> Transition:
        tr = Transition(index, tier, self.stages[tier], to, reason, snapshot)
        self.stages[tier] = to
        # Evidence restarts on every stage change: the new stage must earn its own record.
        self._n[tier] = self._k[tier] = 0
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
            elif stage is Stage.COPILOT and len(self._recent[tier]) == g.demote_window:
                k = sum(self._recent[tier])
                lo, hi = wilson_interval(k, g.demote_window)
                if hi < g.demote_floor:
                    snap = {"window": g.demote_window, "k": k, "lower": _r(lo), "upper": _r(hi),
                            "demote_floor": g.demote_floor}
                    out.append(self._move(
                        index, tier, Stage.SHADOW,
                        f"agreement upper bound {hi:.3f} < floor {g.demote_floor:.2f} over the "
                        f"last {g.demote_window} cases ({k}/{g.demote_window})", snap))
        return out