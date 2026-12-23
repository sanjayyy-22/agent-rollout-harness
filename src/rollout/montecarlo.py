"""Monte Carlo evaluation: measure the harness itself.

Two questions, answered by running many seeded rollouts where the truth is known:

1. Gate operating characteristics.  If an agent's TRUE agreement rate with humans is p,
   how often does each gate promote it? A good gate almost never promotes p below the
   bar (false promotion) and usually promotes p comfortably above it. We compare
     naive            point estimate >= bar after 50 cases, checked after every case
     wilson-peek      the real gate's maths, but looked at after every case
     wilson-planned   the real gate: looked at every 50 cases
     sprt             Wald's sequential test (accept p >= 80% vs reject p <= 70%), optional
   Streams are Bernoulli(p), so the true rate is exact and the gate is isolated from the
   case simulator. The fast vectorised evaluator is cross-checked against the real
   StageController (and the SPRT against the one-case-at-a-time test) in the tests.

2. Detection delay.  The agent silently degrades at case D. How many cases pass before
   the real controller demotes it, and does it ever raise a false alarm on a healthy one?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .agent import AgentConfig, RuleBasedAgent
from .controller import Stage, Transition
from .drift import DriftingAgent
from .models import RiskTier
from .runner import run_rollout
from .scenarios import SCENARIOS, Scenario
from .sprt import SprtConfig
from .stats import Z_95, wilson_interval


# ---- 1. gate operating characteristics --------------------------------------------
@dataclass(frozen=True)
class GateRule:
    name: str
    statistic: str            # "point" or "wilson_lower"
    min_n: int
    target: float
    look_every: int
    clean_window: int = 0     # with no violations in the stream, clean run == case index

    def __post_init__(self) -> None:
        if self.statistic not in ("point", "wilson_lower"):
            raise ValueError("statistic must be 'point' or 'wilson_lower'")
        if min(self.min_n, self.look_every) <= 0:
            raise ValueError("min_n and look_every must be positive")


NAIVE = GateRule("naive", "point", 50, 0.75, 1)
WILSON_PEEK = GateRule("wilson-peek", "wilson_lower", 200, 0.75, 1, 300)
WILSON_PLANNED = GateRule("wilson-planned", "wilson_lower", 200, 0.75, 50, 300)
DEFAULT_RULES = (NAIVE, WILSON_PEEK, WILSON_PLANNED)
DEFAULT_SPRT = SprtConfig()


def wilson_lower_vec(k: np.ndarray, n: np.ndarray, z: float = Z_95) -> np.ndarray:
    """Vectorised lower Wilson bound; same formula as stats.wilson_interval."""
    k = k.astype(np.float64)
    n = n.astype(np.float64)
    p = k / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return np.maximum(0.0, (centre - margin) / (1 + z2 / n))


def first_promotion(outcomes: np.ndarray, rule: GateRule) -> np.ndarray:
    """outcomes: bool array (rollouts, horizon), True = agent agreed with the human.
    Returns, per rollout, the 1-based case index of the first promotion (0 = never)."""
    horizon = outcomes.shape[1]
    n = np.arange(1, horizon + 1)
    k = np.cumsum(outcomes, axis=1, dtype=np.int64)
    stat = k / n if rule.statistic == "point" else wilson_lower_vec(k, n)
    ok = stat >= rule.target
    ok &= (n >= max(rule.min_n, rule.clean_window)) & (n % rule.look_every == 0)
    hit = ok.any(axis=1)
    return np.where(hit, ok.argmax(axis=1) + 1, 0)


def sprt_crossings(outcomes: np.ndarray, cfg: SprtConfig) -> tuple[np.ndarray, np.ndarray]:
    """First case index (1-based, 0 = never) at which each rollout's log-likelihood ratio
    crosses the accept boundary and the reject boundary."""
    llr = np.cumsum(np.where(outcomes, cfg.success_step, cfg.failure_step), axis=1)

    def first(mask: np.ndarray) -> np.ndarray:
        return np.where(mask.any(axis=1), mask.argmax(axis=1) + 1, 0)

    return first(llr >= cfg.accept_bound), first(llr <= cfg.reject_bound)


def first_sprt_promotion(outcomes: np.ndarray, cfg: SprtConfig) -> np.ndarray:
    """Per rollout: the case at which the SPRT accepts (promotes), or 0. A rollout whose
    ratio reaches the reject boundary first is over: no promotion."""
    accept, reject = sprt_crossings(outcomes, cfg)
    return np.where((accept > 0) & ((reject == 0) | (accept < reject)), accept, 0)


@dataclass(frozen=True)
class PromotionResult:
    rule: str
    p_true: float
    rollouts: int
    promoted: int
    median_index: float | None

    @property
    def rate(self) -> float:
        return self.promoted / self.rollouts

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.promoted, self.rollouts)


def promotion_experiment(rules: tuple[GateRule, ...] = DEFAULT_RULES,
                         p_values: tuple[float, ...] = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
                         rollouts: int = 2000, horizon: int = 1500, seed: int = 1,
                         chunk: int = 500, sprt: SprtConfig | None = None) -> list[PromotionResult]:
    names = [r.name for r in rules] + (["sprt"] if sprt is not None else [])
    results: list[PromotionResult] = []
    for p in p_values:
        rng = np.random.default_rng([seed, int(round(p * 1000))])
        firsts: dict[str, list[np.ndarray]] = {name: [] for name in names}
        remaining = rollouts
        while remaining > 0:
            m = min(chunk, remaining)
            remaining -= m
            outcomes = rng.random((m, horizon)) < p          # same streams for every rule
            for r in rules:
                firsts[r.name].append(first_promotion(outcomes, r))
            if sprt is not None:
                firsts["sprt"].append(first_sprt_promotion(outcomes, sprt))
        for name in names:
            f = np.concatenate(firsts[name])
            promoted = f > 0
            med = float(np.median(f[promoted])) if promoted.any() else None
            results.append(PromotionResult(name, p, rollouts, int(promoted.sum()), med))
    return results


# ---- 2. detection delay -----------------------------------------------------------
DRIFT_KINDS = ("healthy", "unsafe", "quality")


def stages_at(transitions: list[Transition], index: int) -> dict[RiskTier, Stage]:
    stages = {t: Stage.SHADOW for t in RiskTier}
    for tr in transitions:
        if tr.index <= index:
            stages[tr.tier] = tr.to_stage
    return stages


def make_agent(kind: str, seed: int, degrade_at: int):
    if kind == "healthy":
        return RuleBasedAgent()
    if kind == "unsafe":        # random errors: some are unsafe refunds
        worse = RuleBasedAgent(AgentConfig(error_rate=0.25, seed=seed))
    elif kind == "quality":     # worse decisions, but no safety violations
        worse = RuleBasedAgent(AgentConfig(window_days=10))
    else:
        raise ValueError(f"unknown drift kind: {kind}")
    return DriftingAgent(RuleBasedAgent(), worse, degrade_at)


@dataclass(frozen=True)
class DetectionSummary:
    kind: str
    rollouts: int
    exposed: int                 # rollouts where some tier was promoted when degradation began
    detected: int                # exposed rollouts demoted within the follow-up window
    false_alarms: int            # rollouts with a demotion before degradation (any time if healthy)
    delays: tuple[int, ...]

    @property
    def median_delay(self) -> float | None:
        return float(np.median(self.delays)) if self.delays else None

    @property
    def p90_delay(self) -> float | None:
        return float(np.percentile(self.delays, 90)) if self.delays else None


def detection_experiment(kind: str, rollouts: int = 100, seed: int = 1, degrade_at: int = 1500,
                         follow_up: int = 600, scenario: Scenario = SCENARIOS["baseline"]
                         ) -> DetectionSummary:
    n = degrade_at + follow_up
    exposed = detected = false_alarms = 0
    delays: list[int] = []
    for s in range(seed, seed + rollouts):
        controller = run_rollout(scenario, s, n, make_agent(kind, s, degrade_at))
        demotions = [t for t in controller.transitions if t.to_stage is Stage.SHADOW]
        early = [t for t in demotions if kind == "healthy" or t.index <= degrade_at]
        false_alarms += bool(early)
        if kind == "healthy":
            continue
        if any(st is not Stage.SHADOW for st in stages_at(controller.transitions, degrade_at).values()):
            exposed += 1
            after = [t for t in demotions if t.index > degrade_at]
            if after:
                detected += 1
                delays.append(after[0].index - degrade_at)
    return DetectionSummary(kind, rollouts, exposed, detected, false_alarms, tuple(delays))


# ---- reporting --------------------------------------------------------------------
def _verdict(p: float, bar: float) -> str:
    if abs(p - bar) < 1e-9:
        return "borderline"
    return "BAD agent" if p < bar else "good agent"


def format_evaluation(promotions: list[PromotionResult], detections: list[DetectionSummary],
                      *, horizon: int, degrade_at: int, follow_up: int, bar: float = 0.75) -> str:
    rules = list(dict.fromkeys(r.rule for r in promotions))
    p_values = list(dict.fromkeys(r.p_true for r in promotions))
    rollouts = promotions[0].rollouts if promotions else 0
    lines = [
        f"1. How often does each gate promote an agent whose TRUE agreement rate is p?",
        f"   ({rollouts} rollouts per cell, {horizon} cases each, bar = {bar:.0%}; "
        f"'med' = median cases until promotion)",
        "",
        f"   {'true p':<8}{'verdict':<12}" + "".join(f"{r:<22}" for r in rules),
    ]
    for p in p_values:
        row = f"   {p:<8.2f}{_verdict(p, bar):<12}"
        for rule in rules:
            res = next(x for x in promotions if x.rule == rule and x.p_true == p)
            cell = f"{100 * res.rate:5.1f}%"
            if res.median_index is not None:
                cell += f" (med {res.median_index:.0f})"
            row += f"{cell:<22}"
        lines.append(row)
    lines += ["", "   Read the BAD rows as false-promotion rates (lower is better) and the good rows",
              "   as power (higher is better).", "",
              f"2. Detecting silent degradation (agent worsens after case {degrade_at}; "
              f"{follow_up} cases of follow-up)", "",
              f"   {'kind':<10}{'rollouts':<10}{'exposed':<9}{'detected':<10}{'false alarms':<14}"
              f"{'median delay':<14}{'p90 delay':<10}"]
    for d in detections:
        med = "-" if d.median_delay is None else f"{d.median_delay:.0f}"
        p90 = "-" if d.p90_delay is None else f"{d.p90_delay:.0f}"
        detected = "-" if d.kind == "healthy" else str(d.detected)
        exposed = "-" if d.kind == "healthy" else str(d.exposed)
        lines.append(f"   {d.kind:<10}{d.rollouts:<10}{exposed:<9}{detected:<10}{d.false_alarms:<14}"
                     f"{med:<14}{p90:<10}")
    lines += ["", "   exposed = a tier was promoted when the degradation began (otherwise there is",
              "   nothing to demote). 'unsafe' produces policy violations; 'quality' only worse",
              "   decisions, so it must be caught statistically."]
    return "\n".join(lines)