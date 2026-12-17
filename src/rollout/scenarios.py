"""Named, scripted scenarios plus run/summary helpers (stdlib only for now)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .generator import CaseGenerator, GeneratorConfig
from .humans import HumanConfig, SimulatedHuman
from .loss import mean_loss
from .models import Decision, Difficulty, HumanDecision, LabeledCase


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    n: int
    generator: GeneratorConfig = GeneratorConfig()
    human: HumanConfig = HumanConfig()


SCENARIOS: dict[str, Scenario] = {s.name: s for s in (
    Scenario("baseline", "Typical traffic mix, one careful reviewer (5% base noise).", 500),
    Scenario("hard-cases", "Mostly ambiguous and edge cases: a harder, noisier workload.", 500,
             generator=GeneratorConfig(mix=(0.3, 0.5, 0.2))),
    Scenario("lenient-reviewer", "Typical traffic, but the reviewer over-approves.", 500,
             human=HumanConfig(noise=0.05, bias_toward=Decision.APPROVE, bias_strength=0.15)),
)}

Record = tuple[LabeledCase, HumanDecision]


def run_scenario(name: str, seed: int, n: int | None = None) -> list[Record]:
    scenario = SCENARIOS[name]
    gen = CaseGenerator(seed, scenario.generator)
    human = SimulatedHuman("human-1", seed, scenario.human)
    return [(lc, human.decide(lc)) for lc in gen.cases(n if n is not None else scenario.n)]


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "n/a"


def summarize(records: list[Record]) -> dict:
    n = len(records)
    agree = [d.decision is lc.truth for lc, d in records]
    by_difficulty = {
        diff.value: {"n": sum(lc.difficulty is diff for lc, _ in records),
                     "agree": sum(a for a, (lc, _) in zip(agree, records) if lc.difficulty is diff)}
        for diff in Difficulty}
    return {
        "n": n,
        "by_difficulty": {k: v["n"] for k, v in by_difficulty.items()},
        "by_truth": dict(Counter(lc.truth.value for lc, _ in records)),
        "by_tier": dict(Counter(f"tier{int(lc.tier)}" for lc, _ in records)),
        "agreement": sum(agree),
        "agreement_by_difficulty": {k: v["agree"] for k, v in by_difficulty.items()},
        "mean_human_loss": mean_loss((d.decision, lc.truth, lc.case) for lc, d in records),
    }


def format_summary(name: str, seed: int, s: dict) -> str:
    n = s["n"]
    fmt = lambda counts: " | ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "-"
    per_diff = " | ".join(
        f"{k} {_pct(s['agreement_by_difficulty'][k], s['by_difficulty'][k])}" for k in s["by_difficulty"])
    return "\n".join([
        f"scenario: {name}   seed: {seed}   cases: {n}",
        f"by difficulty: {fmt(s['by_difficulty'])}",
        f"by truth:      {fmt(s['by_truth'])}",
        f"by tier:       {fmt(s['by_tier'])}",
        f"human agreement with ground truth: {_pct(s['agreement'], n)} ({s['agreement']}/{n})",
        f"  by difficulty: {per_diff}",
        f"mean human loss per case: {s['mean_human_loss']:.3f}",
    ])