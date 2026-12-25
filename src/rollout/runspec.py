"""A run described as plain data, so it can be saved, rebuilt and replayed exactly."""
from __future__ import annotations

from dataclasses import dataclass

from .agent import AgentConfig, RuleBasedAgent
from .canary import ActionExecutor, CanaryConfig
from .controller import StageController
from .copilot import CopilotConfig, ReviewerConfig
from .drift import DriftingAgent
from .runner import run_rollout
from .scenarios import SCENARIOS


@dataclass(frozen=True)
class RunOutcome:
    controller: StageController
    executor: ActionExecutor | None
    label: str


@dataclass(frozen=True)
class RunSpec:
    scenario: str = "baseline"
    seed: int = 1
    n: int = 2000
    agent: str = "healthy"                 # "healthy" or "degrading"
    degrade_at: int = 1000
    copilot: bool = False
    reviewer_vigilance: float = 0.95
    seed_rate: float = 0.10
    canary: bool = False                   # implies Co-Pilot
    canary_share: float = 0.10
    kill_at: int | None = None             # engage the manual kill switch after this case

    def execute(self, n: int | None = None) -> RunOutcome:
        """Run the spec (optionally only the first `n` cases). Raises ValueError if invalid."""
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {self.scenario}")
        if self.agent not in ("healthy", "degrading"):
            raise ValueError(f"unknown agent: {self.agent}")
        if self.degrade_at < 0:
            raise ValueError("--degrade-at must be >= 0")
        if self.kill_at is not None and self.kill_at <= 0:
            raise ValueError("--kill-at must be positive")

        if self.agent == "degrading":
            agent = DriftingAgent(RuleBasedAgent(),
                                  RuleBasedAgent(AgentConfig(error_rate=0.25, seed=self.seed)),
                                  self.degrade_at)
            label = f"degrading (silently worse after case {self.degrade_at})"
        else:
            agent, label = RuleBasedAgent(), "healthy"

        copilot = canary = executor = None
        if self.copilot:
            copilot = CopilotConfig(seed_rate=self.seed_rate,
                                    reviewer=ReviewerConfig(vigilance=self.reviewer_vigilance))
            label += (f"; co-pilot reviewer vigilance {self.reviewer_vigilance:g}, "
                      f"{self.seed_rate:.0%} seeded drafts")
        if self.canary:
            canary = CanaryConfig(traffic_share=self.canary_share)
            executor = ActionExecutor(canary.executor)
            if copilot is None:
                copilot = CopilotConfig()
                label += "; co-pilot reviewer vigilance 0.95, 10% seeded drafts"
            label += f"; canary traffic {self.canary_share:.0%}"
        if self.kill_at is not None:
            label += f"; kill switch at case {self.kill_at}"

        controller = run_rollout(SCENARIOS[self.scenario], self.seed, n if n is not None else self.n,
                                 agent, copilot=copilot, canary=canary, executor=executor,
                                 kill_at=self.kill_at)
        return RunOutcome(controller, executor, label)