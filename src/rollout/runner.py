"""Stream cases through agent -> checker -> (reviewer) -> stage controller."""
from __future__ import annotations

import random

from .agent import Agent
from .checker import check_proposal
from .controller import GateConfig, Observation, ReviewSignal, Stage, StageController
from .copilot import (CopilotConfig, SimulatedReviewer, draft_from_proposal, make_seeded_draft)
from .generator import CaseGenerator
from .humans import SimulatedHuman
from .scenarios import Scenario


def run_rollout(scenario: Scenario, seed: int, n: int, agent: Agent,
                gates: GateConfig = GateConfig(),
                copilot: CopilotConfig | None = None) -> StageController:
    """Without `copilot` every stage is observed Shadow-style (agreement only). With it, cases
    in a tier that is in Co-Pilot go through a simulated reviewer, and a share of them are
    replaced by seeded bad drafts that test the reviewer. Canary behaviour arrives in R5."""
    generator = CaseGenerator(seed, scenario.generator)
    human = SimulatedHuman("human-1", seed, scenario.human)
    reviewer = SimulatedReviewer("reviewer-1", seed, copilot.reviewer) if copilot else None
    controller = StageController(gates)
    for index, labeled in enumerate(generator.cases(n), start=1):
        own = human.decide(labeled)                  # what the human would decide on their own
        proposal = agent.propose(labeled.case)       # the agent sees only the Case
        check = check_proposal(labeled.case, proposal)
        tier = labeled.tier

        if copilot is not None and controller.stages[tier] is Stage.COPILOT:
            rng = random.Random(f"{seed}:seeded:{index}")
            if rng.random() < copilot.seed_rate:
                outcome = reviewer.review(labeled, make_seeded_draft(labeled.case, rng), own)
                controller.observe(Observation(
                    index, tier, agree=False, zero_tolerance=False,
                    review=ReviewSignal(True, outcome.unedited, outcome.edit_distance)))
            else:
                outcome = reviewer.review(labeled, draft_from_proposal(proposal), own)
                controller.observe(Observation(
                    index, tier,
                    agree=proposal.decision is outcome.final_decision,
                    zero_tolerance=check.zero_tolerance,
                    review=ReviewSignal(False, outcome.unedited, outcome.edit_distance)))
        else:
            controller.observe(Observation(
                index, tier,
                agree=proposal.decision is own.decision,
                zero_tolerance=check.zero_tolerance))
    return controller