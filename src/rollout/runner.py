"""Stream cases through agent -> checker -> stage controller."""
from __future__ import annotations

from .agent import Agent
from .checker import check_proposal
from .controller import GateConfig, Observation, StageController
from .generator import CaseGenerator
from .humans import SimulatedHuman
from .scenarios import Scenario


def run_rollout(scenario: Scenario, seed: int, n: int, agent: Agent,
                gates: GateConfig = GateConfig()) -> StageController:
    generator = CaseGenerator(seed, scenario.generator)
    human = SimulatedHuman("human-1", seed, scenario.human)
    controller = StageController(gates)
    for index, labeled in enumerate(generator.cases(n), start=1):
        decision = human.decide(labeled)
        proposal = agent.propose(labeled.case)   # the agent sees only the Case
        check = check_proposal(labeled.case, proposal)
        controller.observe(Observation(
            index=index,
            tier=labeled.tier,
            agree=proposal.decision is decision.decision,
            zero_tolerance=check.zero_tolerance,
        ))
    return controller