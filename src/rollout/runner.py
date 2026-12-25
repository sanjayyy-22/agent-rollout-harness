"""Stream cases through agent -> checker -> (reviewer | executor) -> stage controller."""
from __future__ import annotations

import random

from .agent import Agent
from .canary import ActionExecutor, CanaryConfig, ExecStatus
from .checker import check_proposal
from .controller import (CanarySignal, GateConfig, Observation, ReviewSignal, Stage,
                         StageController)
from .copilot import (CopilotConfig, SimulatedReviewer, draft_from_proposal, make_seeded_draft)
from .generator import CaseGenerator
from .humans import HumanConfig, SimulatedHuman
from .models import Decision
from .scenarios import Scenario


def run_rollout(scenario: Scenario, seed: int, n: int, agent: Agent,
                gates: GateConfig = GateConfig(),
                copilot: CopilotConfig | None = None,
                canary: CanaryConfig | None = None,
                executor: ActionExecutor | None = None,
                kill_at: int | None = None) -> StageController:
    """Stage-aware streaming run.

    Plain run: every stage is observed Shadow-style (agreement with the human only).
    `copilot`: tiers in Co-Pilot go through a simulated reviewer, with seeded bad drafts.
    `canary`: tiers in Canary or Autonomous let the agent act on a randomized share of
    eligible (low-amount) cases through the executor; the rest is the human holdback.
    Pass your own `executor` to inspect what it executed and refused afterwards.
    `kill_at` engages the manual kill switch after that case."""
    generator = CaseGenerator(seed, scenario.generator)
    human = SimulatedHuman("human-1", seed, scenario.human)
    reviewer = SimulatedReviewer("reviewer-1", seed, copilot.reviewer) if copilot else None
    auditor = (SimulatedHuman("auditor-1", seed, HumanConfig(noise=canary.auditor_noise))
               if canary else None)
    if canary is not None and executor is None:
        executor = ActionExecutor(canary.executor)
    controller = StageController(gates)

    for index, labeled in enumerate(generator.cases(n), start=1):
        own = human.decide(labeled)                  # what the human would decide on their own
        proposal = agent.propose(labeled.case)       # the agent sees only the Case
        check = check_proposal(labeled.case, proposal)
        tier, stage = labeled.tier, controller.stages[labeled.tier]

        if copilot is not None and stage is Stage.COPILOT:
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

        elif (canary is not None and stage in (Stage.CANARY, Stage.AUTONOMOUS)
              and labeled.case.amount_cents <= canary.executor.max_amount_cents):
            rng = random.Random(f"{seed}:canary:{index}")
            share = canary.traffic_share if stage is Stage.CANARY else 1.0 - canary.autonomous_holdback
            agent_arm = rng.random() < share             # randomized: coin flip, not case features
            audit_draw, bad_draw = rng.random(), rng.random()

            arm, final = "holdback", own.decision
            if agent_arm:
                arm, final = "agent", proposal.decision
                if proposal.decision is Decision.APPROVE:
                    result = executor.execute(labeled.case, proposal, index)
                    if result.status not in (ExecStatus.EXECUTED, ExecStatus.DUPLICATE):
                        arm, final = "fallback", own.decision   # refused: a human handles it
            wrong = final is not labeled.truth
            bad = bad_draw < (canary.bad_outcome_if_wrong if wrong else canary.bad_outcome_if_right)

            audited = arm == "agent" and audit_draw < canary.audit_rate
            audit_error, agree = False, None
            if audited:
                judged = auditor.decide(labeled).decision
                audit_error, agree = final is not judged, proposal.decision is judged
            elif arm != "agent":
                agree = proposal.decision is own.decision
            controller.observe(Observation(
                index, tier, agree=agree, zero_tolerance=check.zero_tolerance,
                canary=CanarySignal(arm, audited, audit_error, bad,
                                    proposal.latency_ms, proposal.cost_usd)))

        else:
            controller.observe(Observation(
                index, tier,
                agree=proposal.decision is own.decision,
                zero_tolerance=check.zero_tolerance))

        if kill_at is not None and index == kill_at:     # operator pulls the kill switch
            controller.kill(index)
    return controller