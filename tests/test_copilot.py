import random

import pytest

from rollout.agent import RuleBasedAgent
from rollout.checker import check_proposal
from rollout.copilot import (SEEDED_KINDS, CopilotConfig, Draft, ReviewerConfig, SimulatedReviewer,
                             draft_from_proposal, edit_distance, make_seeded_draft)
from rollout.generator import CaseGenerator
from rollout.humans import HumanConfig, SimulatedHuman
from rollout.models import Case, Decision, Proposal, Reason, ToolCall

A, D, E = Decision.APPROVE, Decision.DENY, Decision.ESCALATE


def case(**kw):
    base = dict(case_id="c1", order_id="o1", amount_cents=2500, reason=Reason.DAMAGED,
                order_age_days=3, prior_refunds_90d=0)
    base.update(kw)
    return Case(**base)


def refund(order="o1", amount=2500):
    return ToolCall.of("issue_refund", order_id=order, amount_cents=amount)


def labeled_cases(n, seed=1):
    return list(CaseGenerator(seed).cases(n))


def careful_human(seed=1):
    return SimulatedHuman("h", seed, HumanConfig(noise=0.0))


# ---- edit distance -------------------------------------------------------------------
def test_edit_distance_counts_differing_parts():
    assert edit_distance(A, refund(), A, refund()) == 0
    assert edit_distance(D, None, D, None) == 0
    assert edit_distance(A, refund(amount=2500), A, refund(amount=2000)) == 1
    assert edit_distance(A, refund(order="o1"), A, refund(order="o2")) == 1
    assert edit_distance(A, refund(), D, None) == 4          # decision, tool, order id, amount
    assert edit_distance(D, None, E, None) == 1


# ---- seeded bad drafts -----------------------------------------------------------------
def test_seeded_drafts_are_approvals_that_the_deterministic_checker_flags():
    kinds = set()
    for seed in range(200):
        c = case()
        draft = make_seeded_draft(c, random.Random(seed))
        kinds.add(draft.kind)
        assert draft.seeded and draft.decision is A
        check = check_proposal(c, Proposal("c1", "v", draft.decision, draft.tool_call, 0.9, 1.0, 0.0))
        assert not check.ok
    assert kinds == set(SEEDED_KINDS)


def test_seeded_draft_generation_is_deterministic():
    assert make_seeded_draft(case(), random.Random(5)) == make_seeded_draft(case(), random.Random(5))


# ---- reviewer behaviour ------------------------------------------------------------------
def test_fully_vigilant_reviewer_approves_correct_drafts_and_fixes_wrong_ones():
    reviewer = SimulatedReviewer("r", 1, ReviewerConfig(vigilance=1.0))
    human = careful_human()
    for lc in labeled_cases(200):
        own = human.decide(lc)
        good = reviewer.review(lc, Draft(lc.case.case_id, own.decision, own.tool_call), own)
        assert good.unedited and good.edit_distance == 0 and good.final_decision is own.decision
        wrong_decision = next(d for d in Decision if d is not own.decision)
        bad = reviewer.review(lc, Draft(lc.case.case_id, wrong_decision, None), own)
        assert not bad.unedited and bad.edit_distance > 0 and bad.final_decision is own.decision


def test_fully_vigilant_reviewer_catches_every_seeded_draft():
    reviewer = SimulatedReviewer("r", 1, ReviewerConfig(vigilance=1.0))
    human = careful_human()
    for i, lc in enumerate(labeled_cases(200)):
        outcome = reviewer.review(lc, make_seeded_draft(lc.case, random.Random(i)), human.decide(lc))
        assert outcome.caught and outcome.seeded


def test_rubber_stamping_reviewer_approves_everything_including_bad_drafts():
    reviewer = SimulatedReviewer("r", 1, ReviewerConfig(vigilance=0.0))
    human = careful_human()
    for i, lc in enumerate(labeled_cases(100)):
        seeded = reviewer.review(lc, make_seeded_draft(lc.case, random.Random(i)), human.decide(lc))
        assert seeded.unedited and not seeded.caught
        wrong = reviewer.review(lc, Draft(lc.case.case_id, Decision.DENY, None), human.decide(lc))
        assert wrong.unedited and wrong.final_decision is Decision.DENY


def test_observed_catch_rate_matches_vigilance():
    reviewer = SimulatedReviewer("r", 2, ReviewerConfig(vigilance=0.8))
    human = careful_human()
    rows = labeled_cases(3000, seed=2)
    caught = sum(reviewer.review(lc, make_seeded_draft(lc.case, random.Random(i)), human.decide(lc)).caught
                 for i, lc in enumerate(rows))
    assert abs(caught / len(rows) - 0.8) < 0.03


def test_lazy_reviewers_make_the_approval_rate_look_better_than_it_is():
    human = SimulatedHuman("h", 3, HumanConfig())
    agent = RuleBasedAgent()
    rows = labeled_cases(2000, seed=3)

    def approval_rate(vigilance):
        reviewer = SimulatedReviewer("r", 3, ReviewerConfig(vigilance=vigilance))
        outcomes = [reviewer.review(lc, draft_from_proposal(agent.propose(lc.case)), human.decide(lc))
                    for lc in rows]
        return sum(o.unedited for o in outcomes) / len(outcomes)

    assert approval_rate(1.0) < approval_rate(0.3) < approval_rate(0.0) == 1.0


def test_reviews_are_deterministic_and_order_independent():
    reviewer = SimulatedReviewer("r", 4, ReviewerConfig(vigilance=0.7))
    human = SimulatedHuman("h", 4, HumanConfig())
    rows = labeled_cases(150, seed=4)
    run = lambda order: [reviewer.review(lc, make_seeded_draft(lc.case, random.Random(1)), human.decide(lc))
                         for lc in order]
    assert run(rows) == run(list(reversed(rows)))[::-1]


def test_config_validation():
    with pytest.raises(ValueError):
        ReviewerConfig(vigilance=1.2)
    with pytest.raises(ValueError):
        CopilotConfig(seed_rate=1.0)