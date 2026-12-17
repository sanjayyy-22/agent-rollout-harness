import pytest

from rollout.loss import LossConfig, loss, mean_loss
from rollout.models import Case, Decision, Reason

A, D, E = Decision.APPROVE, Decision.DENY, Decision.ESCALATE


def make_case(amount_cents=10000):
    return Case("c1", "o1", amount_cents, Reason.DAMAGED, 3, 0)


def test_correct_decisions_cost_nothing():
    case = make_case()
    for d in (A, D, E):
        assert loss(d, d, case) == 0.0


def test_all_nine_cells_defined_and_non_negative():
    case = make_case()
    for agent in (A, D, E):
        for correct in (A, D, E):
            assert loss(agent, correct, case) >= 0.0


def test_wrongful_approval_is_costlier_than_wrongful_denial():
    case = make_case()
    assert loss(A, D, case) > loss(D, A, case)
    assert loss(A, E, case) > loss(D, E, case)


def test_wrongful_escalation_is_the_cheapest_mistake():
    case = make_case()
    cheapest = min(loss(E, A, case), loss(E, D, case))
    others = [loss(A, D, case), loss(A, E, case), loss(D, A, case), loss(D, E, case)]
    assert all(cheapest <= o for o in others)


def test_wrongful_approval_scales_with_refund_amount():
    assert loss(A, D, make_case(50000)) > loss(A, D, make_case(1000))
    # exact: base 10 + 0.1 * $100
    assert abs(loss(A, D, make_case(10000)) - 20.0) < 1e-9


def test_denial_and_escalation_losses_do_not_scale_with_amount():
    assert loss(D, A, make_case(50000)) == loss(D, A, make_case(1000))
    assert loss(E, A, make_case(50000)) == loss(E, A, make_case(1000))


def test_mean_loss_and_empty_input():
    case = make_case(10000)
    rows = [(A, A, case), (A, D, case)]  # 0 and 20
    assert abs(mean_loss(rows) - 10.0) < 1e-9
    assert mean_loss([]) == 0.0


def test_loss_config_is_configurable_and_validated():
    cfg = LossConfig(approve_when_deny=100.0, per_dollar=0.0)
    assert loss(A, D, make_case(), cfg) == 100.0
    with pytest.raises(ValueError):
        LossConfig(deny_when_approve=-1.0)