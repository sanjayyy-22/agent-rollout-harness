import sqlite3
import tempfile
from pathlib import Path

import pytest

from rollout.generator import CaseGenerator
from rollout.models import (Decision, HumanDecision, Proposal, RiskTier, ToolCall)
from rollout.storage import Store


def labeled(i=0, seed=1):
    return CaseGenerator(seed).case(i)


def proposal(case_id, decision=Decision.APPROVE, version="v1", call=None):
    return Proposal(case_id, version, decision, call, confidence=0.9, latency_ms=2.0, cost_usd=0.0)


def human(case_id, decision=Decision.APPROVE, human_id="h1", call=None):
    return HumanDecision(case_id, human_id, decision, call)


def test_new_store_has_empty_tables():
    assert Store().counts() == {"cases": 0, "proposals": 0, "human_decisions": 0, "sim_truth": 0}


def test_case_round_trips_through_the_database():
    store, lc = Store(), labeled(3)
    store.add_case(lc)
    assert store.get_case(lc.case.case_id) == lc.case


def test_simulator_truth_is_stored_separately_and_retrievable():
    store, lc = Store(), labeled(5)
    store.add_case(lc)
    assert store.simulator_truth(lc.case.case_id) is lc.truth
    assert store.counts()["sim_truth"] == 1


def test_duplicate_case_is_rejected():
    store, lc = Store(), labeled()
    store.add_case(lc)
    with pytest.raises(sqlite3.IntegrityError):
        store.add_case(lc)


def test_foreign_keys_block_orphan_rows():
    store = Store()
    with pytest.raises(sqlite3.IntegrityError):
        store.log_proposal(proposal("c-missing"))
    with pytest.raises(sqlite3.IntegrityError):
        store.log_human_decision(human("c-missing"))


def test_two_agent_versions_can_log_the_same_case_but_not_the_same_version_twice():
    store, lc = Store(), labeled()
    store.add_case(lc)
    cid = lc.case.case_id
    store.log_proposal(proposal(cid, version="v1"))
    store.log_proposal(proposal(cid, version="v2"))
    with pytest.raises(sqlite3.IntegrityError):
        store.log_proposal(proposal(cid, version="v1"))


def test_paired_returns_only_cases_with_both_sides_in_arrival_order():
    store = Store()
    cases = [labeled(i) for i in range(4)]
    for lc in cases:
        store.add_case(lc)
    ids = [lc.case.case_id for lc in cases]
    # case 0: both; case 1: agent only; case 2: human only; case 3: both
    for i in (0, 1, 3):
        store.log_proposal(proposal(ids[i]))
    for i in (0, 2, 3):
        store.log_human_decision(human(ids[i], Decision.DENY))
    pairs = store.paired("v1")
    assert [p.case_id for p in pairs] == [ids[0], ids[3]]
    assert all(p.agent is Decision.APPROVE and p.human is Decision.DENY for p in pairs)


def test_paired_filters_by_tier_version_and_human():
    store = Store()
    cases = [labeled(i) for i in range(60)]
    for lc in cases:
        store.add_case(lc)
        store.log_proposal(proposal(lc.case.case_id, version="v1"))
        store.log_human_decision(human(lc.case.case_id, human_id="h1"))
    some = cases[0]
    store.log_proposal(proposal(some.case.case_id, version="v2"))
    store.log_human_decision(human(some.case.case_id, human_id="h2"))
    # a case reviewed by two humans yields two rows unless you filter by human_id
    assert len(store.paired("v1")) == 61
    assert len(store.paired("v1", human_id="h1")) == 60
    assert len(store.paired("v2")) == 2                     # that case has two reviewers
    assert len(store.paired("v2", human_id="h1")) == 1
    assert len(store.paired("v1", human_id="h2")) == 1
    tier = RiskTier.TIER2
    assert {p.tier for p in store.paired("v1", tier=tier, human_id="h1")} <= {tier}
    assert len(store.paired("v1", tier=tier, human_id="h1")) == sum(lc.tier is tier for lc in cases)
    assert store.paired("nope") == []


def test_tool_calls_survive_the_round_trip_including_none():
    store, lc = Store(), labeled()
    store.add_case(lc)
    cid = lc.case.case_id
    call = ToolCall.of("issue_refund", order_id="o1", amount_cents=1234)
    store.log_proposal(proposal(cid, Decision.APPROVE, call=call))
    store.log_human_decision(human(cid, Decision.DENY, call=None))
    (pair,) = store.paired("v1")
    assert pair.agent_call == call and pair.human_call is None


def test_transaction_rolls_back_everything_on_error():
    store = Store()
    with pytest.raises(RuntimeError):
        with store.transaction():
            store.add_case(labeled(0))
            store.add_case(labeled(1))
            raise RuntimeError("boom")
    assert store.counts()["cases"] == 0


def test_transaction_commits_on_success():
    store = Store()
    with store.transaction():
        store.add_case(labeled(0))
    assert store.counts()["cases"] == 1


def test_data_persists_in_a_file_database():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "rollout.db")
        with Store(path) as store:
            lc = labeled(2)
            store.add_case(lc)
            store.log_proposal(proposal(lc.case.case_id))
        with Store(path) as reopened:
            assert reopened.counts()["cases"] == 1
            assert reopened.get_case(lc.case.case_id) == lc.case
