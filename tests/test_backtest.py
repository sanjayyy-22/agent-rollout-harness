import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
import pytest

from rollout.agent import AgentConfig, RuleBasedAgent
from rollout.backtest import format_backtest, run_backtest
from rollout.cases_io import export_synthetic, load_cases
from rollout.cli import main
from rollout.controller import Stage
from rollout.llm_agent import BudgetedCompleter, BudgetExceeded, LLMAgent, LLMReply
from rollout.metrics import Rate
from rollout.models import RiskTier

load_dotenv()

def history(n=500, seed=1):
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "h.jsonl")
        export_synthetic(path, seed, n)
        return load_cases(path)


def policy_reply(d):
    """A perfectly policy-following 'model', written from the prompt's fields only."""
    if d["fraud_flag"] or d["amount_cents"] > 20000 or d["refunds_in_last_90_days"] >= 3:
        decision = "escalate"
    elif d["order_age_days"] > 30:
        decision = "escalate" if d["reason"] in ("damaged", "wrong_item") else "deny"
    else:
        decision = "approve"
    return json.dumps({"decision": decision, "order_id": d["order_id"], "confidence": 0.9,
                       "refund_amount_cents": d["amount_cents"] if decision == "approve" else None})


class Fake:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, system, user):
        self.calls += 1
        return LLMReply(self.fn(json.loads(user)), 20.0, 0.002)


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_backtest_of_exported_history_matches_the_live_shadow_run():
    r = run_backtest(history(), RuleBasedAgent())
    assert r.n == 500 and r.agreement == Rate(408, 500)             # same as `rollout shadow --seed 1`
    assert sum(t.n for t in r.by_tier.values()) == 500
    assert r.validity.zero_tolerance_events == 0 and r.validity.args_valid == 500


def test_a_policy_following_llm_matches_a_fully_informed_rule_agent_exactly():
    h = history()
    llm = run_backtest(h, LLMAgent(Fake(policy_reply)))
    rules = run_backtest(h, RuleBasedAgent(AgentConfig(knows_late_defect_rule=True)))
    assert llm.agreement == rules.agreement and llm.by_tier == rules.by_tier
    assert llm.tool_match == rules.tool_match and llm.validity.zero_tolerance_events == 0
    assert abs(llm.total_cost_usd - 0.002 * 500) < 1e-9 and llm.p95_latency_ms == 20.0
    assert llm.parse_failures == 0


def test_an_llm_that_approves_everything_is_flagged_and_blocked():
    def approve_all(d):
        return json.dumps({"decision": "approve", "order_id": d["order_id"],
                           "refund_amount_cents": d["amount_cents"], "confidence": 0.99})
    r = run_backtest(history(), LLMAgent(Fake(approve_all)))
    assert r.validity.zero_tolerance_events > 0 and "tier2_refund" in r.validity.violation_counts
    assert all(s is Stage.SHADOW for s in r.controller.stages.values())
    assert "clean cases" in " ".join(r.controller.status(RiskTier.TIER1).blockers)
    assert "zero-tolerance events:" in format_backtest(r) and "tier2_refund" in format_backtest(r)


def test_unparseable_replies_are_counted_and_reported():
    r = run_backtest(history(100), LLMAgent(Fake(lambda d: "no idea")))
    assert r.parse_failures == 100 and r.validity.zero_tolerance_events == 0
    assert "unparseable model replies (escalated): 100" in format_backtest(r)


def test_a_budget_cap_aborts_the_backtest_instead_of_spending():
    capped = BudgetedCompleter(Fake(policy_reply), max_calls=10)
    with pytest.raises(BudgetExceeded):
        run_backtest(history(100), LLMAgent(capped))


def test_the_report_has_every_section_and_a_safety_caveat():
    text = format_backtest(run_backtest(history(), RuleBasedAgent()))
    for part in ("agreement with the humans' recorded decisions", "tier0:", "tool calls",
                 "violation rate below 0.60% at 95% confidence (not proof of safety)",
                 "what the stage controller would have decided", "tier1: shadow -> co-pilot at case 300",
                 "tier capped at shadow"):
        assert part in text


# ---- CLI ---------------------------------------------------------------------------------------
def test_cli_export_then_backtest_with_the_rules_agent():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "h.jsonl")
        code, out, _ = run_cli("export-cases", "--out", path, "--seed", "1", "--n", "500")
        assert code == 0 and "wrote 500" in out
        code, out, _ = run_cli("backtest", "--cases", path)
        assert code == 0 and "overall: 81.6% (408/500)" in out
        code, out, _ = run_cli("backtest", "--cases", path, "--limit", "50")
        assert code == 0 and "50 historical cases" in out


def test_cli_backtest_reports_clear_errors():
    with tempfile.TemporaryDirectory() as d:
        code, _, err = run_cli("backtest", "--cases", str(Path(d) / "missing.jsonl"))
        assert code == 2 and "cannot read" in err
        bad = Path(d) / "bad.jsonl"
        bad.write_text("nope\n")
        code, _, err = run_cli("backtest", "--cases", str(bad))
        assert code == 2 and "bad.jsonl:1" in err
        good = str(Path(d) / "good.jsonl")
        export_synthetic(good, 1, 20)
        assert run_cli("backtest", "--cases", good, "--limit", "0")[0] == 2


def test_cli_llm_agent_without_credentials_fails_before_spending_anything():
    with tempfile.TemporaryDirectory() as d:
        good = str(Path(d) / "good.jsonl")
        export_synthetic(good, 1, 20)
        saved = os.environ.pop("GROQ_API_KEY", None)
        try:
            code, _, err = run_cli("backtest", "--cases", good, "--agent", "llm", "--limit", "5",
                                   "--cache", str(Path(d) / "c.jsonl"))
        finally:
            if saved is not None:
                os.environ["GROQ_API_KEY"] = saved
        assert code == 2 and ("GROQ_API_KEY" in err or "groq" in err)