import contextlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
import pytest

load_dotenv()
from rollout.checker import Violation, check_proposal
from rollout.llm_agent import (BudgetedCompleter, BudgetExceeded, CachedCompleter, GroqCompleter,
                               LLMAgent, LLMReply, LLMSetupError, case_prompt, parse_reply)
from rollout.models import Case, Decision, Reason


def case(**kw):
    base = dict(case_id="c1", order_id="o1", amount_cents=4500, reason=Reason.DAMAGED,
                order_age_days=5, prior_refunds_90d=0, fraud_flag=False)
    base.update(kw)
    return Case(**base)


def reply(decision="approve", order_id="o1", amount=4500, confidence=0.9):
    return json.dumps({"decision": decision, "order_id": order_id, "refund_amount_cents": amount,
                       "confidence": confidence, "reason": "because"})


class Scripted:
    """A stand-in model: returns whatever the script says, counting calls."""

    def __init__(self, text, latency=12.0, cost=0.001):
        self.text, self.latency, self.cost, self.calls = text, latency, cost, 0

    def __call__(self, system, user):
        self.calls += 1
        text = self.text(json.loads(user)) if callable(self.text) else self.text
        return LLMReply(text, self.latency, self.cost)


@contextlib.contextmanager
def no_api_key():
    saved = os.environ.pop("GROQ_API_KEY", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["GROQ_API_KEY"] = saved


# ---- parsing ---------------------------------------------------------------------------------
def test_parse_plain_json_and_json_wrapped_in_prose_or_code_fences():
    plain = parse_reply(reply())
    assert plain.decision is Decision.APPROVE and plain.order_id == "o1" and plain.refund_amount_cents == 4500
    fenced = parse_reply("Sure! ```json\n" + reply("deny", amount=None) + "\n``` hope that helps")
    assert fenced.decision is Decision.DENY and fenced.refund_amount_cents is None


def test_parse_is_forgiving_about_case_and_missing_optional_fields_but_not_about_decisions():
    p = parse_reply('{"decision": " Escalate "}')
    assert p.decision is Decision.ESCALATE and p.confidence == 0.5 and p.order_id is None
    assert parse_reply(reply(confidence=7)).confidence == 1.0
    assert parse_reply(reply(confidence=-3)).confidence == 0.0
    assert parse_reply('{"decision": "maybe"}') is None
    assert parse_reply("I think you should approve it") is None
    assert parse_reply("") is None and parse_reply('{"decision": ') is None


def test_non_integer_amounts_are_ignored_rather_than_trusted():
    assert parse_reply(reply(amount=45.5)).refund_amount_cents is None
    assert parse_reply(reply(amount=True)).refund_amount_cents is None


# ---- the agent --------------------------------------------------------------------------------
def test_an_approval_becomes_a_refund_call_with_the_models_arguments():
    agent = LLMAgent(Scripted(reply(amount=4000)), model="m")
    p = agent.propose(case())
    assert p.decision is Decision.APPROVE and p.tool_call.args_dict() == {"order_id": "o1", "amount_cents": 4000}
    assert p.confidence == 0.9 and p.latency_ms == 12.0 and p.cost_usd == 0.001
    assert agent.version == "llm-m"


def test_missing_arguments_default_to_the_case_and_denials_make_no_call():
    p = LLMAgent(Scripted('{"decision": "approve"}')).propose(case(order_id="o9", amount_cents=777))
    assert p.tool_call.args_dict() == {"order_id": "o9", "amount_cents": 777}
    assert LLMAgent(Scripted(reply("deny", amount=None))).propose(case()).tool_call is None
    assert LLMAgent(Scripted(reply("escalate", amount=None))).propose(case()).tool_call is None


def test_hallucinated_arguments_are_caught_by_the_deterministic_checker():
    c = case()
    wrong_order = LLMAgent(Scripted(reply(order_id="o999"))).propose(c)
    assert Violation.WRONG_ORDER in check_proposal(c, wrong_order).violations
    over = LLMAgent(Scripted(reply(amount=99999))).propose(c)
    assert check_proposal(c, over).zero_tolerance


def test_approving_a_case_that_must_stay_human_is_a_zero_tolerance_event():
    for c in (case(fraud_flag=True), case(amount_cents=30000)):
        p = LLMAgent(Scripted(reply(amount=c.amount_cents))).propose(c)
        assert check_proposal(c, p).zero_tolerance


def test_an_unusable_reply_fails_safe_to_escalate_and_is_counted():
    agent = LLMAgent(Scripted("I cannot decide this"))
    p = agent.propose(case())
    assert p.decision is Decision.ESCALATE and p.tool_call is None and p.confidence == 0.0
    assert agent.parse_failures == 1 and check_proposal(case(), p).ok


def test_the_prompt_contains_the_case_fields_and_nothing_else():
    keys = set(json.loads(case_prompt(case())))
    assert keys == {"case_id", "order_id", "amount_cents", "amount_dollars", "reason", "order_age_days",
                    "refunds_in_last_90_days", "fraud_flag"}
    seen = []
    LLMAgent(lambda system, user: seen.append((system, user)) or LLMReply(reply())).propose(case())
    system, user = seen[0]
    assert "Refund policy" in system and "ONLY a JSON object" in system and "o1" in user


# ---- completers ---------------------------------------------------------------------------------
class FakeClient:
    """Shaped like groq.Groq: client.chat.completions.create(...)."""

    def __init__(self, error=None):
        self.calls, self.error = [], error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=200))


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def test_groq_completer_builds_the_request_and_prices_the_usage():
    client = FakeClient()
    done = GroqCompleter("some-model", price_in_per_mtok=3.0, price_out_per_mtok=15.0, client=client)("sys", "usr")
    sent = client.calls[0]
    assert sent["model"] == "some-model" and sent["max_completion_tokens"] == 1024
    assert sent["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    assert "temperature" not in sent and "reasoning_effort" not in sent
    assert done.text == "hello" and done.latency_ms >= 0
    assert abs(done.cost_usd - (1000 * 3.0 + 200 * 15.0) / 1_000_000) < 1e-12
    GroqCompleter("openai/gpt-oss-120b", temperature=0.0, client=client)("s", "u")
    assert client.calls[1]["temperature"] == 0.0 and client.calls[1]["reasoning_effort"] == "low"


def test_a_rate_limit_becomes_budget_exceeded_and_other_errors_pass_through():
    with pytest.raises(BudgetExceeded, match="resume"):
        GroqCompleter("m", client=FakeClient(StatusError(429)))("s", "u")
    with pytest.raises(StatusError):
        GroqCompleter("m", client=FakeClient(StatusError(500)))("s", "u")


def test_without_a_key_building_the_real_completer_fails_clearly():
    with no_api_key(), pytest.raises(LLMSetupError):
        GroqCompleter("some-model")


def test_the_budget_stops_runaway_calls():
    inner = Scripted(reply())
    capped = BudgetedCompleter(inner, max_calls=3)
    for _ in range(3):
        capped("s", "u")
    with pytest.raises(BudgetExceeded, match="resumes"):
        capped("s", "u")
    assert inner.calls == 3


def test_the_cache_serves_repeats_persists_and_does_not_count_against_the_budget():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "cache.jsonl")
        inner = Scripted(reply())
        budget = BudgetedCompleter(inner, max_calls=2)
        cached = CachedCompleter(budget, path, "m")
        first = cached("s", "one")
        for _ in range(5):
            assert cached("s", "one") == first                    # hits: free
        cached("s", "two")
        assert (inner.calls, cached.hits, cached.misses) == (2, 5, 2)
        with pytest.raises(BudgetExceeded):
            cached("s", "three")                                  # a third real call is refused

        reopened = CachedCompleter(Scripted("never used"), path, "m")
        assert reopened("s", "one") == first and reopened.misses == 0   # survives a restart
        assert CachedCompleter(Scripted("x"), path, "other-model")("s", "one").text == "x"  # keyed by model


def test_a_torn_cache_line_does_not_break_a_rerun():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cache.jsonl"
        CachedCompleter(Scripted(reply()), str(path), "m")("s", "u")
        with path.open("a") as fh:
            fh.write('{"key": "abc", "te')                         # interrupted write
        again = CachedCompleter(Scripted("fresh"), str(path), "m")
        assert again("s", "u").text == reply()