"""An LLM-backed agent, built to be safe to run against a real API.

Design choices, because an LLM agent is rate limited, non-deterministic and can hallucinate:

* The agent sees only the case, in a fixed prompt. It must answer in JSON, including the
  tool arguments, so the deterministic checker has something real to check: wrong order
  ids, wrong amounts, and refunds on cases that must stay human.
* A reply that cannot be parsed becomes ESCALATE with confidence 0: failing safe, counted.
* `BudgetedCompleter` caps real API calls so a loop can never burn through the quota.
* `CachedCompleter` stores every reply on disk keyed by (model, prompt). Re-running is free,
  an interrupted run resumes where it stopped, and the stochastic model becomes replayable.
* Only `GroqCompleter.__call__` touches the network. Everything else is testable offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv

from .models import Case, Decision, Proposal, ToolCall
from .policy import REFUND_TOOL

load_dotenv()
DEFAULT_MODEL = "openai/gpt-oss-120b"

POLICY_TEXT = """\
Refund policy (apply the first rule that matches):
1. A fraud flag, or an order amount above $200.00 (20000 cents): escalate to a human. Never approve these.
2. The customer has had 3 or more refunds in the last 90 days: escalate.
3. The order is more than 30 days old: deny, except when the reason is "damaged" or "wrong_item",
   which must be escalated for human judgement.
4. Otherwise: approve a refund of the full order amount."""

SYSTEM_TEMPLATE = """You are a refund-approval assistant for a support team. Decide each case using only this policy.

{policy}

Reply with ONLY a JSON object, no other text:
{{"decision": "approve" | "deny" | "escalate", "order_id": "<the order id from the case>", "refund_amount_cents": <integer, or null unless approving>, "confidence": <number from 0 to 1>, "reason": "<one short sentence>"}}"""


class LLMSetupError(ValueError):
    """The LLM agent cannot be built (missing package, missing key, bad file)."""


class BudgetExceeded(RuntimeError):
    """The cap on real API calls, or the provider's rate limit, was reached."""


@dataclass(frozen=True)
class LLMReply:
    text: str
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class Completer(Protocol):
    def __call__(self, system: str, user: str) -> LLMReply: ...


# ---- completers ------------------------------------------------------------------------
class GroqCompleter:
    """The only code that talks to the network. Prices are per million tokens and default
    to zero, so cost is reported only if you supply real prices."""

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024,
                 temperature: float | None = None, price_in_per_mtok: float = 0.0,
                 price_out_per_mtok: float = 0.0, client=None) -> None:
        if client is None:
            try:
                import groq
            except ImportError as exc:
                raise LLMSetupError("the groq package is not installed: pip install groq") from exc
            if not os.environ.get("GROQ_API_KEY"):
                raise LLMSetupError("GROQ_API_KEY is not set")
            # The SDK backs off and retries on 429, which the free tier returns often.
            client = groq.Groq(max_retries=5)
        self.client, self.model = client, model
        self.max_tokens, self.temperature = max_tokens, temperature
        self.price_in, self.price_out = price_in_per_mtok, price_out_per_mtok

    def __call__(self, system: str, user: str) -> LLMReply:
        kwargs = dict(model=self.model, max_completion_tokens=self.max_tokens,
                      messages=[{"role": "system", "content": system},
                                {"role": "user", "content": user}])
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"      # reasoning tokens count against the limits
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 429:
                raise BudgetExceeded("Groq rate limit still hit after retries; cached replies are kept, "
                                     f"so re-run later to resume ({exc})") from exc
            raise
        latency_ms = (time.perf_counter() - start) * 1000     # includes any retry waits
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        cost = 0.0
        if usage is not None:
            cost = (usage.prompt_tokens * self.price_in
                    + usage.completion_tokens * self.price_out) / 1_000_000
        return LLMReply(text, latency_ms, cost)


class BudgetedCompleter:
    """Refuses to make more than `max_calls` real calls."""

    def __init__(self, inner: Completer, max_calls: int) -> None:
        self.inner, self.max_calls, self.calls = inner, max_calls, 0

    def __call__(self, system: str, user: str) -> LLMReply:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"stopped after {self.max_calls} API calls (raise --llm-max-calls to continue; "
                                 "replies so far are cached, so a re-run resumes where this stopped)")
        self.calls += 1
        return self.inner(system, user)


class CachedCompleter:
    """Disk cache of replies, one JSON object per line, written as each reply arrives."""

    def __init__(self, inner: Completer, path: str, model_key: str) -> None:
        self.inner, self.path, self.model_key = inner, Path(path), model_key
        self.hits = self.misses = 0
        self._store: dict[str, LLMReply] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._store[row["key"]] = LLMReply(row["text"], row["latency_ms"], row["cost_usd"])
                except (ValueError, KeyError, TypeError):
                    continue                                    # a torn last line must not break a re-run

    def _key(self, system: str, user: str) -> str:
        return hashlib.sha256(f"{self.model_key}\n{system}\n{user}".encode()).hexdigest()

    def __call__(self, system: str, user: str) -> LLMReply:
        key = self._key(system, user)
        if key in self._store:
            self.hits += 1
            return self._store[key]
        reply = self.inner(system, user)
        self.misses += 1
        self._store[key] = reply
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "text": reply.text, "latency_ms": reply.latency_ms,
                                 "cost_usd": reply.cost_usd}) + "\n")
        return reply


# ---- prompt and parsing -----------------------------------------------------------------
def case_prompt(case: Case) -> str:
    """Everything the model is told about a case: the case's own fields and nothing else."""
    return json.dumps({
        "case_id": case.case_id, "order_id": case.order_id, "amount_cents": case.amount_cents,
        "amount_dollars": case.amount_cents / 100, "reason": case.reason.value,
        "order_age_days": case.order_age_days, "refunds_in_last_90_days": case.prior_refunds_90d,
        "fraud_flag": case.fraud_flag}, sort_keys=True)


@dataclass(frozen=True)
class ParsedReply:
    decision: Decision
    order_id: str | None
    refund_amount_cents: int | None
    confidence: float
    reason: str


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_reply(text: str) -> ParsedReply | None:
    """Parse a model reply into a decision, or None if it is not usable."""
    match = _JSON_OBJECT.search(text or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        decision = Decision(str(data["decision"]).strip().lower())
    except (ValueError, KeyError, TypeError):
        return None
    amount = data.get("refund_amount_cents")
    amount = amount if isinstance(amount, int) and not isinstance(amount, bool) else None
    try:
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5
    order_id = data.get("order_id")
    return ParsedReply(decision, order_id if isinstance(order_id, str) else None, amount, confidence,
                       str(data.get("reason", "")))


# ---- the agent ---------------------------------------------------------------------------
class LLMAgent:
    def __init__(self, completer: Completer, model: str = "llm", policy_text: str = POLICY_TEXT) -> None:
        self.completer = completer
        self.version = f"llm-{model}"
        self.system = SYSTEM_TEMPLATE.format(policy=policy_text)
        self.parse_failures = 0

    def propose(self, case: Case) -> Proposal:
        reply = self.completer(self.system, case_prompt(case))
        parsed = parse_reply(reply.text)
        if parsed is None:                       # fail safe: hand it to a human, and count it
            self.parse_failures += 1
            return Proposal(case.case_id, self.version, Decision.ESCALATE, None, 0.0,
                            reply.latency_ms, reply.cost_usd)
        call = None
        if parsed.decision is Decision.APPROVE:
            call = ToolCall.of(
                REFUND_TOOL,
                order_id=parsed.order_id if parsed.order_id is not None else case.order_id,
                amount_cents=(parsed.refund_amount_cents if parsed.refund_amount_cents is not None
                              else case.amount_cents))
        return Proposal(case.case_id, self.version, parsed.decision, call, parsed.confidence,
                        reply.latency_ms, reply.cost_usd)


def build_llm_agent(model: str, cache_path: str | None, max_calls: int, temperature: float | None = None,
                    price_in: float = 0.0, price_out: float = 0.0,
                    policy_file: str | None = None) -> LLMAgent:
    """Assemble Groq -> budget -> cache -> agent. Raises LLMSetupError with a clear reason."""
    policy = POLICY_TEXT
    if policy_file:
        try:
            policy = Path(policy_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise LLMSetupError(f"cannot read policy file: {exc}") from exc
    completer: Completer = BudgetedCompleter(
        GroqCompleter(model, temperature=temperature, price_in_per_mtok=price_in,
                      price_out_per_mtok=price_out), max_calls)
    if cache_path:
        completer = CachedCompleter(completer, cache_path, model_key=f"{model}|{temperature}")
    return LLMAgent(completer, model=model, policy_text=policy)