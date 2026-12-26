"""Historical cases as JSON lines, so the harness can be pointed at real (anonymized) data.

One case per line:
  {"case_id": "...", "order_id": "...", "amount_cents": 4500, "reason": "damaged",
   "order_age_days": 12, "prior_refunds_90d": 0, "fraud_flag": false, "human_decision": "approve"}

`human_decision` is what the human actually decided. There is deliberately no "truth" field:
real history does not have one, so everything measured from it is agreement with humans.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .generator import CaseGenerator
from .humans import SimulatedHuman
from .models import Case, Decision, Reason
from .scenarios import SCENARIOS

_REQUIRED = ("case_id", "order_id", "amount_cents", "reason", "order_age_days",
             "prior_refunds_90d", "human_decision")


@dataclass(frozen=True)
class HistoricalCase:
    case: Case
    human_decision: Decision


def _parse_line(raw: str) -> HistoricalCase:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("each line must be a JSON object")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ValueError(f"missing field(s): {', '.join(missing)}")
    case = Case(case_id=data["case_id"], order_id=data["order_id"], amount_cents=data["amount_cents"],
                reason=Reason(data["reason"]), order_age_days=data["order_age_days"],
                prior_refunds_90d=data["prior_refunds_90d"], fraud_flag=bool(data.get("fraud_flag", False)))
    return HistoricalCase(case, Decision(data["human_decision"]))


def load_cases(path: str) -> list[HistoricalCase]:
    """Read and validate a JSONL file. Errors name the file and line."""
    rows: list[HistoricalCase] = []
    seen: set[str] = set()
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    for number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = _parse_line(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if row.case.case_id in seen:
            raise ValueError(f"{path}:{number}: duplicate case_id {row.case.case_id}")
        seen.add(row.case.case_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no cases found")
    return rows


def export_synthetic(path: str, seed: int, n: int, scenario: str = "baseline") -> int:
    """Write simulated history in the real-data format (human decisions only, no truth)."""
    sc = SCENARIOS[scenario]
    human = SimulatedHuman("human-1", seed, sc.human)
    with open(path, "w", encoding="utf-8") as fh:
        for labeled in CaseGenerator(seed, sc.generator).cases(n):
            c = labeled.case
            fh.write(json.dumps({
                "case_id": c.case_id, "order_id": c.order_id, "amount_cents": c.amount_cents,
                "reason": c.reason.value, "order_age_days": c.order_age_days,
                "prior_refunds_90d": c.prior_refunds_90d, "fraud_flag": c.fraud_flag,
                "human_decision": human.decide(labeled).decision.value}, sort_keys=True) + "\n")
    return n