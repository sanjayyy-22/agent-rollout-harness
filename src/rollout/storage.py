"""SQLite store for cases, agent proposals and human decisions.

Design notes
- `cases.seq` is the arrival order. Sequential tests (SPRT, R6) depend on it, so every
  read that feeds a gate orders by it.
- `sim_truth` holds simulator ground truth and is a separate table on purpose: the
  harness's gates may only use what a real deployment would have (human decisions and,
  later, gold labels). Truth is for *evaluating the harness*, never for promoting.
- UNIQUE(case_id, agent_version) lets two agent versions be logged on the same case
  (A/B or before/after a model change) without colliding.
- Foreign keys are enforced: you cannot log a proposal for a case that does not exist.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from .models import (Case, Decision, HumanDecision, LabeledCase, Proposal, Reason,
                     RiskTier, ToolCall, to_jsonable)

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id     TEXT NOT NULL UNIQUE,
    workflow_id TEXT NOT NULL,
    tier        INTEGER NOT NULL,
    payload     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS proposals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id       TEXT NOT NULL REFERENCES cases(case_id),
    agent_version TEXT NOT NULL,
    decision      TEXT NOT NULL,
    tool_call     TEXT,
    confidence    REAL NOT NULL,
    latency_ms    REAL NOT NULL,
    cost_usd      REAL NOT NULL,
    UNIQUE (case_id, agent_version)
);
CREATE TABLE IF NOT EXISTS human_decisions (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id   TEXT NOT NULL REFERENCES cases(case_id),
    human_id  TEXT NOT NULL,
    decision  TEXT NOT NULL,
    tool_call TEXT,
    is_gold   INTEGER NOT NULL DEFAULT 0,
    UNIQUE (case_id, human_id)
);
CREATE TABLE IF NOT EXISTS sim_truth (
    case_id    TEXT PRIMARY KEY REFERENCES cases(case_id),
    truth      TEXT NOT NULL,
    difficulty TEXT NOT NULL
);
"""

_TABLES = ("cases", "proposals", "human_decisions", "sim_truth")


# ---- codecs -----------------------------------------------------------------
def _call_to_json(call: ToolCall | None) -> str | None:
    if call is None:
        return None
    return json.dumps({"name": call.name, "args": dict(call.args)}, sort_keys=True)


def _call_from_json(text: str | None) -> ToolCall | None:
    if text is None:
        return None
    d = json.loads(text)
    return ToolCall.of(d["name"], **d["args"])


def _case_from_json(text: str) -> Case:
    d = json.loads(text)
    d["reason"] = Reason(d["reason"])
    return Case(**d)


@dataclass(frozen=True)
class Pair:
    """One case where both the agent and a human have decided."""

    case_id: str
    tier: RiskTier
    agent: Decision
    human: Decision
    agent_call: ToolCall | None
    human_call: ToolCall | None


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._in_tx = False

    # -- lifecycle ------------------------------------------------------------
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group many writes into one commit; roll everything back on any error."""
        self._in_tx = True
        try:
            yield
        except BaseException:
            self.conn.rollback()
            raise
        else:
            self.conn.commit()
        finally:
            self._in_tx = False

    def _done(self) -> None:
        if not self._in_tx:
            self.conn.commit()

    # -- writes ---------------------------------------------------------------
    def add_case(self, labeled: LabeledCase, workflow_id: str = "refunds") -> None:
        case = labeled.case
        payload = json.dumps(to_jsonable(case), sort_keys=True)
        self.conn.execute(
            "INSERT INTO cases (case_id, workflow_id, tier, payload) VALUES (?, ?, ?, ?)",
            (case.case_id, workflow_id, int(labeled.tier), payload))
        self.conn.execute(
            "INSERT INTO sim_truth (case_id, truth, difficulty) VALUES (?, ?, ?)",
            (case.case_id, labeled.truth.value, labeled.difficulty.value))
        self._done()

    def log_proposal(self, p: Proposal) -> None:
        self.conn.execute(
            "INSERT INTO proposals (case_id, agent_version, decision, tool_call, confidence,"
            " latency_ms, cost_usd) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (p.case_id, p.agent_version, p.decision.value, _call_to_json(p.tool_call),
             p.confidence, p.latency_ms, p.cost_usd))
        self._done()

    def log_human_decision(self, d: HumanDecision, is_gold: bool = False) -> None:
        self.conn.execute(
            "INSERT INTO human_decisions (case_id, human_id, decision, tool_call, is_gold)"
            " VALUES (?, ?, ?, ?, ?)",
            (d.case_id, d.human_id, d.decision.value, _call_to_json(d.tool_call), int(is_gold)))
        self._done()

    # -- reads ----------------------------------------------------------------
    def get_case(self, case_id: str) -> Case:
        row = self.conn.execute("SELECT payload FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return _case_from_json(row[0])

    def simulator_truth(self, case_id: str) -> Decision:
        """Ground truth. For evaluating the harness only; gates must not call this."""
        row = self.conn.execute("SELECT truth FROM sim_truth WHERE case_id = ?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return Decision(row[0])

    def paired(self, agent_version: str, *, workflow_id: str | None = None,
               tier: RiskTier | None = None, human_id: str | None = None) -> list[Pair]:
        """Cases with both an agent proposal and a human decision, in arrival order."""
        sql = ("SELECT c.case_id, c.tier, p.decision, h.decision, p.tool_call, h.tool_call"
               " FROM cases c"
               " JOIN proposals p ON p.case_id = c.case_id"
               " JOIN human_decisions h ON h.case_id = c.case_id"
               " WHERE p.agent_version = ?")
        params: list = [agent_version]
        if workflow_id is not None:
            sql += " AND c.workflow_id = ?"
            params.append(workflow_id)
        if tier is not None:
            sql += " AND c.tier = ?"
            params.append(int(tier))
        if human_id is not None:
            sql += " AND h.human_id = ?"
            params.append(human_id)
        sql += " ORDER BY c.seq"
        return [Pair(case_id=r[0], tier=RiskTier(r[1]), agent=Decision(r[2]), human=Decision(r[3]),
                     agent_call=_call_from_json(r[4]), human_call=_call_from_json(r[5]))
                for r in self.conn.execute(sql, params)]

    def proposals_with_cases(self, agent_version: str, *,
                             workflow_id: str | None = None) -> list[tuple[Case, Proposal]]:
        """Every proposal by this agent version with its case, in arrival order."""
        sql = ("SELECT c.payload, p.case_id, p.agent_version, p.decision, p.tool_call,"
               " p.confidence, p.latency_ms, p.cost_usd"
               " FROM cases c JOIN proposals p ON p.case_id = c.case_id"
               " WHERE p.agent_version = ?")
        params: list = [agent_version]
        if workflow_id is not None:
            sql += " AND c.workflow_id = ?"
            params.append(workflow_id)
        sql += " ORDER BY c.seq"
        return [(_case_from_json(r[0]),
                 Proposal(case_id=r[1], agent_version=r[2], decision=Decision(r[3]),
                          tool_call=_call_from_json(r[4]), confidence=r[5],
                          latency_ms=r[6], cost_usd=r[7]))
                for r in self.conn.execute(sql, params)]

    def counts(self) -> dict[str, int]:
        return {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in _TABLES}