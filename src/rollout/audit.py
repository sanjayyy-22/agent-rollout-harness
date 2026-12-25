"""Persistent audit trail: every run, every stage transition, and the final gate status.

Because a run is plain data (`RunSpec`) and the simulation is deterministic, a stored
transition can later be *replayed*: re-run the spec and check the same transition comes out.
Case-level logging for shadow mode lives in `storage.py`; this file is about decisions.
(A real deployment would stamp wall-clock times; the simulation uses the case index.)
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass

from .controller import GateConfig, StageController
from .models import RiskTier, to_jsonable
from .runspec import RunSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    spec   TEXT NOT NULL,
    gates  TEXT NOT NULL,
    killed INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS stage_transitions (
    run_id     INTEGER NOT NULL REFERENCES runs(run_id),
    seq        INTEGER NOT NULL,
    case_index INTEGER NOT NULL,
    tier       INTEGER NOT NULL,
    from_stage TEXT NOT NULL,
    to_stage   TEXT NOT NULL,
    reason     TEXT NOT NULL,
    snapshot   TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS final_status (
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    tier   INTEGER NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (run_id, tier)
);
"""


@dataclass(frozen=True)
class StoredTransition:
    run_id: int
    seq: int
    index: int
    tier: int
    from_stage: str
    to_stage: str
    reason: str
    snapshot: dict


class AuditStore:
    def __init__(self, path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "AuditStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- writing ----------------------------------------------------------------
    def save_run(self, spec: RunSpec, controller: StageController) -> int:
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO runs (spec, gates, killed) VALUES (?, ?, ?)",
                (json.dumps(asdict(spec), sort_keys=True),
                 json.dumps(to_jsonable(controller.gates), sort_keys=True), int(controller.killed)))
            run_id = cur.lastrowid
            for seq, t in enumerate(controller.transitions, start=1):
                self.conn.execute(
                    "INSERT INTO stage_transitions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, seq, t.index, int(t.tier), t.from_stage.value, t.to_stage.value, t.reason,
                     json.dumps(to_jsonable(t.snapshot), sort_keys=True)))
            for tier in RiskTier:
                self.conn.execute("INSERT INTO final_status VALUES (?, ?, ?)",
                                  (run_id, int(tier),
                                   json.dumps(to_jsonable(controller.status(tier)), sort_keys=True)))
        return run_id

    # -- reading ----------------------------------------------------------------
    def latest_run_id(self) -> int | None:
        row = self.conn.execute("SELECT MAX(run_id) FROM runs").fetchone()
        return row[0]

    def _run_row(self, run_id: int):
        row = self.conn.execute("SELECT spec, gates, killed FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run {run_id}")
        return row

    def run_spec(self, run_id: int) -> RunSpec:
        return RunSpec(**json.loads(self._run_row(run_id)[0]))

    def gates(self, run_id: int) -> dict:
        return json.loads(self._run_row(run_id)[1])

    def killed(self, run_id: int) -> bool:
        return bool(self._run_row(run_id)[2])

    def final_status(self, run_id: int, tier: int) -> dict:
        row = self.conn.execute("SELECT status FROM final_status WHERE run_id = ? AND tier = ?",
                                (run_id, tier)).fetchone()
        if row is None:
            raise KeyError(f"no status for run {run_id}, tier {tier}")
        return json.loads(row[0])

    def transitions(self, run_id: int) -> list[StoredTransition]:
        self._run_row(run_id)
        rows = self.conn.execute(
            "SELECT run_id, seq, case_index, tier, from_stage, to_stage, reason, snapshot "
            "FROM stage_transitions WHERE run_id = ? ORDER BY seq", (run_id,))
        return [StoredTransition(r[0], r[1], r[2], r[3], r[4], r[5], r[6], json.loads(r[7])) for r in rows]

    def get_transition(self, run_id: int, seq: int) -> StoredTransition:
        for t in self.transitions(run_id):
            if t.seq == seq:
                return t
        raise KeyError(f"run {run_id} has no transition #{seq}")