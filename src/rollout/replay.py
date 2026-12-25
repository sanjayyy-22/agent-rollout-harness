"""Replay: prove that a stored transition really follows from the stored run."""
from __future__ import annotations

import json
from dataclasses import dataclass

from .audit import AuditStore, StoredTransition
from .models import to_jsonable


@dataclass(frozen=True)
class ReplayResult:
    transition: StoredTransition
    reproduced: bool
    detail: str


def replay_transition(store: AuditStore, run_id: int, seq: int) -> ReplayResult:
    """Re-run the saved run up to the transition's case and compare, including the evidence
    snapshot. A mismatch means the record or the code no longer agrees with what happened."""
    stored = store.get_transition(run_id, seq)
    spec = store.run_spec(run_id)
    controller = spec.execute(n=stored.index).controller
    for t in controller.transitions:
        if (t.index, int(t.tier), t.from_stage.value, t.to_stage.value, t.reason) == \
                (stored.index, stored.tier, stored.from_stage, stored.to_stage, stored.reason):
            snapshot = json.loads(json.dumps(to_jsonable(t.snapshot), sort_keys=True))
            if snapshot == stored.snapshot:
                return ReplayResult(stored, True, f"re-ran {stored.index} cases of the saved run")
            return ReplayResult(stored, False, "the transition recurs but its evidence differs")
    return ReplayResult(stored, False, f"re-ran {stored.index} cases and this transition did not occur")