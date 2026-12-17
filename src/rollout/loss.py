"""Loss matrix: what a wrong decision costs.

Gates later use *expected loss within an error budget*, not accuracy, because the
mistakes are not equally bad: wrongly approving a refund costs real money (and fraud
handling), wrongly denying costs an unhappy customer, wrongly escalating costs
some human time. Units are abstract and configurable.

                       correct: approve   deny        escalate
  agent: approve             0            HIGH        HIGH      (+ scales with refund amount)
  agent: deny              medium         0           low
  agent: escalate          low            low         0
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import Case, Decision


@dataclass(frozen=True)
class LossConfig:
    approve_when_deny: float = 10.0        # refund paid out that should not have been
    approve_when_escalate: float = 8.0     # unreviewed approval of a risky case
    per_dollar: float = 0.1                # added to both rows above, per refunded dollar
    deny_when_approve: float = 3.0         # unhappy customer
    deny_when_escalate: float = 1.0
    escalate_when_approve: float = 1.0     # human time
    escalate_when_deny: float = 1.0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


DEFAULT_LOSS = LossConfig()


def loss(agent: Decision, correct: Decision, case: Case, cfg: LossConfig = DEFAULT_LOSS) -> float:
    if agent is correct:
        return 0.0
    dollars = case.amount_cents / 100
    if agent is Decision.APPROVE:
        base = cfg.approve_when_deny if correct is Decision.DENY else cfg.approve_when_escalate
        return base + cfg.per_dollar * dollars
    if agent is Decision.DENY:
        return cfg.deny_when_approve if correct is Decision.APPROVE else cfg.deny_when_escalate
    return cfg.escalate_when_approve if correct is Decision.APPROVE else cfg.escalate_when_deny


def mean_loss(rows: Iterable[tuple[Decision, Decision, Case]], cfg: LossConfig = DEFAULT_LOSS) -> float:
    """Mean loss over (agent_decision, correct_decision, case) rows. Empty input -> 0.0."""
    total = n = 0
    for agent, correct, case in rows:
        total += loss(agent, correct, case, cfg)
        n += 1
    return total / n if n else 0.0