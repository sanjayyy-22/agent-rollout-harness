"""Plain-text report for a rollout run."""
from __future__ import annotations

from .controller import StageController
from .models import RiskTier


def format_run(scenario: str, seed: int, n: int, agent_label: str, controller: StageController) -> str:
    lines = [f"rollout run   scenario={scenario}  seed={seed}  cases={n}  agent={agent_label}", "",
             "transitions"]
    if not controller.transitions:
        lines.append("  (none)")
    for t in controller.transitions:
        lines.append(f"  case {t.index:>5}  tier{int(t.tier)}  {t.from_stage.value:<9} -> "
                     f"{t.to_stage.value:<9}  {t.reason}")
    lines += ["", "final status (evidence counts since each tier's last stage change)"]
    for tier in RiskTier:
        s = controller.status(tier)
        agreement = f"{100 * s.k / s.n:.1f}%" if s.n else "n/a"
        lines.append(f"  tier{int(tier)}  {s.stage.value:<9}  n={s.n:<5} agreement {agreement:<6} "
                     f"95% CI [{s.lower:.3f}, {s.upper:.3f}]")
        if s.reviewed or s.seeded:
            edit = "n/a" if s.mean_edit is None else f"{s.mean_edit:.2f}"
            unedited = f"{100 * s.unedited / s.reviewed:.1f}%" if s.reviewed else "n/a"
            lines.append(f"         co-pilot review: {s.reviewed} drafts, {unedited} approved without edit, "
                         f"mean edit {edit}; caught {s.caught}/{s.seeded} seeded bad drafts")
        for blocker in s.blockers:
            lines.append(f"         blocked: {blocker}")
    return "\n".join(lines)