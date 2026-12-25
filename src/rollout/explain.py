"""Explain why a tier is (not) promoted, in plain terms, from saved evidence.

Every gate becomes a check that is PASS, FAIL or PENDING (waiting for enough data to judge),
and each FAIL says roughly how much more evidence is needed *if the current rate holds*.
That last part is an estimate, not a promise: rates drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .stats import Z_95, newcombe_difference, wilson_interval

PASS, FAIL, PENDING = "pass", "FAIL", "pending"


@dataclass(frozen=True)
class GateCheck:
    name: str
    state: str
    detail: str
    remedy: str | None = None


def _bounds(p: float, n: int, z: float = Z_95) -> tuple[float, float]:
    z2 = z * z
    denom = 1 + z2 / n
    centre = p + z2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


def samples_to_clear_lower(rate: float, target: float, limit: int = 10_000_000) -> int | None:
    """Smallest total n at which the Wilson LOWER bound of a rate held at `rate` reaches
    `target`. None if it never will (the rate itself is at or below the target)."""
    if rate <= target or _bounds(rate, limit)[0] < target:
        return None
    lo, hi = 1, limit
    while lo < hi:
        mid = (lo + hi) // 2
        if _bounds(rate, mid)[0] >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def samples_to_clear_upper(rate: float, ceiling: float, limit: int = 10_000_000) -> int | None:
    """Smallest total n at which the Wilson UPPER bound of a rate held at `rate` falls to
    `ceiling`. None if it never will."""
    if rate >= ceiling or _bounds(rate, limit)[1] > ceiling:
        return None
    lo, hi = 1, limit
    while lo < hi:
        mid = (lo + hi) // 2
        if _bounds(rate, mid)[1] <= ceiling:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _more(need_total: int | None, have: int, unit: str, rate: float, target_text: str) -> str:
    if need_total is None:
        return (f"cannot clear at the current rate ({rate:.1%} vs {target_text}); "
                "the agent itself would have to improve")
    return f"about {max(0, need_total - have)} more {unit} if the current rate ({rate:.1%}) holds"


def _count(name: str, have: int, need: int, unit: str) -> GateCheck:
    ok = have >= need
    return GateCheck(name, PASS if ok else FAIL, f"{have} of {need} {unit}",
                     None if ok else f"{need - have} more {unit}")


def _shadow(s: dict, g: dict) -> list[GateCheck]:
    n, k = s["n"], s["k"]
    out = [_count("evidence", n, g["min_n"], "cases in this tier")]
    if n < g["min_n"]:
        out.append(GateCheck("agreement lower bound", PENDING, "judged once there is enough evidence"))
    else:
        lo, rate = s["lower"], k / n
        ok = lo >= g["target_lower"]
        out.append(GateCheck(
            "agreement lower bound", PASS if ok else FAIL,
            f"{lo:.3f} vs target {g['target_lower']:.2f} (agreement {rate:.1%}, {k}/{n})",
            None if ok else _more(samples_to_clear_lower(rate, g["target_lower"]), n, "cases", rate,
                                  f"target {g['target_lower']:.0%}")))
    ok = s["clean_run"] >= g["clean_window"]
    out.append(GateCheck("clean run", PASS if ok else FAIL,
                         f"{s['clean_run']} consecutive cases without a policy violation "
                         f"(need {g['clean_window']})",
                         None if ok else f"{g['clean_window'] - s['clean_run']} more cases without a violation"))
    return out


def _copilot(s: dict, g: dict) -> list[GateCheck]:
    rv, un, sd, cg = s["reviewed"], s["unedited"], s["seeded"], s["caught"]
    out = [_count("reviewed drafts", rv, g["cp_min_reviewed"], "drafts")]
    if rv < g["cp_min_reviewed"]:
        out += [GateCheck("approval-without-edit", PENDING, "judged once enough drafts are reviewed"),
                GateCheck("mean edit distance", PENDING, "judged once enough drafts are reviewed")]
    else:
        lo, _ = wilson_interval(un, rv)
        rate = un / rv
        ok = lo >= g["cp_unedited_target"]
        out.append(GateCheck(
            "approval-without-edit", PASS if ok else FAIL,
            f"lower bound {lo:.3f} vs target {g['cp_unedited_target']:.2f} ({rate:.1%}, {un}/{rv})",
            None if ok else _more(samples_to_clear_lower(rate, g["cp_unedited_target"]), rv, "drafts",
                                  rate, f"target {g['cp_unedited_target']:.0%}")))
        me = s["mean_edit"]
        ok = me <= g["cp_max_mean_edit"]
        out.append(GateCheck("mean edit distance", PASS if ok else FAIL,
                             f"{me:.2f} vs cap {g['cp_max_mean_edit']:.2f}"))
    out.append(_count("seeded bad drafts reviewed", sd, g["cp_min_seeded"], "seeded drafts"))
    if sd < g["cp_min_seeded"]:
        out.append(GateCheck("reviewer catch rate", PENDING, "judged once enough seeded drafts are reviewed"))
    else:
        lo, _ = wilson_interval(cg, sd)
        rate = cg / sd
        ok = lo >= g["cp_catch_target"]
        out.append(GateCheck(
            "reviewer catch rate", PASS if ok else FAIL,
            f"lower bound {lo:.3f} vs target {g['cp_catch_target']:.2f} (caught {cg}/{sd})"
            + ("" if ok else "; possible rubber-stamping"),
            None if ok else _more(samples_to_clear_lower(rate, g["cp_catch_target"]), sd,
                                  "seeded drafts", rate, f"target {g['cp_catch_target']:.0%}")))
    return out


def _canary(s: dict, g: dict) -> list[GateCheck]:
    an, hn, au, ae = s["agent_n"], s["holdback_n"], s["audited"], s["audit_errors"]
    out = [_count("agent-handled cases", an, g["ca_min_agent"], "cases"),
           _count("holdback cases", hn, g["ca_min_holdback"], "cases"),
           _count("audited cases", au, g["ca_min_audited"], "audits")]
    if au < g["ca_min_audited"]:
        out.append(GateCheck("audit error upper bound", PENDING, "judged once enough audits are in"))
    else:
        _, hi = wilson_interval(ae, au)
        rate = ae / au
        ok = hi <= g["ca_audit_error_budget"]
        out.append(GateCheck(
            "audit error upper bound", PASS if ok else FAIL,
            f"{hi:.3f} vs budget {g['ca_audit_error_budget']:.2f} ({ae}/{au} audits found an error)",
            None if ok else _more(samples_to_clear_upper(rate, g["ca_audit_error_budget"]), au, "audits",
                                  rate, f"budget {g['ca_audit_error_budget']:.0%}")))
    if an < g["ca_min_agent"] or hn < g["ca_min_holdback"]:
        out.append(GateCheck("bad outcomes vs holdback", PENDING, "judged once both groups are large enough"))
    else:
        _, upper = newcombe_difference(s["agent_bad"], an, s["holdback_bad"], hn)
        ok = upper <= g["ca_margin"]
        out.append(GateCheck(
            "bad outcomes vs holdback", PASS if ok else FAIL,
            f"agent could be worse by up to {upper:+.3f} (margin {g['ca_margin']:.2f}; "
            f"agent {s['agent_bad']}/{an}, holdback {s['holdback_bad']}/{hn})",
            None if ok else "a lower agent bad-outcome rate, or more cases to narrow the interval"))
    if an == 0:
        out.append(GateCheck("latency and cost", PENDING, "no agent-handled cases yet"))
    else:
        p95, cost = s["p95_latency_ms"], s["mean_cost_usd"]
        ok = p95 <= g["ca_p95_latency_ms"] and cost <= g["ca_max_mean_cost_usd"]
        out.append(GateCheck("latency and cost", PASS if ok else FAIL,
                             f"p95 {p95:.0f} ms (budget {g['ca_p95_latency_ms']:.0f}), "
                             f"mean cost ${cost:.3f} (budget ${g['ca_max_mean_cost_usd']:.3f})"))
    return out


def gate_checks(status: dict, gates: dict, killed: bool = False) -> list[GateCheck]:
    out: list[GateCheck] = []
    if killed:
        out.append(GateCheck("kill switch", FAIL, "engaged: promotions are frozen until resumed",
                             "an operator must resume"))
    if status["tier"] in gates["capped_tiers"]:
        out.append(GateCheck("tier cap", FAIL, "this tier is always handled by humans"))
        return out
    stage = status["stage"]
    if stage == "shadow":
        out += _shadow(status, gates)
    elif stage == "co-pilot":
        out += _copilot(status, gates)
    elif stage == "canary":
        out += _canary(status, gates)
    else:
        out.append(GateCheck("final stage", PASS, "nothing lies beyond autonomous"))
    return out


def _evidence(s: dict) -> str:
    stage = s["stage"]
    if stage == "co-pilot" or (s["reviewed"] and stage == "shadow"):
        edit = "n/a" if s["mean_edit"] is None else f"{s['mean_edit']:.2f}"
        un = f"{100 * s['unedited'] / s['reviewed']:.1f}%" if s["reviewed"] else "n/a"
        return (f"{s['reviewed']} drafts reviewed, {un} approved without edit, mean edit {edit}; "
                f"caught {s['caught']}/{s['seeded']} seeded bad drafts")
    if stage in ("canary", "autonomous"):
        ag = f"{100 * s['agent_bad'] / s['agent_n']:.1f}%" if s["agent_n"] else "n/a"
        ho = f"{100 * s['holdback_bad'] / s['holdback_n']:.1f}%" if s["holdback_n"] else "n/a"
        return (f"agent handled {s['agent_n']}, holdback {s['holdback_n']}; audits "
                f"{s['audit_errors']}/{s['audited']} found an error; bad outcomes agent {ag} vs holdback {ho}")
    agreement = f"{100 * s['k'] / s['n']:.1f}%" if s["n"] else "n/a"
    return (f"{s['n']} cases since the last stage change; agreement {agreement} "
            f"(95% CI {s['lower']:.3f} to {s['upper']:.3f}); clean run {s['clean_run']}")


def format_explanation(run_id: int, status: dict, gates: dict, killed: bool = False) -> str:
    checks = gate_checks(status, gates, killed)
    blocked = any(c.state == FAIL for c in checks)
    verdict = "blocked" if blocked else ("final stage" if status["stage"] == "autonomous"
                                         else "ready for the next planned look")
    lines = [f"tier{status['tier']}  {status['stage']}  ({verdict})  [run {run_id}]",
             f"  evidence: {_evidence(status)}"]
    for c in checks:
        lines.append(f"  [{c.state:^7}] {c.name}: {c.detail}")
        if c.remedy:
            lines.append(f"            -> {c.remedy}")
    return "\n".join(lines)