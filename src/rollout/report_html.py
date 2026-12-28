"""A single-file HTML report for a saved run.

No server, no JavaScript, no external fonts or images: one file you can email, attach to a
README or open offline. Everything shown comes from the audit database, and every dynamic
string is HTML-escaped, so a hostile reason or label cannot inject markup.
"""
from __future__ import annotations

import html

from .audit import AuditStore, StoredTransition
from .explain import FAIL, PASS, PENDING, _evidence, gate_checks
from .models import RiskTier

STAGE_RANK = {"shadow": 0, "co-pilot": 1, "canary": 2, "autonomous": 3}
STAGE_COLOURS = {"shadow": "#9aa0a6", "co-pilot": "#4a86e8", "canary": "#f0a30a", "autonomous": "#2e9e5b"}

CSS = """
:root { --fg:#1d2330; --muted:#5f6b7a; --line:#d9dee6; --bg:#ffffff; --card:#f6f8fb;
        --pass:#1c7c43; --fail:#b3261e; --pend:#7a5c00; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e7eaf0; --muted:#9aa5b5; --line:#2b3340; --bg:#12161c; --card:#1a2029;
          --pass:#5cc98a; --fail:#ff8a80; --pend:#e6c45c; } }
* { box-sizing: border-box; }
body { font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--fg);
       background: var(--bg); max-width: 1000px; margin: 0 auto; padding: 28px 20px 60px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 19px; margin: 34px 0 10px; }
h3 { font-size: 16px; margin: 22px 0 6px; }
.sub { color: var(--muted); margin: 0 0 18px; }
.note { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px;
        color: var(--muted); font-size: 13.5px; }
.banner { border: 1px solid var(--fail); color: var(--fail); border-radius: 8px; padding: 10px 14px;
          margin: 14px 0; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 12.5px; text-transform: uppercase; letter-spacing: .03em; }
.pill { display: inline-block; padding: 1px 9px; border-radius: 99px; font-size: 12.5px; font-weight: 600;
        color: #fff; white-space: nowrap; }
.state { font-weight: 700; font-size: 12.5px; } .pass { color: var(--pass); } .FAIL { color: var(--fail); }
.pending { color: var(--pend); }
.remedy { color: var(--muted); } .reason { max-width: 520px; }
details summary { cursor: pointer; color: var(--muted); font-size: 13px; }
dl.snap { display: grid; grid-template-columns: max-content 1fr; gap: 2px 14px; margin: 6px 0 2px;
          font-size: 13px; } dl.snap dt { color: var(--muted); } dl.snap dd { margin: 0; }
svg { width: 100%; height: auto; display: block; } svg text { fill: var(--fg); font-size: 12px; }
.axis { stroke: var(--line); } .legend span { margin-right: 16px; font-size: 13px; }
.dot { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; }
footer { margin-top: 40px; color: var(--muted); font-size: 12.5px; }
@media print { body { max-width: none; } details { display: block; } }
"""


def e(value) -> str:
    return html.escape(str(value), quote=True)


def pill(stage: str) -> str:
    return f'<span class="pill" style="background:{STAGE_COLOURS.get(stage, "#666")}">{e(stage)}</span>'


# ---- timeline --------------------------------------------------------------------------------
def stage_segments(transitions: list[StoredTransition], tier: int, n: int) -> list[tuple[int, int, str]]:
    """(start, end, stage) pieces covering cases 0..n for one tier. Zero-width pieces are dropped."""
    points = [(0, "shadow")] + [(t.index, t.to_stage) for t in transitions if t.tier == tier]
    out = []
    for i, (start, stage) in enumerate(points):
        end = points[i + 1][0] if i + 1 < len(points) else n
        if end > start:
            out.append((start, end, stage))
    return out


def timeline_svg(transitions: list[StoredTransition], n: int) -> str:
    width, left, right, lane, gap, top = 960, 64, 16, 26, 14, 26
    plot = width - left - right
    height = top + 3 * (lane + gap) + 6
    x = lambda case: left + plot * (case / max(n, 1))
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Stage of each tier over the run" '
             'xmlns="http://www.w3.org/2000/svg">']
    for k in range(5):                                           # axis ticks
        case = round(n * k / 4)
        parts.append(f'<line class="axis" x1="{x(case):.1f}" y1="{top - 6}" x2="{x(case):.1f}" '
                     f'y2="{height - 8}"/><text x="{x(case):.1f}" y="{top - 11}" text-anchor="middle">{case}</text>')
    for tier in RiskTier:
        y = top + int(tier) * (lane + gap)
        parts.append(f'<text x="{left - 10}" y="{y + lane / 2 + 4}" text-anchor="end">tier {int(tier)}</text>')
        for start, end, stage in stage_segments(transitions, int(tier), n):
            parts.append(f'<rect x="{x(start):.1f}" y="{y}" width="{max(x(end) - x(start), 1):.1f}" '
                         f'height="{lane}" rx="3" fill="{STAGE_COLOURS.get(stage, "#666")}">'
                         f'<title>tier {int(tier)}: {e(stage)}, cases {start} to {end}</title></rect>')
        for t in (t for t in transitions if t.tier == int(tier)):
            up = STAGE_RANK.get(t.to_stage, 0) > STAGE_RANK.get(t.from_stage, 0)
            cx = x(t.index)
            tip = (f'<title>case {t.index}: {e(t.from_stage)} to {e(t.to_stage)}. {e(t.reason)}</title>')
            if up:
                parts.append(f'<polygon points="{cx - 6:.1f},{y - 2} {cx + 6:.1f},{y - 2} {cx:.1f},{y - 12}" '
                             f'fill="#2e9e5b" stroke="#fff" stroke-width="1">{tip}</polygon>')
            else:
                parts.append(f'<polygon points="{cx - 6:.1f},{y + lane + 2} {cx + 6:.1f},{y + lane + 2} '
                             f'{cx:.1f},{y + lane + 12}" fill="#d93025" stroke="#fff" stroke-width="1">{tip}</polygon>')
    parts.append("</svg>")
    return "".join(parts)


# ---- sections --------------------------------------------------------------------------------
def _snapshot_html(snapshot: dict) -> str:
    rows = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in snapshot.items())
    return f'<dl class="snap">{rows}</dl>'


def _still_needed(checks, stage: str = "") -> str:
    failing = [c for c in checks if c.state == FAIL]
    if not failing:
        if stage == "autonomous":
            return "Final stage: nothing further"
        return "Nothing: judged again at the next planned look"
    return "; ".join(f"{c.name}: {c.remedy or c.detail}" for c in failing)


def render_report(store: AuditStore, run_id: int) -> str:
    spec = store.run_spec(run_id)
    gates, killed = store.gates(run_id), store.killed(run_id)
    transitions = store.transitions(run_id)
    statuses = {t: store.final_status(run_id, int(t)) for t in RiskTier}
    promotions = sum(STAGE_RANK[t.to_stage] > STAGE_RANK[t.from_stage] for t in transitions)
    demotions = len(transitions) - promotions

    rows = []
    for tier in RiskTier:
        s = statuses[tier]
        checks = gate_checks(s, gates, killed)
        moves = [t for t in transitions if t.tier == int(tier)]
        since = f"case {moves[-1].index}" if moves else "start"
        rows.append(f"<tr><td>tier {int(tier)}</td><td>{pill(s['stage'])}</td><td>{e(since)}</td>"
                    f"<td>{e(_evidence(s))}</td><td>{e(_still_needed(checks, s['stage']))}</td></tr>")

    trow = []
    for t in transitions:
        up = STAGE_RANK.get(t.to_stage, 0) > STAGE_RANK.get(t.from_stage, 0)
        trow.append(
            f"<tr><td>#{t.seq}</td><td>{t.index}</td><td>tier {t.tier}</td>"
            f"<td>{pill(t.from_stage)} &rarr; {pill(t.to_stage)} {'&#9650;' if up else '&#9660;'}</td>"
            f'<td class="reason">{e(t.reason)}<details><summary>evidence at that moment</summary>'
            f"{_snapshot_html(t.snapshot)}</details></td></tr>")
    transitions_html = ("<table><tr><th>#</th><th>case</th><th>tier</th><th>move</th><th>why</th></tr>"
                        + "".join(trow) + "</table>") if trow else "<p>No stage changes in this run.</p>"

    explain = []
    for tier in RiskTier:
        s = statuses[tier]
        body = "".join(
            f'<tr><td class="state {e(c.state)}">{e(c.state.upper() if c.state != PENDING else "pending")}</td>'
            f"<td>{e(c.name)}</td><td>{e(c.detail)}"
            + (f'<div class="remedy">&rarr; {e(c.remedy)}</div>' if c.remedy else "") + "</td></tr>"
            for c in gate_checks(s, gates, killed))
        explain.append(f"<h3>tier {int(tier)} {pill(s['stage'])}</h3>"
                       f"<p class=\"sub\">{e(_evidence(s))}</p>"
                       f"<table><tr><th>check</th><th>gate</th><th>detail</th></tr>{body}</table>")

    legend = "".join(f'<span><i class="dot" style="background:{c}"></i>{e(s)}</span>'
                     for s, c in STAGE_COLOURS.items())
    banner = ('<div class="banner">Kill switch engaged: promotions are frozen until an operator resumes them.'
              "</div>") if killed else ""
    label = (f"scenario {spec.scenario}, seed {spec.seed}, {spec.n} cases, agent {spec.agent}"
             + (", Co-Pilot review" if spec.copilot or spec.canary else "") + (", Canary" if spec.canary else ""))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rollout report: run {run_id}</title><style>{CSS}</style></head><body>
<h1>Agent rollout report</h1>
<p class="sub">Run {run_id}: {e(label)}</p>
<p class="note">All cases in this report are simulated. Estimates of remaining evidence assume current
rates hold; they are guides, not promises. Agreement with people is a proxy for quality, not accuracy.</p>
{banner}
<h2>Summary</h2>
<p>{promotions} promotion{"s" if promotions != 1 else ""} and {demotions} demotion{"s" if demotions != 1 else ""}
over {spec.n} cases. Tier 2 (large amounts and fraud flags) is always handled by people.</p>
<table><tr><th>tier</th><th>stage</th><th>since</th><th>evidence</th><th>still needed</th></tr>{"".join(rows)}</table>
<h2>Timeline</h2>
<p class="legend">{legend} &nbsp; <span>&#9650; promotion</span><span>&#9660; demotion</span></p>
{timeline_svg(transitions, spec.n)}
<h2>Every stage change, with its evidence</h2>
{transitions_html}
<h2>Why each tier is where it is</h2>
{"".join(explain)}
<footer>Generated by <code>rollout report</code> from the saved audit trail. Each transition can be
re-run with <code>rollout replay</code> to confirm it follows from the recorded run.</footer>
</body></html>
"""


def write_report(store: AuditStore, run_id: int, path: str) -> int:
    text = render_report(store, run_id)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return len(text.encode("utf-8"))