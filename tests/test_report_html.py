import contextlib
import io
import re
import tempfile
from html.parser import HTMLParser
from pathlib import Path

from rollout.audit import AuditStore, StoredTransition
from rollout.cli import main
from rollout.report_html import render_report, stage_segments, write_report
from rollout.runspec import RunSpec

VOID = {"meta"}


class Balanced(HTMLParser):
    """Fails loudly on mismatched or unclosed tags."""

    def __init__(self):
        super().__init__()
        self.stack, self.errors = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass                                                  # <line .../> closes itself

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.errors.append((tag, list(self.stack[-3:])))
        else:
            self.stack.pop()


def saved(spec, store=None):
    store = store or AuditStore()
    return store, store.save_run(spec, spec.execute().controller)


def tr(seq, index, tier, frm, to):
    return StoredTransition(1, seq, index, tier, frm, to, "r", {})


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


# ---- timeline maths ------------------------------------------------------------------------------
def test_segments_cover_the_whole_run_and_follow_the_stages():
    ts = [tr(1, 300, 1, "shadow", "co-pilot"), tr(2, 750, 1, "co-pilot", "canary"),
          tr(3, 900, 0, "shadow", "co-pilot")]
    assert stage_segments(ts, 1, 1000) == [(0, 300, "shadow"), (300, 750, "co-pilot"), (750, 1000, "canary")]
    assert stage_segments(ts, 0, 1000) == [(0, 900, "shadow"), (900, 1000, "co-pilot")]
    assert stage_segments(ts, 2, 1000) == [(0, 1000, "shadow")]


def test_zero_width_segments_are_dropped():
    ts = [tr(1, 400, 0, "shadow", "co-pilot"), tr(2, 400, 0, "co-pilot", "shadow")]   # promoted and killed together
    assert stage_segments(ts, 0, 1000) == [(0, 400, "shadow"), (400, 1000, "shadow")]


# ---- the rendered page ------------------------------------------------------------------------------
def test_the_page_is_well_formed_and_self_contained():
    store, run_id = saved(RunSpec(seed=1, n=3000, copilot=True))
    page = render_report(store, run_id)
    parser = Balanced()
    parser.feed(page)
    assert parser.errors == [] and parser.stack == []
    assert "<script" not in page and not re.search(r'(?:src|href)=', page)
    assert page.count("http") == page.count("http://www.w3.org/2000/svg")        # only the SVG namespace


def test_the_page_shows_every_tier_every_transition_and_the_reasons():
    store, run_id = saved(RunSpec(seed=1, n=3000, copilot=True))
    page = render_report(store, run_id)
    assert "3 promotions and 0 demotions" in page
    assert page.count("<polygon") == 3 and page.count("<details>") == 3
    for text in ("tier 0", "tier 1", "tier 2", "caught 24/29 seeded bad drafts", "reviewer catch rate",
                 "always handled by people", "Agent rollout report", "All cases in this report are simulated"):
        assert text in page


def test_blocked_gates_are_flagged_with_what_is_still_needed():
    store, run_id = saved(RunSpec(seed=1, n=3000, copilot=True))
    page = render_report(store, run_id)
    assert 'class="state FAIL"' in page and "more seeded drafts" in page


def test_a_run_with_no_stage_changes_says_so():
    store, run_id = saved(RunSpec(seed=1, n=150))
    page = render_report(store, run_id)
    assert "No stage changes in this run." in page and "0 promotions and 0 demotions" in page
    assert page.count("<polygon") == 0


def test_a_kill_switch_run_shows_the_banner_and_a_demotion_marker():
    store, run_id = saved(RunSpec(seed=1, n=1500, copilot=True, kill_at=1000))
    page = render_report(store, run_id)
    assert "Kill switch engaged" in page and "manual kill switch at case 1000" in page
    assert "1 demotion" in page and "&#9660;" in page


def test_hostile_text_in_the_audit_trail_cannot_inject_markup():
    store, run_id = saved(RunSpec(seed=1, n=3000, copilot=True))
    evil = '<script>alert("x")</script><img src=x onerror=alert(1)>'
    with store.conn:
        store.conn.execute("UPDATE stage_transitions SET reason = ? WHERE seq = 1", (evil,))
    page = render_report(store, run_id)
    assert "<script" not in page and "<img" not in page
    assert "&lt;script&gt;" in page


def test_rendering_is_deterministic():
    store, run_id = saved(RunSpec(seed=1, n=3000, copilot=True))
    assert render_report(store, run_id) == render_report(store, run_id)


def test_a_full_lifecycle_run_renders_all_four_stages():
    store, run_id = saved(RunSpec(seed=1, n=8000, canary=True))
    page = render_report(store, run_id)
    for stage in ("shadow", "co-pilot", "canary", "autonomous"):
        assert f"{stage}</span>" in page
    assert "5 promotions and 0 demotions" in page
    assert "Final stage: nothing further" in page


# ---- CLI ---------------------------------------------------------------------------------------------
def test_cli_writes_the_report_file():
    with tempfile.TemporaryDirectory() as d:
        db, out = str(Path(d) / "a.db"), str(Path(d) / "report.html")
        run_cli("run", "--seed", "1", "--n", "3000", "--copilot", "--db", db)
        code, text, _ = run_cli("report", "--db", db, "--out", out)
        assert code == 0 and "wrote" in text and "run 1" in text
        written = Path(out).read_text(encoding="utf-8")
        assert written.startswith("<!doctype html>") and "Run 1" in written


def test_cli_report_reports_clear_errors():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "a.db")
        code, _, err = run_cli("report", "--db", db, "--out", str(Path(d) / "r.html"))
        assert code == 2 and "no runs saved" in err
        run_cli("run", "--n", "300", "--db", db)
        code, _, err = run_cli("report", "--db", db, "--run", "9", "--out", str(Path(d) / "r.html"))
        assert code == 2 and "no run 9" in err
        assert not (Path(d) / "r.html").exists()