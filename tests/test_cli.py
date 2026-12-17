import contextlib
import io
import json

import pytest

from rollout.cli import main
from rollout.scenarios import SCENARIOS, run_scenario, summarize


def run_cli(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(list(argv))
    return code, out.getvalue()


def test_same_seed_reproduces_the_exact_run():
    assert run_scenario("baseline", seed=5, n=300) == run_scenario("baseline", seed=5, n=300)


def test_different_seed_changes_the_run():
    assert run_scenario("baseline", seed=5, n=100) != run_scenario("baseline", seed=6, n=100)


def test_cli_output_is_byte_for_byte_reproducible():
    first = run_cli("simulate", "--scenario", "hard-cases", "--seed", "42", "--n", "150", "--jsonl")
    second = run_cli("simulate", "--scenario", "hard-cases", "--seed", "42", "--n", "150", "--jsonl")
    assert first == second and first[0] == 0


def test_jsonl_has_one_valid_record_per_case_with_truth_and_human():
    code, out = run_cli("simulate", "--seed", "1", "--n", "25", "--jsonl")
    lines = out.strip().splitlines()
    assert code == 0 and len(lines) == 25
    rec = json.loads(lines[0])
    assert {"labeled_case", "human"} <= rec.keys()
    assert {"case", "truth", "tier", "difficulty"} <= rec["labeled_case"].keys()
    assert rec["human"]["decision"] in {"approve", "deny", "escalate"}


def test_summary_mentions_agreement_and_loss():
    code, out = run_cli("simulate", "--scenario", "baseline", "--seed", "1", "--n", "200")
    assert code == 0
    assert "human agreement with ground truth" in out and "mean human loss" in out


def test_scenarios_command_lists_all_scenarios():
    code, out = run_cli("scenarios")
    assert code == 0 and all(name in out for name in SCENARIOS)


def test_nonpositive_n_is_rejected():
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert main(["simulate", "--n", "0"]) == 2


def test_unknown_scenario_exits_with_usage_error():
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        with pytest.raises(SystemExit):
            main(["simulate", "--scenario", "nope"])


def test_harder_scenario_lowers_human_agreement():
    base = summarize(run_scenario("baseline", seed=3, n=2000))
    hard = summarize(run_scenario("hard-cases", seed=3, n=2000))
    assert hard["agreement"] / hard["n"] < base["agreement"] / base["n"]


def test_lenient_reviewer_costs_more_than_baseline():
    base = summarize(run_scenario("baseline", seed=3, n=3000))
    lenient = summarize(run_scenario("lenient-reviewer", seed=3, n=3000))
    assert lenient["mean_human_loss"] > base["mean_human_loss"]