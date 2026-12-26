import json
import tempfile
from pathlib import Path

import pytest

from rollout.cases_io import export_synthetic, load_cases
from rollout.generator import CaseGenerator
from rollout.humans import SimulatedHuman
from rollout.scenarios import SCENARIOS

GOOD = {"case_id": "c1", "order_id": "o1", "amount_cents": 4500, "reason": "damaged",
        "order_age_days": 3, "prior_refunds_90d": 0, "fraud_flag": False, "human_decision": "approve"}


def write(d, *lines):
    path = Path(d) / "cases.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_exported_history_loads_back_with_the_same_cases_and_human_decisions():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "h.jsonl")
        assert export_synthetic(path, seed=3, n=200) == 200
        rows = load_cases(path)
        gen, human = CaseGenerator(3), SimulatedHuman("human-1", 3, SCENARIOS["baseline"].human)
        for i, row in enumerate(rows):
            labeled = gen.case(i)
            assert row.case == labeled.case and row.human_decision is human.decide(labeled).decision


def test_export_is_reproducible_and_contains_no_ground_truth():
    with tempfile.TemporaryDirectory() as d:
        a, b = str(Path(d) / "a.jsonl"), str(Path(d) / "b.jsonl")
        export_synthetic(a, 1, 100)
        export_synthetic(b, 1, 100)
        assert Path(a).read_bytes() == Path(b).read_bytes()
        keys = set(json.loads(Path(a).read_text().splitlines()[0]))
        assert keys == set(GOOD) and not keys & {"truth", "tier", "difficulty"}


def test_blank_lines_are_skipped_and_fraud_flag_is_optional():
    with tempfile.TemporaryDirectory() as d:
        row = {k: v for k, v in GOOD.items() if k != "fraud_flag"}
        rows = load_cases(write(d, json.dumps(row), "", "   "))
        assert len(rows) == 1 and rows[0].case.fraud_flag is False


def test_bad_files_are_rejected_with_the_line_number():
    cases = [
        ("not json at all", "cases.jsonl:1"),
        (json.dumps({k: v for k, v in GOOD.items() if k != "reason"}), "missing field(s): reason"),
        (json.dumps({**GOOD, "reason": "bored"}), "cases.jsonl:1"),
        (json.dumps({**GOOD, "human_decision": "maybe"}), "cases.jsonl:1"),
        (json.dumps({**GOOD, "amount_cents": -5}), "amount_cents must be positive"),
        (json.dumps([1, 2]), "must be a JSON object"),
    ]
    for line, expected in cases:
        with tempfile.TemporaryDirectory() as d:
            with pytest.raises(ValueError, match=expected.replace("(", r"\(").replace(")", r"\)")):
                load_cases(write(d, line))


def test_duplicates_empty_and_missing_files_are_rejected():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match=r"cases.jsonl:2: duplicate case_id c1"):
            load_cases(write(d, json.dumps(GOOD), json.dumps(GOOD)))
        with pytest.raises(ValueError, match="no cases found"):
            load_cases(write(d, ""))
        with pytest.raises(ValueError, match="cannot read"):
            load_cases(str(Path(d) / "missing.jsonl"))