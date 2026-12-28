"""Command line interface. argparse for now; the same commands move to Typer later."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from typing import Sequence

from .agent import RuleBasedAgent
from .audit import AuditStore
from .backtest import format_backtest, run_backtest
from .cases_io import export_synthetic, load_cases
from .explain import format_explanation
from .generator import CaseGenerator
from .humans import SimulatedHuman
from .llm_agent import BudgetExceeded, LLMSetupError, build_llm_agent
from .models import RiskTier, to_jsonable
from .montecarlo import (DEFAULT_SPRT, DRIFT_KINDS, detection_experiment, format_evaluation,
                         promotion_experiment)
from .replay import replay_transition
from .report import format_executor, format_run
from .report_html import write_report
from .runspec import RunSpec
from .scenarios import SCENARIOS, format_summary, run_scenario, summarize
from .shadow import run_shadow
from .storage import Store


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rollout", description="Agent rollout harness")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="run a scripted scenario from a seed")
    sim.add_argument("--scenario", default="baseline", choices=sorted(SCENARIOS))
    sim.add_argument("--seed", type=int, default=1)
    sim.add_argument("--n", type=int, default=None, help="number of cases (default: scenario's own)")
    sim.add_argument("--jsonl", action="store_true",
                     help="print one JSON record per case instead of the summary")

    sub.add_parser("scenarios", help="list available scenarios")

    sh = sub.add_parser("shadow", help="run the agent in shadow mode and log to SQLite")
    sh.add_argument("--db", default="rollout.db")
    sh.add_argument("--scenario", default="baseline", choices=sorted(SCENARIOS))
    sh.add_argument("--seed", type=int, default=1)
    sh.add_argument("--n", type=int, default=None, help="number of cases (default: scenario's own)")

    rn = sub.add_parser("run", help="stream cases through the stage controller and show promotions")
    rn.add_argument("--scenario", default="baseline", choices=sorted(SCENARIOS))
    rn.add_argument("--seed", type=int, default=1)
    rn.add_argument("--n", type=int, default=2000, help="number of cases to stream")
    rn.add_argument("--agent", default="healthy", choices=("healthy", "degrading"))
    rn.add_argument("--degrade-at", type=int, default=1000,
                    help="for --agent degrading: case after which quality silently drops")
    rn.add_argument("--audit", default=None, help="write every transition to this JSONL file")
    rn.add_argument("--copilot", action="store_true",
                    help="send promoted tiers through simulated Co-Pilot review with seeded bad drafts")
    rn.add_argument("--reviewer-vigilance", type=float, default=0.95,
                    help="with --copilot: chance the reviewer really checks a draft (1.0 = always)")
    rn.add_argument("--seed-rate", type=float, default=0.10,
                    help="with --copilot: share of Co-Pilot cases replaced by a seeded bad draft")
    rn.add_argument("--canary", action="store_true",
                    help="let Canary/Autonomous tiers act through the executor (implies --copilot)")
    rn.add_argument("--canary-share", type=float, default=0.10,
                    help="with --canary: share of eligible cases the agent handles in Canary")
    rn.add_argument("--kill-at", type=int, default=None,
                    help="engage the manual kill switch after this case")
    rn.add_argument("--db", default=None,
                    help="save the run and its transitions here (for transitions/replay/explain)")

    for name, text in (("transitions", "list the stage transitions saved for a run"),
                       ("replay", "re-run a saved run and prove one transition reproduces"),
                       ("explain", "explain why a tier is (not) promoted, with what is still needed"),
                       ("report", "write a self-contained HTML report for a saved run")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--db", required=True)
        p.add_argument("--run", type=int, default=None, help="run id (default: the latest)")
        if name == "replay":
            p.add_argument("seq", type=int, help="transition number, as listed by `transitions`")
        if name == "explain":
            p.add_argument("--tier", type=int, choices=(0, 1, 2), default=None)
        if name == "report":
            p.add_argument("--out",default="report.html", help="file to write")

    ex = sub.add_parser("export-cases", help="write simulated history in the real-data JSONL format")
    ex.add_argument("--out", required=True)
    ex.add_argument("--scenario", default="baseline", choices=sorted(SCENARIOS))
    ex.add_argument("--seed", type=int, default=1)
    ex.add_argument("--n", type=int, default=300)

    bt = sub.add_parser("backtest", help="run an agent over historical cases (JSONL) and report")
    bt.add_argument("--cases", required=True, help="JSONL file of historical cases")
    bt.add_argument("--agent", default="rules", choices=("rules", "llm"))
    bt.add_argument("--limit", type=int, default=None, help="only use the first N cases (try 5 first)")
    bt.add_argument("--model", default="openai/gpt-oss-120b", help="with --agent llm: model id")
    bt.add_argument("--cache", default="llm_cache.jsonl",
                    help="with --agent llm: reply cache (re-runs are free and resume); '' disables")
    bt.add_argument("--llm-max-calls", type=int, default=200,
                    help="with --agent llm: stop after this many real API calls")
    bt.add_argument("--temperature", type=float, default=None, help="with --agent llm: sampling temperature")
    bt.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens (for cost reports)")
    bt.add_argument("--price-out", type=float, default=0.0, help="USD per million output tokens")
    bt.add_argument("--policy-file", default=None, help="with --agent llm: your own policy text")

    ev = sub.add_parser("evaluate", help="Monte Carlo: gate false-promotion rates and detection delay")
    ev.add_argument("--rollouts", type=int, default=2000, help="rollouts per cell for the gate comparison")
    ev.add_argument("--horizon", type=int, default=1500, help="cases per rollout for the gate comparison")
    ev.add_argument("--detect-rollouts", type=int, default=100, help="rollouts per drift kind")
    ev.add_argument("--degrade-at", type=int, default=1500)
    ev.add_argument("--follow-up", type=int, default=600, help="cases observed after the degradation")
    ev.add_argument("--seed", type=int, default=1)
    return parser


def _resolve_run(store: AuditStore, requested: int | None) -> int | None:
    run_id = requested if requested is not None else store.latest_run_id()
    if run_id is None:
        print("error: no runs saved in this database; use `rollout run --db ...` first", file=sys.stderr)
    return run_id


def _audit_commands(args) -> int:
    with AuditStore(args.db) as store:
        run_id = _resolve_run(store, args.run)
        if run_id is None:
            return 2
        try:
            if args.command == "report":
                size = write_report(store, run_id, args.out)
                print(f"wrote {args.out} ({size:,} bytes) for run {run_id}; open it in a browser")
                return 0
            if args.command == "transitions":
                spec = store.run_spec(run_id)
                print(f"run {run_id}: scenario={spec.scenario} seed={spec.seed} cases={spec.n} "
                      f"agent={spec.agent}")
                transitions = store.transitions(run_id)
                if not transitions:
                    print("  (no transitions)")
                for t in transitions:
                    print(f"  #{t.seq:<2} case {t.index:>5}  tier{t.tier}  {t.from_stage:<9} -> "
                          f"{t.to_stage:<10} {t.reason}")
                return 0

            if args.command == "replay":
                result = replay_transition(store, run_id, args.seq)
                t = result.transition
                print(f"run {run_id}, transition #{t.seq}: case {t.index}, tier{t.tier}, "
                      f"{t.from_stage} -> {t.to_stage}")
                print(f"reason: {t.reason}")
                print("evidence at that moment:")
                for key, value in t.snapshot.items():
                    print(f"  {key}: {value}")
                verdict = "YES" if result.reproduced else "NO"
                print(f"replay: {result.detail}; same transition with the same evidence: {verdict}")
                return 0 if result.reproduced else 1

            tiers = [RiskTier(args.tier)] if args.tier is not None else list(RiskTier)
            gates, killed = store.gates(run_id), store.killed(run_id)
            spec = store.run_spec(run_id)
            print(f"run {run_id} after {spec.n} cases (assuming current rates hold; estimates only)\n")
            print("\n\n".join(format_explanation(run_id, store.final_status(run_id, int(t)), gates, killed)
                              for t in tiers))
            return 0
        except KeyError as exc:
            print(f"error: {exc.args[0]}", file=sys.stderr)
            return 2


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "scenarios":
        for s in SCENARIOS.values():
            print(f"{s.name:18} {s.description}")
        return 0

    if getattr(args, "n", None) is not None and args.n <= 0:
        print("error: --n must be positive", file=sys.stderr)
        return 2

    if args.command in ("transitions", "replay", "explain", "report"):
        return _audit_commands(args)
    
    if args.command == "export-cases":
        count = export_synthetic(args.out, args.seed, args.n, args.scenario)
        print(f"wrote {count} simulated historical cases to {args.out} (human decisions only, no truth)")
        return 0

    if args.command == "backtest":
        if args.limit is not None and args.limit <= 0 or args.llm_max_calls <= 0:
            print("error: --limit and --llm-max-calls must be positive", file=sys.stderr)
            return 2
        try:
            history = load_cases(args.cases)
            if args.limit is not None:
                history = history[:args.limit]
            agent = (RuleBasedAgent() if args.agent == "rules" else
                     build_llm_agent(args.model, args.cache or None, args.llm_max_calls, args.temperature,
                                     args.price_in, args.price_out, args.policy_file))
            result = run_backtest(history, agent)
        except LLMSetupError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except BudgetExceeded as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        print(format_backtest(result))
        completer = getattr(agent, "completer", None)
        while completer is not None and not hasattr(completer, "hits"):
            completer = getattr(completer, "inner", None)
        if completer is not None:
            print(f"\nLLM replies: {completer.misses} new API calls, {completer.hits} from cache ({completer.path})")
        return 0

    if args.command == "evaluate":
        if min(args.rollouts, args.horizon, args.detect_rollouts, args.follow_up) <= 0 \
                or args.degrade_at < 0:
            print("error: --rollouts, --horizon, --detect-rollouts and --follow-up must be positive "
                  "and --degrade-at non-negative", file=sys.stderr)
            return 2
        promotions = promotion_experiment(rollouts=args.rollouts, horizon=args.horizon, seed=args.seed,
                                          sprt=DEFAULT_SPRT)
        detections = [detection_experiment(kind, args.detect_rollouts, args.seed, args.degrade_at,
                                           args.follow_up) for kind in DRIFT_KINDS]
        print(format_evaluation(promotions, detections, horizon=args.horizon,
                                degrade_at=args.degrade_at, follow_up=args.follow_up))
        return 0

    if args.command == "shadow":
        scenario = SCENARIOS[args.scenario]
        n = args.n if args.n is not None else scenario.n
        with Store(args.db) as store:
            try:
                run_shadow(store, RuleBasedAgent(),
                           SimulatedHuman("human-1", args.seed, scenario.human),
                           CaseGenerator(args.seed, scenario.generator), n)
            except sqlite3.IntegrityError:
                print(f"error: {args.db} already contains these cases; use a new --db or --seed",
                      file=sys.stderr)
                return 2
            counts = store.counts()
        print(f"logged to {args.db}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        return 0

    if args.command == "run":
        spec = RunSpec(scenario=args.scenario, seed=args.seed, n=args.n, agent=args.agent,
                       degrade_at=args.degrade_at, copilot=args.copilot,
                       reviewer_vigilance=args.reviewer_vigilance, seed_rate=args.seed_rate,
                       canary=args.canary, canary_share=args.canary_share, kill_at=args.kill_at)
        try:
            outcome = spec.execute()
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(format_run(spec.scenario, spec.seed, spec.n, outcome.label, outcome.controller))
        if outcome.executor is not None:
            print("\n" + format_executor(outcome.executor))
        if args.audit:
            with open(args.audit, "w", encoding="utf-8") as fh:
                for t in outcome.controller.transitions:
                    fh.write(json.dumps(to_jsonable(t), sort_keys=True) + "\n")
        if args.db:
            with AuditStore(args.db) as store:
                run_id = store.save_run(spec, outcome.controller)
            print(f"\nsaved as run {run_id} in {args.db}  "
                  f"(try: rollout transitions --db {args.db}, rollout explain --db {args.db})")
        return 0

    records = run_scenario(args.scenario, args.seed, args.n)
    if args.jsonl:
        for labeled, human in records:
            print(json.dumps({"labeled_case": to_jsonable(labeled), "human": to_jsonable(human)},
                             sort_keys=True))
    else:
        print(format_summary(args.scenario, args.seed, summarize(records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())