"""Command line interface. argparse for now; the same commands move to Typer later."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from typing import Sequence

from .agent import RuleBasedAgent
from .audit import AuditStore
from .explain import format_explanation
from .generator import CaseGenerator
from .humans import SimulatedHuman
from .models import RiskTier, to_jsonable
from .montecarlo import (DEFAULT_SPRT, DRIFT_KINDS, detection_experiment, format_evaluation,
                         promotion_experiment)
from .replay import replay_transition
from .report import format_executor, format_run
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
                       ("explain", "explain why a tier is (not) promoted, with what is still needed")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--db", required=True)
        p.add_argument("--run", type=int, default=None, help="run id (default: the latest)")
        if name == "replay":
            p.add_argument("seq", type=int, help="transition number, as listed by `transitions`")
        if name == "explain":
            p.add_argument("--tier", type=int, choices=(0, 1, 2), default=None)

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

    if args.command in ("transitions", "replay", "explain"):
        return _audit_commands(args)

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