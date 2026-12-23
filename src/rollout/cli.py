"""Command line interface. argparse for now; the same commands move to Typer later."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from typing import Sequence

from .agent import AgentConfig, RuleBasedAgent
from .canary import ActionExecutor, CanaryConfig
from .copilot import CopilotConfig, ReviewerConfig
from .drift import DriftingAgent
from .generator import CaseGenerator
from .humans import SimulatedHuman
from .models import to_jsonable
from .montecarlo import (DEFAULT_SPRT, DRIFT_KINDS, detection_experiment, format_evaluation,
                         promotion_experiment)
from .report import format_executor, format_run
from .runner import run_rollout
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

    ev = sub.add_parser("evaluate", help="Monte Carlo: gate false-promotion rates and detection delay")
    ev.add_argument("--rollouts", type=int, default=2000, help="rollouts per cell for the gate comparison")
    ev.add_argument("--horizon", type=int, default=1500, help="cases per rollout for the gate comparison")
    ev.add_argument("--detect-rollouts", type=int, default=100, help="rollouts per drift kind")
    ev.add_argument("--degrade-at", type=int, default=1500)
    ev.add_argument("--follow-up", type=int, default=600, help="cases observed after the degradation")
    ev.add_argument("--seed", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "scenarios":
        for s in SCENARIOS.values():
            print(f"{s.name:18} {s.description}")
        return 0

    if getattr(args, "n", None) is not None and args.n <= 0:
        print("error: --n must be positive", file=sys.stderr)
        return 2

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
        if args.degrade_at < 0:
            print("error: --degrade-at must be >= 0", file=sys.stderr)
            return 2
        if args.agent == "degrading":
            agent = DriftingAgent(RuleBasedAgent(),
                                  RuleBasedAgent(AgentConfig(error_rate=0.25, seed=args.seed)),
                                  args.degrade_at)
            label = f"degrading (silently worse after case {args.degrade_at})"
        else:
            agent, label = RuleBasedAgent(), "healthy"
        copilot = None
        if args.copilot:
            try:
                copilot = CopilotConfig(seed_rate=args.seed_rate,
                                        reviewer=ReviewerConfig(vigilance=args.reviewer_vigilance))
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            label += (f"; co-pilot reviewer vigilance {args.reviewer_vigilance:g}, "
                      f"{args.seed_rate:.0%} seeded drafts")
        canary = executor = None
        if args.canary:
            try:
                canary = CanaryConfig(traffic_share=args.canary_share)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            executor = ActionExecutor(canary.executor)
            if copilot is None:
                copilot = CopilotConfig()
                label += "; co-pilot reviewer vigilance 0.95, 10% seeded drafts"
            label += f"; canary traffic {args.canary_share:.0%}"
        controller = run_rollout(SCENARIOS[args.scenario], args.seed, args.n, agent, copilot=copilot,
                                 canary=canary, executor=executor)
        print(format_run(args.scenario, args.seed, args.n, label, controller))
        if executor is not None:
            print("\n" + format_executor(executor))
        if args.audit:
            with open(args.audit, "w", encoding="utf-8") as fh:
                for t in controller.transitions:
                    fh.write(json.dumps(to_jsonable(t), sort_keys=True) + "\n")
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