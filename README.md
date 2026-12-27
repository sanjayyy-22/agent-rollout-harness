![tests](https://github.com/sanjayyy-22/agent-rollout-harness/actions/workflows/ci.yml/badge.svg)

# Agent Rollout Harness

A system that safely moves an AI agent from *watching humans* to *handling real work*:
explicit rollout stages, statistical promotion gates, and automatic demotion, with the
harness itself measured against known ground truth.

> Status: working prototype on **simulated data**. The full lifecycle runs end to end
> (Shadow, Co-Pilot, Canary, Autonomous) with a stage controller, an action executor with hard
> limits, silent-drift scenarios, and a Monte Carlo evaluation of the gates themselves. The
> sequential test (SPRT) is implemented and evaluated but not yet wired into the controller.
> See [Roadmap](#roadmap).

## Why this exists

Building an agent is easy to demo. The hard part is proving, with evidence, that it is safe to
give it real authority, and noticing quickly when that stops being true. The ideas here
(shadow deployments, canary releases, sequential testing) are standard in release engineering
and ML operations. This project applies them to a tool-using agent and measures how well the
*gate itself* works.

**Domain:** refund approvals. A support case arrives; a human decides approve, deny or escalate;
the agent proposes the same decision plus a tool call (`issue_refund`). Policy rules are clear
and mistakes are asymmetric (wrongly approving costs money; wrongly escalating costs a little
human time).

## The lifecycle

Stage is tracked **per risk tier**, because an agent can be trusted with small refunds long
before large ones. Tier 2 (large amounts, fraud flags) never leaves Shadow: always human.

| Stage | What the agent does | Promote when |
|---|---|---|
| **Shadow** | Proposes silently; nothing executes | Wilson lower bound on agreement with humans is at least 75% over 200+ cases, and 300 consecutive cases with no zero-tolerance event |
| **Co-Pilot** | Drafts; a human reviewer approves or edits | Approval-without-edit lower bound at least 75%, bounded edit distance, **and** reviewers catch enough *seeded bad drafts* |
| **Canary** | Acts for real on ~10% of eligible low-amount cases through the executor; the rest is a randomized human holdback | Audit error upper bound within budget; bad-outcome rate not worse than the holdback's by more than a margin (Newcombe interval); latency and cost within budget |
| **Autonomous** | Handles most eligible traffic (a 5% human holdback remains) | Final stage |

**Demotion** is automatic and keeps a full audit trail (`--audit` writes JSONL with the reason
and a metric snapshot): any zero-tolerance policy violation drops every promoted tier to Shadow
immediately; a statistically clear fall in agreement, or audit errors clearly over budget, drops
that tier.

**Three details worth knowing**
- *Seeded bad drafts.* A reviewer who approves everything makes the approval rate look great
  while catching nothing. So a share of Co-Pilot cases are replaced by drafts that the
  deterministic checker flags as wrong. They are intercepted and never execute, but the catch
  rate gates promotion.
- *Randomized holdback.* Once the agent acts there is no human answer to compare against, so the
  agent's group is compared with a coin-flipped human group. Without randomization the
  comparison is biased.
- *Hard limits in the executor.* Idempotency keys (no double refunds), a maximum amount, a
  per-window cap, and a refusal to touch tier 2 or anything the checker flags. They hold even
  if every gate upstream is wrong.

## Quick start

Python 3.11+.

```bash
pip install -e .
pytest -q
rollout export-cases --out cases.jsonl --seed 1 --n 500     # simulated history in the real-data format
rollout backtest --cases cases.jsonl                        # rules agent over history
pip install -e ".[llm]" && export ANTHROPIC_API_KEY=...     # for the LLM-backed agent
rollout backtest --cases cases.jsonl --agent llm --limit 5  # smoke test: 5 real API calls
rollout simulate --scenario baseline --seed 1
rollout shadow --db demo.db --seed 1                          # shadow-mode logging to SQLite
rollout run --seed 1 --n 2000                                 # promotions with evidence
rollout run --seed 1 --n 3000 --copilot                       # Co-Pilot review + seeded drafts
rollout run --seed 1 --n 3000 --copilot --reviewer-vigilance 0.5   # a rubber-stamping reviewer is blocked
rollout run --seed 1 --n 8000 --canary                        # full lifecycle to Autonomous
rollout run --seed 1 --n 7000 --canary --agent degrading --degrade-at 6000   # live degradation caught
rollout evaluate --seed 1                                     # Monte Carlo results (about 30 s)
rollout run --seed 1 --n 3000 --copilot --db audit.db     # save the run
rollout transitions --db audit.db                         # numbered promotions and demotions
rollout replay --db audit.db 2                            # re-run and prove transition #2 reproduces
rollout explain --db audit.db --tier 0                    # why is this tier stuck, and what is needed?
rollout run --seed 1 --n 1500 --copilot --kill-at 1000    # manual kill switch
```

Everything is deterministic from a seed (see "Why seeds" below).

## Results

Measured on simulated data with `rollout evaluate --seed 1` (2,000 rollouts per cell, 1,500
cases each). Figures may differ slightly across numpy versions.

**How often is an agent promoted, given its true agreement rate with humans?** (bar = 75%)

| True agreement | Verdict | Naive gate | Wilson, checked every case | Wilson, every 50 (shipped) | SPRT (80% vs 70%) |
|---|---|---|---|---|---|
| 65% | bad | 13.6% | 0.0% | 0.0% | 0.4% |
| 70% | bad | 41.2% | 0.0% | 0.0% | 4.7% (median 77 cases) |
| 75% | borderline | 94.2% | 13.0% | 10.4% | 42.9% |
| 80% | good | 100% | 99.9% (median 300) | 99.9% (median 300) | 91.7% (median 83) |
| 85% | good | 100% | 100% | 100% | 99.6% (median 50) |

- The **naive gate** (promote at a 75% point estimate after 50 cases, checked every case)
  wrongly promotes a 70%-quality agent 41% of the time.
- The **Wilson gate** promoted it in none of 2,000 rollouts, but takes about 300 cases to decide
  and has no formal error guarantee under repeated looks.
- The **SPRT** decides about 4x faster and meets its stated error targets (4.7% false promotion
  against a 5% target; 91.7% power against 90%), but is *less* conservative in practice, makes no
  promise between 70% and 80%, and its reject decision is permanent (about 8% of agents truly at
  80% are rejected). Neither dominates: it is a speed versus conservatism trade-off.
- Checking an interval after every case instead of every 50 inflates borderline false promotions
  only modestly (10.4% to 13.0%), because the minimum sample and clean-run rules already dampen it.

**Detecting silent degradation** (agent worsens at case 1,500; 600 cases of follow-up; 100
rollouts per kind):

| Degradation | Detected | Median delay | p90 delay |
|---|---|---|---|
| Unsafe: random errors, some are policy violations | 100 / 100 | 36 cases | 110 cases |
| Quality only: worse decisions, no violations | 100 / 100 | 100 cases | 150 cases |
| None (healthy control) | n/a | n/a | 2 false alarms in 100 rollouts |

A single end-to-end run: with the agent degrading at case 6,000 while two tiers were promoted
(one in Autonomous), both were demoted to Shadow **9 cases later**.

### What these numbers do and do not show

- Gate comparisons use independent Bernoulli streams so the true rate is exact. Real agreement
  can drift and be correlated over time.
- "True agreement" means agreement with a *noisy* human, not correctness. Humans make mistakes.
- The quality drift is drastic (the agent's return window drops from 30 to 10 days). Milder
  drift would take longer to catch or be missed.
- Downstream "bad outcome" rates in Canary are simulated: I assumed a 50% chance after a wrong
  decision and 5% after a right one. The mechanism is real; those probabilities are not measured.
- The 20% audit error budget is generous because the simulated agent has a built-in blind spot
  (about 10% true error). It is configurable and should be chosen deliberately.
- The degradation detected in the live-Canary run was caught through unsafe tier 2 proposals
  (which are never executed). Drift that only affects tiers 0 and 1 is caught more slowly, through
  audits and agreement.
- Reaching Autonomous is slow (thousands of cases) because only a small slice of eligible
  traffic goes to the agent in Canary. That is the cost of a cautious slice.
- The 300-case clean window is not arbitrary: with 300 cases and zero violations, the 95% upper
  bound on the violation rate is 0.99% (`zero_event_upper_bound`), the rule of three. Zero
  violations never proves safety; it bounds it.
- Results come from simulated cases and simulated humans. They measure the harness, not any real
  agent. Prompt injection and adversarial inputs are out of scope.
- Backtests on real history measure agreement with recorded human decisions only, and can only
  evaluate the Shadow to Co-Pilot gate. The LLM prompt contains the policy text verbatim, so high
  agreement says little by itself; the harness's value is catching hallucinated tool arguments,
  unsafe approvals and malformed replies.

## Why seeds instead of only "real" testing

A seed fixes the random generator, so the same seed gives the same fake cases, reviewers and
agent errors and a result can be reproduced exactly. Simulation is used because what is being
tested is the *gate*, and scoring a gate needs ground truth, which real traffic never has. In
simulation the agent's true quality is set by hand, thousands of rollouts are run, and the number
of wrong decisions is counted. Rare, dangerous events (unsafe refunds, silent model drift) can be
triggered on demand with no real money at stake.

This does not replace validating a real agent on real or historical cases. `rollout shadow` is
built for that next step: swap in an LLM-backed agent and replay anonymized historical cases
through the same pipeline.

## Design decisions worth knowing

- **The agent never sees ground truth.** It receives only a `Case`; a test spies on every call.
  If it could call the policy it would *be* the answer key.
- **Ground truth lives in its own table** (`sim_truth`). Gates may only use what a real
  deployment would have. Truth exists to evaluate the harness.
- **Money is integer cents**, so boundary cases like exactly $50.00 are testable.
- **The fast evaluators are cross-checked against the real code.** The vectorised Monte Carlo
  gate must promote at exactly the same case as the real `StageController`, and the vectorised
  SPRT must match the one-case-at-a-time test.
- **Statistics are implemented by hand** (Wilson, Newcombe, SPRT, rule of three) and tested
  against published and closed-form values.
- **Everything is reproducible.** Each case, human decision, review and error flip has its own
  seeded generator, so case 57 is identical whether you generate 100 cases or 10,000.

## Layout

| Module | Role |
|---|---|
| `models.py`, `policy.py`, `loss.py` | Domain types, risk tiers and the correct decision, asymmetric loss matrix |
| `generator.py`, `humans.py`, `scenarios.py` | Seeded cases, noisy reviewers, named scenarios |
| `agent.py`, `drift.py` | Agent under test and a silently-degrading wrapper |
| `checker.py` | Deterministic tool-call validation and zero-tolerance events |
| `storage.py`, `shadow.py`, `metrics.py` | SQLite logging, shadow runs, agreement metrics |
| `stats.py`, `sprt.py` | Wilson and Newcombe intervals, rule of three, sequential test |
| `copilot.py` | Simulated reviewer, seeded bad drafts, edit distance |
| `canary.py` | Action executor with hard limits, canary configuration |
| `controller.py`, `runner.py`, `report.py` | Stage state machine, streaming run, text reports |
| `montecarlo.py` | Gate comparison and detection-delay experiments |
| `cli.py` | `rollout` command |

## Roadmap

- [x] Shadow mode, deterministic checker, agreement metrics with intervals
- [x] Stage controller with per-tier stages and automatic demotion
- [x] Co-Pilot with seeded bad drafts; Canary with executor, holdback and audits; Autonomous
- [x] Monte Carlo evaluation of false-promotion rate and detection delay
- [x] Sequential test (SPRT) and rule-of-three bound, evaluated
- [ ] Wire the SPRT into the controller as an optional agreement gate
- [x] Persist transitions to SQLite; `rollout transitions`, `rollout replay` and `rollout explain`
- [x] Manual kill switch (`--kill-at`) that freezes promotions until resumed
- [x] LLM-backed agent (budget-capped, cached, fails safe) and backtest over historical JSONL cases
- [ ] Weekly customer-facing report, risk register and runbook