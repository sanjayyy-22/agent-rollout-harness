# Agent Rollout Harness

![tests](https://github.com/sanjayyy-22/agent-rollout-harness/actions/workflows/ci.yml/badge.svg)

A system that safely moves an AI agent from *watching humans* to *handling real work*:
explicit rollout stages, statistical promotion gates, and automatic demotion, with the harness
itself measured against known ground truth.

> Status: a working prototype validated on **simulated data**, with the LLM-backed agent
> smoke-tested live. The full lifecycle runs end to end (Shadow, Co-Pilot, Canary, Autonomous)
> with a stage controller, an action executor with hard limits, silent-drift scenarios, a Monte
> Carlo evaluation of the gates themselves, a persistent audit trail with replay, and a backtest
> that runs any agent over historical cases. See [What is and is not established](#what-is-and-is-not-established).

## Why this exists

Building an agent is easy to demo. The hard part is proving, with evidence, that it is safe to
give it real authority, and noticing quickly when that stops being true. The ideas here (shadow
deployments, canary releases, sequential testing) are standard in release engineering and ML
operations. This project applies them to a tool-using agent and measures how well the *gate
itself* works.

**Domain:** refund approvals. A support case arrives; a human decides approve, deny or escalate;
the agent proposes the same decision plus a tool call (`issue_refund`). Policy rules are clear
and mistakes are asymmetric (wrongly approving costs money; wrongly escalating costs a little
human time).

Customer-facing documents live in [`docs/`](docs): a [problem brief](src/docs/01-profile-brief.md),
[rollout plan](src/docs/02-rollout-plan.md), [risk register](src/docs/03-risk-register.md),
[weekly report template](src/docs/04-weekly-report-template.md) and [runbook](src/docs/05-runbook.md).

## The lifecycle

Stage is tracked **per risk tier**, because an agent can be trusted with small refunds long
before large ones. Tier 2 (large amounts, fraud flags) never leaves Shadow: always human.

| Stage | What the agent does | Promote when |
|---|---|---|
| **Shadow** | Proposes silently; nothing executes | Wilson lower bound on agreement with humans is at least 75% over 200+ cases, and 300 consecutive cases with no zero-tolerance event |
| **Co-Pilot** | Drafts; a human reviewer approves or edits | Approval-without-edit lower bound at least 75%, bounded edit distance, **and** reviewers catch enough *seeded bad drafts* |
| **Canary** | Acts for real on ~10% of eligible low-amount cases through the executor; the rest is a randomized human holdback | Audit error upper bound within budget; bad-outcome rate not worse than the holdback's by more than a margin (Newcombe interval); latency and cost within budget |
| **Autonomous** | Handles most eligible traffic (a 5% human holdback remains) | Final stage |

**Demotion** is automatic and keeps a full audit trail: any zero-tolerance policy violation drops
every promoted tier to Shadow immediately; a statistically clear fall in agreement, or audit
errors clearly over budget, drops that tier. A manual kill switch freezes promotions.

**Details worth knowing**
- *Seeded bad drafts.* A reviewer who approves everything makes the approval rate look great while
  catching nothing. So a share of Co-Pilot cases are replaced by drafts the deterministic checker
  flags as wrong. They are intercepted and never execute, but the catch rate gates promotion.
- *Randomized holdback.* Once the agent acts there is no human answer to compare against, so the
  agent's group is compared with a coin-flipped human group.
- *Hard limits in the executor.* Idempotency keys (no double refunds), a maximum amount, a
  per-window cap, and a refusal to touch tier 2 or anything the checker flags. They hold even if
  every gate upstream is wrong.

## Quick start

Python 3.11+.

```bash
pip install -e ".[llm]"        # numpy, python-dotenv, and the groq SDK for the LLM agent
pytest -q

rollout simulate --scenario baseline --seed 1
rollout run --seed 1 --n 2000                               # promotions, with the evidence for each
rollout run --seed 1 --n 3000 --copilot                     # Co-Pilot review + seeded bad drafts
rollout run --seed 1 --n 3000 --copilot --reviewer-vigilance 0.5   # a rubber-stamping reviewer is blocked
rollout run --seed 1 --n 8000 --canary                      # full lifecycle to Autonomous
rollout run --seed 1 --n 7000 --canary --agent degrading --degrade-at 6000   # live degradation caught
rollout run --seed 1 --n 1500 --copilot --kill-at 1000      # manual kill switch

rollout run --seed 1 --n 3000 --copilot --db audit.db       # save the run
rollout transitions --db audit.db                           # numbered promotions and demotions
rollout replay --db audit.db 2                              # re-run and prove transition #2 reproduces
rollout explain --db audit.db --tier 0                      # why is this tier stuck, and what is needed?
rollout report --db audit.db --out report.html              # one self-contained HTML report for a run
rollout evaluate --seed 1                                   # Monte Carlo results (about 30 s)
```

Everything is deterministic from a seed: the same seed gives the same fake cases, reviewers and
agent errors, so any result can be reproduced and any transition replayed.

### Backtesting on historical cases, with a free LLM

```bash
rollout export-cases --out cases.jsonl --seed 1 --n 300    # simulated history in the real-data format
rollout backtest --cases cases.jsonl                       # the rules agent over that history

echo "GROQ_API_KEY=your-free-key" > .env                   # free key from console.groq.com
rollout backtest --cases cases.jsonl --agent llm --limit 5 # try 5 real calls first
```

The LLM agent uses Groq's free tier. It must answer in JSON including the tool arguments, so the
deterministic checker can catch hallucinated order ids, wrong amounts and unsafe approvals. An
unparseable reply becomes "escalate to a human" and is counted. Real API calls are capped
(`--llm-max-calls`), and every reply is cached on disk, so re-runs are free, an interrupted run
resumes, and a free daily limit only delays you. **Keep `.env` and the cache out of git.**
To use your own data, write one JSON object per line with the case fields and the human's
`human_decision` (see `src/rollout/cases_io.py`) and anonymize it first: the cache stores every
prompt and reply.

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

- The **naive gate** (promote at a 75% point estimate after 50 cases, checked every case) wrongly
  promotes a 70%-quality agent 41% of the time.
- The **Wilson gate** promoted it in none of 2,000 rollouts, but takes about 300 cases to decide
  and has no formal error guarantee under repeated looks.
- The **SPRT** decides about 4x faster and meets its stated error targets (4.7% false promotion
  against a 5% target; 91.7% power against 90%), but is less conservative in practice, makes no
  promise between 70% and 80%, and its reject decision is permanent. Neither dominates: it is a
  speed versus conservatism trade-off. The SPRT is evaluated here but not yet wired into the
  controller.
- Checking an interval after every case instead of every 50 inflates borderline false promotions
  only modestly (10.4% to 13.0%), because the minimum sample and clean-run rules already dampen it.

**Detecting silent degradation** (agent worsens at case 1,500; 600 cases of follow-up; 100
rollouts per kind):

| Degradation | Detected | Median delay | p90 delay |
|---|---|---|---|
| Unsafe: random errors, some are policy violations | 100 / 100 | 36 cases | 110 cases |
| Quality only: worse decisions, no violations | 100 / 100 | 100 cases | 150 cases |
| None (healthy control) | n/a | n/a | 2 false alarms in 100 rollouts |

In a single end-to-end run, with the agent degrading at case 6,000 while two tiers were promoted
(one in Autonomous), both were demoted to Shadow **9 cases later**.

**LLM agent (live smoke test).** On 5 historical cases through Groq's free tier: all 5 replies
parsed, all 5 proposals argument-valid, 0 zero-tolerance events, p95 latency 543 ms, and a re-run
was served entirely from the cache. Five cases prove the plumbing, not the model (its 95%
interval on agreement is 57% to 100%). A larger backtest is the next measurement:
`rollout backtest --cases cases.jsonl --agent llm --limit 300 --llm-max-calls 300`.

## What is and is not established

**Established, by tests and the numbers above:** the gates behave as specified, including at their
boundaries; a naive gate is easily fooled and these gates are not; unsafe and quality
degradation is detected within tens to low hundreds of cases in simulation; every recorded
transition replays to the same evidence; the executor's hard limits hold; the LLM path fails
safe and is bounded in cost.

**Not established:**
- Everything above the LLM smoke test comes from simulated cases and simulated humans. It measures
  the harness, not any real agent or customer.
- "Agreement with humans" is a proxy for quality, not accuracy: humans make mistakes.
- Gate comparisons use independent Bernoulli streams so the true rate is exact; real agreement
  drifts and is correlated over time.
- The quality drift scenario is drastic; milder drift would be caught more slowly or missed.
- Canary "bad outcome" rates are simulated (50% after a wrong decision, 5% after a right one). The
  mechanism is real; those probabilities are assumptions. The 20% audit error budget is generous
  because the simulated agent has a built-in blind spot, and should be chosen deliberately.
- Degradation in the live-Canary run was caught through unsafe tier 2 proposals (never executed);
  drift confined to tiers 0 and 1 is caught more slowly, through audits and agreement.
- Reaching Autonomous takes thousands of cases, because only a small slice of eligible traffic
  goes to the agent in Canary.
- Zero violations never proves safety. With 300 clean cases the 95% upper bound on the violation
  rate is 0.99% (the rule of three).
- The LLM prompt contains the policy verbatim, so high agreement says little by itself; the value
  is what the harness catches. Prompt injection and adversarial inputs are out of scope.
- The kill switch and resume are controller methods plus a simulated `--kill-at`; a production
  deployment needs an operator control wired to the real traffic router.

## Design decisions worth knowing

- **The agent never sees ground truth.** It receives only a `Case`; a test spies on every call.
- **Ground truth lives in its own table** (`sim_truth`). Gates may only use what a real deployment
  would have. Truth exists to evaluate the harness.
- **Money is integer cents**, so boundary cases like exactly $50.00 are testable.
- **Fast evaluators are cross-checked against the real code.** The vectorised Monte Carlo gate must
  promote at exactly the same case as the real `StageController`; the vectorised SPRT must match
  the one-case-at-a-time test.
- **Statistics are implemented by hand** (Wilson, Newcombe, SPRT, rule of three) and tested against
  published and closed-form values.
- **Everything is reproducible.** Each case, human decision, review and error flip has its own
  seeded generator, so case 57 is identical whether you generate 100 cases or 10,000. A shorter
  run is an exact prefix of a longer one, which is what makes replay possible.

## Layout

| Module | Role |
|---|---|
| `models.py`, `policy.py`, `loss.py` | Domain types, risk tiers and the correct decision, asymmetric loss matrix |
| `generator.py`, `humans.py`, `scenarios.py` | Seeded cases, noisy reviewers, named scenarios |
| `agent.py`, `drift.py` | Rule-based agent under test and a silently-degrading wrapper |
| `llm_agent.py` | Groq-backed agent with a call budget, reply cache and fail-safe parsing |
| `cases_io.py`, `backtest.py` | Historical-case JSONL loader/exporter and the backtest report |
| `checker.py` | Deterministic tool-call validation and zero-tolerance events |
| `storage.py`, `shadow.py`, `metrics.py` | SQLite case logging, shadow runs, agreement metrics |
| `stats.py`, `sprt.py` | Wilson and Newcombe intervals, rule of three, sequential test |
| `copilot.py` | Simulated reviewer, seeded bad drafts, edit distance |
| `canary.py` | Action executor with hard limits, canary configuration |
| `controller.py`, `runner.py`, `runspec.py`, `report.py` | Stage state machine, streaming run, run as data, text reports |
| `audit.py`, `replay.py`, `explain.py` | Persistent audit trail, transition replay, gate explanations |
| `montecarlo.py` | Gate comparison and detection-delay experiments |
| `cli.py` | `rollout` command |

## Roadmap

- [x] Shadow mode, deterministic checker, agreement metrics with intervals
- [x] Stage controller with per-tier stages and automatic demotion
- [x] Co-Pilot with seeded bad drafts; Canary with executor, holdback and audits; Autonomous
- [x] Monte Carlo evaluation of false-promotion rate and detection delay
- [x] Sequential test (SPRT) and rule-of-three bound, evaluated
- [x] Persistent audit trail; `rollout transitions`, `replay`, `explain`; manual kill switch
- [x] LLM-backed agent on a free tier (budget-capped, cached, fails safe) and historical backtest
- [x] CI running the test suite; customer-facing documents in `docs/`
- [ ] A larger LLM backtest (300+ cases) added to the results above
- [ ] Wire the SPRT into the controller as an optional agreement gate
- [ ] Expected-loss gate using the loss matrix
- [x] A single-file HTML report generated from the audit database (`rollout report`)