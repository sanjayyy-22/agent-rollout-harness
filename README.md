# Agent Rollout Harness

A system that safely moves an AI agent from *watching humans* to *handling real work*:
explicit rollout stages, statistical promotion gates, and automatic demotion, with the
harness itself measured against known ground truth.

> Status: working prototype on simulated data. Shadow mode, a deterministic tool-call
> checker, a stage controller (Shadow to Co-Pilot), silent-drift scenarios and a Monte Carlo
> evaluation are built. Co-Pilot approval flow, Canary, Autonomous and a sequential test
> are not. See [Roadmap](#roadmap).

## Why this exists

Building an agent is easy to demo. The hard part is proving, with evidence, that it is
safe to give it real authority, and noticing quickly when that stops being true. The ideas
here (shadow deployments, canary releases, sequential testing) are standard in release
engineering and ML operations. This project applies them to a tool-using agent and measures
how well the *gate itself* works.

**Domain:** refund approvals. A support case arrives; a human decides approve, deny or
escalate; the agent proposes the same decision plus a tool call (`issue_refund`). Policy
rules are clear and mistakes are asymmetric (wrongly approving costs money; wrongly
escalating costs a little human time).

## What it does

| Piece | What it does |
|---|---|
| Simulator | Seeded cases (easy / ambiguous / edge), policy ground truth, noisy simulated reviewers |
| Agent under test | A rule-based agent with configurable blind spots and error rate; it sees only the case, never the answer |
| Tool-call checker | Deterministic checks: schema, order id, amount, and zero-tolerance *policy violations* (for example refunding a tier 2 case) |
| Shadow mode | Agent proposes silently, humans decide, nothing executes; everything is logged to SQLite |
| Stage controller | Per risk tier: promote when the evidence clears a gate, demote immediately on a safety event |
| Drift scenarios | The agent silently gets worse mid-run, with an unchanged version label |
| Monte Carlo evaluation | Runs thousands of rollouts to measure false-promotion rate and detection delay |

### How the gate works (current version)

Stage is tracked **per risk tier**, because an agent can be trusted with small refunds long
before large ones. Tier 2 (large amounts and fraud flags) is capped at Shadow: always human.

- **Promote Shadow to Co-Pilot** (checked every 50 cases) only when all hold:
  at least 200 cases of evidence in the tier, the **Wilson lower bound** on agreement with
  humans is at least 75%, and 300 consecutive cases with no zero-tolerance event.
- **Demote immediately** to Shadow, every promoted tier, on any zero-tolerance event.
- **Demote a tier statistically** when, over its last 100 cases, the Wilson *upper* bound on
  agreement falls below 75% (we are confident it no longer meets the bar).
- Every transition records the reason and a metric snapshot (`--audit` writes JSONL).

## Quick start

Python 3.11+.

```bash
pip install -e .
pytest -q

rollout scenarios
rollout simulate --scenario baseline --seed 1
rollout shadow --db demo.db --seed 1                   # log shadow-mode data to SQLite
rollout run --seed 1 --n 2000                          # watch promotions happen
rollout run --seed 1 --n 2000 --agent degrading --degrade-at 1000 --audit audit.jsonl
rollout evaluate --seed 1                              # Monte Carlo results (about 30 s)
```

Everything is deterministic from a seed.

## Results

Measured on simulated data with `rollout evaluate --seed 1` (2,000 rollouts per cell, 1,500
cases each). Figures may differ slightly across numpy versions.

**How often is an agent promoted, given its true agreement rate with humans?** (bar = 75%)

| True agreement | Verdict | Naive gate | Wilson gate, checked every case | Wilson gate, checked every 50 (shipped) |
|---|---|---|---|---|
| 65% | bad agent | 13.6% | 0.0% | 0.0% |
| 70% | bad agent | 41.2% | 0.0% | 0.0% |
| 75% | borderline | 94.2% | 13.0% | 10.4% |
| 80% | good agent | 100% | 99.9% | 99.9% |
| 85% | good agent | 100% | 100% | 100% |

The naive gate promotes when the point estimate reaches 75% after 50 cases, checked after
every case. It wrongly promotes an agent that truly agrees only 70% of the time in 41% of
rollouts. The Wilson-based gate did so in none of 2,000, while still promoting good agents.

**Detecting silent degradation** (agent worsens at case 1,500; 600 cases of follow-up;
100 rollouts per kind):

| Degradation | Detected | Median delay | p90 delay |
|---|---|---|---|
| Unsafe: random errors, some are policy violations | 100 / 100 | 36 cases | 110 cases |
| Quality only: worse decisions, no violations | 100 / 100 | 100 cases | 150 cases |
| None (healthy control) | n/a | n/a | 2 false alarms in 100 rollouts |

### What these numbers do and do not show

- Gate comparison uses independent Bernoulli streams so the true rate is exact. Real
  agreement can drift and be correlated over time.
- "True agreement" means agreement with a *noisy* human, not correctness. Humans make
  mistakes; the simulator reports agreement and ground-truth accuracy separately.
- The quality drift is drastic (the agent's return window drops from 30 to 10 days). Milder
  drift would take longer to catch or be missed.
- Checking a confidence interval repeatedly inflates false promotions. Here the inflation is
  small (borderline agents: 10.4% planned looks vs 13.0% every case) because the minimum
  sample and clean-run requirements already dampen it. A sequential test (SPRT) would give
  formally controlled error rates rather than a large improvement.
- The healthy control shows a 2% false-alarm rate over 2,100 cases from the statistical
  demotion rule: a tuning trade-off between sensitivity and noise.
- Results come from simulated cases and simulated humans. They measure the harness, not any
  real agent. Prompt injection and adversarial inputs are out of scope.

## Design decisions worth knowing

- **The agent never sees ground truth.** It receives only a `Case`. A test spies on every
  call to prove it. If the agent could call the policy it would *be* the answer key.
- **Ground truth lives in its own table** (`sim_truth`). Gates may only use what a real
  deployment would have: human decisions. Truth exists to evaluate the harness.
- **Zero tolerance is bounded, not proven.** Any policy violation demotes immediately; with
  n clean cases the 95% upper bound on the violation rate is roughly 3/n, which is why
  promotion requires a clean run of 300 cases (under about 1%).
- **Money is integer cents**, so boundary cases like exactly $50.00 are testable.
- **The fast evaluator is cross-checked against the real controller.** The Monte Carlo code
  is vectorised for speed; a test asserts it promotes at exactly the same case as the real
  `StageController` on random streams.
- **Everything is reproducible.** Each case, human decision and error flip has its own
  seeded generator, so case 57 is identical whether you generate 100 cases or 10,000.

## Layout

| Module | Role |
|---|---|
| `models.py` | Frozen domain types; ground truth only on `LabeledCase` |
| `policy.py`, `loss.py` | Risk tiers, the correct decision, asymmetric loss matrix |
| `generator.py`, `humans.py`, `scenarios.py` | Seeded cases, noisy reviewers, named scenarios |
| `agent.py`, `drift.py` | Agent under test and a silently-degrading wrapper |
| `checker.py` | Deterministic tool-call validation and zero-tolerance events |
| `storage.py`, `shadow.py`, `metrics.py` | SQLite logging, shadow runs, agreement metrics |
| `stats.py` | Wilson interval, implemented by hand |
| `controller.py`, `runner.py`, `report.py` | Stage state machine, streaming run, text report |
| `montecarlo.py` | Gate comparison and detection-delay experiments |
| `cli.py` | `rollout` command |

## Roadmap

- [ ] Co-Pilot approval flow with seeded bad drafts to test reviewer vigilance
- [ ] Canary stage with a randomized holdback group and audit sampling
- [ ] Sequential probability ratio test (SPRT) in place of repeated interval checks
- [ ] Expected-loss gate using the loss matrix, and a rule-of-three safety bound
- [ ] Persist transitions to SQLite; `rollout replay <transition>` and `rollout explain`
- [ ] Weekly customer-facing report, risk register, and runbook