# Weekly report: template and worked example

Send to the owners listed in the rollout plan. Keep it to one page. Every number should be
reproducible from the saved run (`rollout transitions`, `rollout explain`, `rollout replay`).

## Template

```
Weekly report: <customer> refund agent, week of <date>

1. Headline (one sentence)
   <what changed this week, and whether any decision is needed from you>

2. Stage status
   | Tier | Stage | Since | Evidence | What it still needs |
   |------|-------|-------|----------|---------------------|

3. Volume and quality
   - Cases seen / handled by the agent / handled by people
   - Agreement with people (with its confidence interval), by tier
   - Audit error rate (with interval); bad-outcome rate vs the comparison group
   - Refunds executed ($) and any refused by the executor, with reasons

4. Incidents
   - Any demotion or kill: date, trigger, evidence, replay result, fix, who approved resuming

5. Blocked promotions
   - Which gate failed, the current estimate with its interval, roughly how much evidence remains

6. Decisions needed from you
   - e.g. approve tier 0 moving to Canary; confirm the error budget

7. Caveats this week
   - Anything that makes the numbers less reliable (policy change, small samples, new model version)
   
The tool can produce this for you: `rollout report --db audit.db --out report.html` writes a
self-contained page with the stage status, timeline, every transition with its evidence, and the
blocked-gate explanations. Add the narrative sections (headline, decisions needed, caveats) by hand.
```

## Worked example (simulated data, seed 1, 8,000 cases)

**Headline.** Tier 1 reached Autonomous at case 5,550 after meeting every gate; tier 0 is in Canary
and short of audits; tier 2 remains human-only. No incidents. **Decision needed:** confirm that
tier 1 may stay in Autonomous.

**Stage status**

| Tier | Stage | Since case | Evidence | What it still needs |
|---|---|---|---|---|
| 0 | Canary | 4,550 | Agent handled 68, comparison group 632; 4 of 29 audits found an error; bad outcomes 8.8% (agent) vs 10.1% (comparison) | 31 more audits |
| 1 | Autonomous | 5,550 | Audit error upper bound 0.178 against a budget of 0.20 over 61 audits; agent bad-outcome rate within +0.051 of the comparison group's | Final stage |
| 2 | Shadow (capped) | n/a | 90.9% agreement over 1,302 cases (95% interval 89.2% to 92.3%) | Always handled by people |

**Executor.** 475 refunds executed ($29,801.20); one refused (per-window cap), which went to a person.

**Promotions this run** (`rollout transitions`)

1. Case 300, tier 1: Shadow to Co-Pilot (agreement lower bound 0.775 against 0.75, over 213 cases; 300 clean cases)
2. Case 750, tier 1: Co-Pilot to Canary (approval-without-edit lower bound 0.766; reviewers caught 30 of 31 seeded bad drafts)
3. Case 1,250, tier 0: Shadow to Co-Pilot (lower bound 0.755 over 232 cases)
4. Case 4,550, tier 0: Co-Pilot to Canary (approval-without-edit lower bound 0.817 over 612 drafts)
5. Case 5,550, tier 1: Canary to Autonomous

**Incidents.** None. Every transition above replays to identical evidence (`rollout replay --db audit.db <n>`).

**Caveats.** Simulated data. The audit error budget (20%) and the bad-outcome probabilities are
assumptions to be agreed with the customer.