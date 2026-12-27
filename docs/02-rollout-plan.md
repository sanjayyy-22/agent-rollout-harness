# Rollout plan

The agent earns authority one stage at a time, **per risk tier**. A tier can be ahead of another,
and a safety event moves every promoted tier back at once.

## Risk tiers

| Tier | Cases | Handling |
|---|---|---|
| 0 | Up to $50, clean refund history | Eligible for every stage |
| 1 | Up to $200, or a little history | Eligible for every stage |
| 2 | Over $200, or any fraud flag | **Always decided by people.** Never leaves Shadow |

Within Canary and Autonomous only cases up to $100 are eligible for the agent; larger ones go to
people.

## Stages, criteria and who decides

Numbers are the current defaults and are configurable. "Lower bound" and "upper bound" are 95%
confidence bounds, so a gate is passed on what the evidence can *support*, not on a lucky streak.

| Stage | Agent does | Move forward when | Move back when |
|---|---|---|---|
| **Shadow** | Proposes silently | At least 200 cases in the tier; agreement with people has a lower bound of 75% or more; 300 cases in a row with no policy violation | (entry state) |
| **Co-Pilot** | Drafts; a reviewer approves or edits | At least 100 reviewed drafts with an approval-without-edit lower bound of 75% and mean edit distance 0.75 or less; at least 25 seeded bad drafts with a reviewer catch-rate lower bound of 80% | Any policy violation; agreement clearly below 75% over the last 100 cases |
| **Canary** | Acts on about 10% of eligible cases, randomly chosen; the rest are decided by people (the comparison group) | At least 60 agent-handled, 60 comparison and 60 audited cases; audit error upper bound 20% or less; the agent's bad-outcome rate not worse than the comparison group's by more than 10 points; response time and cost within budget | Any policy violation; audit errors clearly over budget (last 50 audits); agreement clearly below 75% |
| **Autonomous** | Handles about 95% of eligible cases; 5% stay with people | Final stage | Same triggers as Canary |

**Sign-off (recommended policy).** The harness promotes automatically when its gates pass. For a
real deployment we recommend that a named person approves each move into Canary and Autonomous,
using the weekly report, so the customer, not the software, owns the decision to give authority.

| Decision | Owner (role) |
|---|---|
| Agree thresholds and error budget | Support operations lead + risk/compliance |
| Approve a tier moving to Canary or Autonomous | Support operations lead |
| Review the weekly report | Support operations lead, engineering lead |
| Pull the kill switch, any time | Anyone on the on-call rota |
| Investigate and fix after a demotion | Engineering lead |
| Re-enable promotions after an incident | Support operations lead, after the engineering lead's sign-off |

## How long will it take

Duration is set by evidence volume, not by calendar. Rough guide from the simulated baseline (your
volumes will differ): the first tier reached Co-Pilot after about 300 cases, Canary after 750, and
Autonomous after about 5,500, because only a small slice of eligible traffic goes to the agent in
Canary. The gates will not move faster than the evidence allows, and the tool tells you what is
missing (`rollout explain`).

## Safeguards that are always on

- Tier 2 is never handled by the agent.
- The executor refuses any action over the amount limit, over the per-window cap, already done, on
  tier 2, or that fails the deterministic checker.
- Any policy violation demotes everything and freezes nothing silently: it is recorded and replayable.
- A manual kill switch drops every promoted tier to Shadow and freezes promotions until an operator
  resumes them.

## Communication

- A **weekly report** (template in this folder) is sent to the owners above.
- Every demotion produces an incident note the same day, written from the replayed evidence.
- Changes to thresholds, the agent, its model or the policy restart the evidence for the affected
  tiers, because the old record no longer describes the new system.