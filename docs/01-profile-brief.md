# Problem brief: letting an AI agent approve refunds, safely

*One page. Written first, because it fixes the scope.*

## The situation

Your support team decides, case by case, whether to **approve, deny or escalate** a refund request.
An AI agent can now propose the same decision and the refund action. The question is not whether
the agent can do this in a demo. It is **when, and for which cases, it should be allowed to act on
its own, and how you will know quickly if it stops being safe.**

## Why not simply switch it on

- An on/off switch gives you no evidence between "never" and "always".
- Wrongly approving a refund costs real money; wrongly escalating costs a little human time. The
  mistakes are not equally bad, so one accuracy number is the wrong measure.
- Agreement with your reviewers is a useful signal but not proof of quality: people make mistakes
  too, and a reviewer who approves everything makes any agent look good.
- "No violations so far" does not mean safe. It only bounds the rate: after 300 clean cases the
  95% upper bound on the violation rate is still just under 1%.
- Models change silently. Quality can drop without any change on your side.

## The proposal

Give the agent authority in **stages, per risk tier**, and move it forward only on stated evidence:

1. **Shadow:** it proposes silently while your team decides; nothing executes.
2. **Co-Pilot:** it drafts and a reviewer approves or edits. A few known-bad drafts are slipped in
   to check reviewers are really reading.
3. **Canary:** it acts for real on a small, randomly chosen slice of low-amount cases, with the
   rest decided by people as a comparison group, and a sample audited.
4. **Autonomous:** it handles most eligible cases, with a small human comparison group kept.

Large amounts and fraud-flagged cases **always stay with people**. Any policy violation, or a
statistically clear drop in quality, moves the agent back to Shadow automatically, and every move
is recorded with its reason and can be replayed.

## What success looks like

| Measure | Target |
|---|---|
| Unsafe refunds executed | Zero. Hard limits (maximum amount, per-window cap, no double refunds) hold even if a gate is wrong |
| Every stage change | Has a recorded reason and evidence snapshot that replays identically |
| High-risk cases | 100% decided by people |
| Detecting a silent quality drop | Within a number of cases you agree in advance (in simulation: a median of 36 cases for unsafe behaviour, 100 for quality-only drift) |
| Share of eligible volume handled by the agent | Reported weekly, alongside its error rate and the human comparison group |

## Scope

**In:** refund approvals; the staged rollout; the evidence gates; monitoring, audit and rollback.

**Out:** training or tuning the model; defending against adversarial or prompt-injection inputs
(not covered yet); other workflows. The evidence so far comes from **simulation and a small live
smoke test**, not from your data. It shows the method works, not that your agent will pass.

## What we need from you

1. The refund policy as people actually apply it, including the grey areas.
2. Anonymized historical cases (a few hundred to a few thousand) with the human decision on each.
3. A named owner for each stage decision (see the rollout plan).
4. An agreed **error budget**: how often a wrong decision is tolerable at each tier.
5. How you will tell that a refund "went badly" (reopened, reversed, complaint).
6. Reviewer capacity for Co-Pilot, and data-handling rules for anything sent to a model.

## Decisions we will ask you to make

- The tier boundaries (currently: up to $50 low, up to $200 medium, above that human-only).
- How much traffic the agent may take in Canary (currently 10% of eligible cases, each up to $100).
- Whether a person must sign off before Canary and before Autonomous (we recommend yes).