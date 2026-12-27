# Runbook

What to do when something looks wrong, and how to prove what happened. Commands assume a saved run
(`--db audit.db`); see the end for what is simulated in this prototype.

## Quick reference

| Situation | Do this |
|---|---|
| The agent did something clearly wrong, or you are unsure | **Pull the kill switch** (below). Investigate afterwards |
| A tier was demoted automatically | Look at why (`transitions`), prove it (`replay`), fix, then resume |
| Someone asks "why is this tier not promoted?" | `rollout explain --db audit.db --tier N` |
| Someone asks "why was it demoted or promoted?" | `rollout transitions --db audit.db`, then `rollout replay --db audit.db <number>` |
| Costs or rate limits stop an LLM run | Re-run the same command later; cached replies are reused |

## 1. Kill: stop the agent now

The kill switch moves **every promoted tier to Shadow at once** and **freezes promotions** until an
operator resumes them. Nothing the agent proposes is acted on afterwards.

In the simulated harness:

```bash
rollout run --seed 1 --n 1500 --copilot --kill-at 1000 --db audit.db
```

The recorded transition reads `manual kill switch at case 1000`, and `rollout explain` shows
`kill switch engaged: promotions are frozen until resumed`. In code, the controls are
`StageController.kill(case_index)` and `StageController.resume()`.

## 2. Understand what demoted a tier

```bash
rollout transitions --db audit.db          # numbered list with the reason for each move
rollout explain --db audit.db              # per-tier gate status, with what is still needed
```

Typical reasons you will see:

- `zero-tolerance event at case N`: a policy violation. Every promoted tier returns to Shadow.
- `agreement upper bound ... < floor`: quality clearly fell on one tier.
- `audit error lower bound ... > budget`: audits found too many errors in Canary or Autonomous.
- `manual kill switch`: an operator pulled it.

## 3. Prove it: replay

```bash
rollout replay --db audit.db 2
```

Replay re-runs the saved run up to that case and checks that the **same transition with the same
evidence** comes out. `same evidence: YES` means the record is consistent with what the system
would do. `NO` (exit code 1) means the record or the code no longer matches; **do not rely on that
record** until you know why. Replay proves consistency, not that the real world matched.

## 4. Recover and resume

1. Confirm the trigger with `transitions` and `replay`.
2. Fix the cause: the agent, its model version, the policy text, or the data feed.
3. Changing any of those **restarts the evidence** for the affected tiers; they re-earn each stage.
4. The engineering lead signs off; the support operations lead approves resuming promotions.
5. Resume (`StageController.resume()`), then watch the next weekly report closely.
6. Write the incident note: trigger, evidence, replay result, fix, who approved resuming.

## 5. Checks before any real traffic

- Run `rollout backtest` on your anonymized history first. Read the zero-tolerance line, the
  unparseable-reply count and the argument-validity rate.
- Do a kill-switch drill and confirm someone on the rota can do it without help.
- Check that the model receives only the case fields, and that keys (`.env`) and caches
  (`llm_cache.jsonl`) are not in source control.

## What is simulated here

This is a prototype. Be clear about the gaps before relying on it:

- Cases, reviewers, auditors and "bad outcomes" are simulated; the LLM path has had only a small
  live smoke test.
- Time is measured in cases, not minutes. A production system needs timestamps and a real clock.
- Kill and resume are controller methods plus a simulated flag. **A production deployment needs an
  operator-facing control wired to the real traffic router**, tested in a drill.
- The reply cache and audit database are local files. Production needs access control, retention
  and backups.
- Prompt injection and adversarial inputs are not defended against.