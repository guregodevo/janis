# Experiment rules

## Before the run

| # | Rule |
|---|---|
| 1 | Check the harness against the model's own template ([01](../playbook/01-check-the-harness-first.md)). |
| 2 | Check the ledger. Rerun a rejected idea only with a reason its row does not cover. |
| 3 | Know the ceiling and the failure kinds ([02](../playbook/02-ceiling-and-budget.md)). Say which kind the edit should reduce. |
| 4 | Fix the edit, the cap, the seed, the problems and the test before any problem is scored. |
| 5 | Size the run for the gain you expect ([03](../playbook/03-statistics.md)). If the budget does not reach it, say so first. |
| 6 | Deterministic checks first. One paid run at most per question; a run under about $1 on an on-demand host needs no ask. |

## During the run

| # | Rule |
|---|---|
| 7 | Checkpoint arm first, then the edit, on one server start. |
| 8 | A control that changes answers, when the question is "better than a reseed". |
| 9 | Confirm after start that the edit is applied (`GET /v1/weights`) and the GPU is in use. |
| 10 | Do not read a verdict from a partial tally. |

## After the run

| # | Rule |
|---|---|
| 11 | Dev PASS: run held-out. Dev FAIL: stop. Held-out decides. |
| 12 | Report gained, lost, points, p, at-cap counts and mean tokens for each arm. |
| 13 | Check whether the mechanism you named shows in the data. |
| 14 | Record the run the same day: case file, ledger row, chapter if a rule changed. |
| 15 | Destroy rented hosts and say what state everything is in. |
