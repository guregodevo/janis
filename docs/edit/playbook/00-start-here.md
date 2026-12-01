# 00 Start here

The order of work on a model. Each step is cheaper than the one after it, and each has stopped a wasted run here.

| Step | Question | Page | Cost on the 4B |
|---|---|---|---|
| 1 | Does the harness ask the model the way its own template does? | [01](01-check-the-harness-first.md) | minutes, no GPU |
| 2 | What do the settings alone give: thinking on, off, the cap? | [01](01-check-the-harness-first.md), [02](02-ceiling-and-budget.md) | one run of 280 |
| 3 | What is the ceiling, and what share of failures can an edit reach? | [02](02-ceiling-and-budget.md) | one run at a large cap |
| 3b | Do the problems produce the failure the edit targets? Pilot 16 to 24 of each family | [27B case](../cases/qwen3.8-27b.md) | under $1 |
| 4 | How many problems does the expected gain need? | [03](03-statistics.md) | arithmetic |
| 5 | Is the edit fixed before any problem is scored? | [protocol](../protocol/experiment-rules.md) | none |
| 6 | Dev run: checkpoint, control, edit, one server start | [03](03-statistics.md), [06](06-hosts-and-repeatability.md) | 2 to 4 h on a 4090 |
| 7 | Held-out, only on a dev PASS | [03](03-statistics.md) | the same again |
| 8 | Record the run, the ledger row and the decision | [README](../README.md#how-to-add-to-it) | minutes |

## Read a failure before choosing an edit

| What the wrong answers look like | Meaning | Where to go |
|---|---|---|
| Short replies with no thinking | the model skipped the think block | harness first ([01](01-check-the-harness-first.md)); an edit is the wrong tool |
| Replies that ran out at the cap | thinking is too long or loops | raise the cap to find the ceiling ([02](02-ceiling-and-budget.md)); then an edit that shortens thinking ([04](04-parameter-edits.md), [05](05-direction-edits.md)) |
| Finished replies that are wrong | reasoning errors | no edit tried here targets this |
| The edit flips many answers both ways | the edit acts as a new seed | [03](03-statistics.md): compare its flips with a reseed's |

## The six findings so far

| # | Finding | Page |
|---|---|---|
| 1 | Check the chat template against the model's own before anything else | [01](01-check-the-harness-first.md) |
| 2 | Two "modes" in a token histogram are a hint of a harness choice, not a model trait | [01](01-check-the-harness-first.md) |
| 3 | One run at a large cap gives the score at every smaller cap | [02](02-ceiling-and-budget.md) |
| 4 | An edit that flips answers is not an edit that helps; count gained against lost | [03](03-statistics.md) |
| 5 | A dev PASS is not a result; the held-out run decides | [03](03-statistics.md) |
| 6 | On CUDA, restart the server after a revert | [06](06-hosts-and-repeatability.md) |
