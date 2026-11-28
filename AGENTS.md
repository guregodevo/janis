# Agent rules for janis

## Decoding any model

Every model family janis serves (`qwen`, `qwen35`, `gemma`, `inkling2`, and the next) follows these rules. The method behind them: `.agents/skills/model-decoding.md`.

| # | Rule |
|---|---|
| 1 | One conversation alone stays bit-identical through any change to a model's forward. Prove it with the family's existing reference tests. |
| 2 | Every family has a reference test (MLX) and a ggml test on the same tiny synthetic model: the ggml CPU backend runs the code CUDA runs. |
| 3 | Every chat family decodes several conversations in one forward: a `qwen.BatchStepper`, `Slots()` = `JANIS_PARALLEL`. Token-wise operations (projections, MLP or experts, norms, gates) run once on B rows; only sequence operations (attention, its cache, short convolutions, positions) run per conversation, or once over a pool of the B rows (`qwen35` pools, `inkling2/rows.go`). |
| 4 | A batched step gives each conversation the logits of its step alone, tested on both backends, and several batched steps give each the tokens it generates alone. |
| 5 | A speed claim names the ceiling: `hyperscalr speed MODEL --batch N --context C` for the card it ran on, the measured tok/s, and the share. |
| 6 | A batching claim shows the requests decoded together: time to first token must not grow by a fixed step per request. A queued run is one stream, whatever `JANIS_PARALLEL` says. |
| 7 | Cache bytes a token come from the config (kv heads, head dim, cache type, sliding window, linear state), in one place the fit and the estimate both read. |
| 8 | A request that sets no sampling gets the model's own `generation_config.json` (`serve/sampling.go`). Never copy another model's settings into a family. |
| 9 | A fast path is on by default once measured on a GPU, with an env var to turn it off. An unmeasured one is opt-in. |
| 10 | GPU checks run on a rented on-demand box, under $1, destroyed after. Results go in the PR: card, model, command, numbers. |

## State of the families (2026-11-28)

| Family | Batched decode | Measured share of the ceiling |
|---|---|---|
| `qwen35` (Qwen3.5, Qwen3.8) | yes (`qwen35.BatchDecoder`) | not measured against a ceiling |
| `inkling2` (Inkling 2) | #75; pooled rows, recorded (`JANIS_INKLING_ROWS=1`) | one stream: 19% (RTX 5090), 25% (RTX A6000); pooled rows not measured |
| `qwen` (Qwen3) | no | — |
| `gemma` | no | — |
