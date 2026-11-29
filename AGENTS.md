# Agent rules for janis

## Decoding any model

Every model family janis serves (`qwen`, `qwen35`, `gemma`, `inkling2`, and the next) follows these rules. The method behind them: `.agents/skills/model-decoding.md`. What is known, every measurement and what is open: `docs/performance.md` — add to it with each measured change.

| # | Rule |
|---|---|
| 1 | One conversation alone stays bit-identical through any change to a model's forward. Prove it with the family's existing reference tests. |
| 2 | Every family has a reference test (MLX) and a ggml test on the same tiny synthetic model: the ggml CPU backend runs the code CUDA runs. |
| 3 | Every chat family decodes several conversations in one forward: a `qwen.BatchStepper`, `Slots()` = `JANIS_PARALLEL`. Token-wise operations (projections, MLP or experts, norms, gates) run once on B rows. Sequence operations run once over a **pool of the B rows**, not once per conversation: one key/value buffer a layer visit for all B, written at one slot, one attention op with a mask per row, convolution windows stacked [B, C, K] (`qwen35` pools, `inkling2/rows.go`). A step's nodes must not grow with B. |
| 3a | The batched step is **recorded and replayed** (a CUDA graph on a GPU), as one conversation's is. It records again only when a reply joins or ends, or a bucket is passed. On an RTX 5090, Inkling at 8 streams: per-conversation nodes, unrecorded, 48 tok/s; pooled and recorded, 196 tok/s. |
| 4 | A batched step gives each conversation the logits of its step alone, tested on both backends, and several batched steps give each the tokens it generates alone. |
| 5 | A speed claim names the ceiling: `hyperscalr speed MODEL --batch N --context C` for the card it ran on, the measured tok/s, and the share. |
| 6 | A batching claim shows the requests decoded together: time to first token must not grow by a fixed step per request. A queued run is one stream, whatever `JANIS_PARALLEL` says. |
| 7 | Cache bytes a token come from the config (kv heads, head dim, cache type, sliding window, linear state), in one place the fit and the estimate both read. |
| 8 | A request that sets no sampling gets the model's own `generation_config.json` (`serve/sampling.go`). Never copy another model's settings into a family. |
| 9 | A fast path is on by default once measured on a GPU, with an env var to turn it off. An unmeasured one is opt-in. |
| 10 | GPU checks run on a rented on-demand box, under $1, destroyed after. Results go in the PR: card, model, command, numbers. |
| 11 | Memory a stream is measured (the GPU's memory used, from idle to N streams, divided by N) and compared with the formula's cache a stream (`hyperscalr speed`). Above twice the formula is a bug to fix before more streams are claimed: pooled Inkling held 0.75 GB a stream at 2k tokens against 0.22 GB, and 12 streams did not fit on 32 GB. |
| 12 | A cache format change reports speed as well as memory, at the same streams. Q8_0 keys on Inkling let 12 streams fit where 8 did, and cut the box from 196 to 162 tok/s at 8. |

## State of the families (2026-11-28)

| Family | Batched decode | Measured share of the ceiling |
|---|---|---|
| `qwen35` (Qwen3.5, Qwen3.8) | yes (`qwen35.BatchDecoder`) | not measured against a ceiling |
| `inkling2` (Inkling 2) | pooled rows, recorded (`JANIS_INKLING_ROWS=1`, #83); per-conversation rows without it (#75) | RTX 5090: 1 stream 18%; pooled 4 and 8 streams 25% (161, 196 tok/s); per-conversation 6%. With Q8_0 8-bit experts, flat convolutions and parallel sampling (opt-in): a decode step of 32 rows 45% (611 tok/s); the server's sweep at 32 requests 19% (258 tok/s), prefill and rows joining or ending the rest. With fixed rows and host marks (`JANIS_FIXED_ROWS=1 JANIS_INKLING_HOST_MARKS=1`): 32 requests 26% (349 tok/s, $0.40/M at $0.50/h), 40 requests 24% (373 tok/s, $0.37/M) |
| `qwen` (Qwen3) | no | — |
| `gemma` | no | — |
