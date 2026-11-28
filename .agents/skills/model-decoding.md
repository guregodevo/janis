---
name: model-decoding
description: How a janis model family decodes and how a change to it is proven - batched decode for any model, the tests it needs on MLX and ggml, and measuring tok/s against the card's ceiling
user-invocable: true
disable-model-invocation: false
---

# Decoding a model in janis

## What a decode step costs

A step makes one token for each of the B conversations decoding together. It reads every weight it uses once for all B, and each conversation's cache.

| Term | Formula |
|---|---|
| bytes a step | Σ layers · passes · (dense + experts · u(B)) + head + B · cache read |
| u(B), a layer's experts touched | 1 − (1 − k/E)^B |
| cache read a conversation | full attention: 2 · kv heads · head dim · bytes · context; sliding: up to the window; linear: the state, read and written |
| step time, the ceiling | bytes ÷ the card's bandwidth (vast's measured `gpu_mem_bw`) |

`hyperscalr speed MODEL --batch N --context C --gpu "CARD"` computes it from the model's safetensors headers and the card's offer. The engine's share is measured tok/s ÷ that ceiling.

Consequences for janis:

| Fact | So |
|---|---|
| One conversation reads every weight a step for one token | without batching, a box makes one stream's tok/s whatever `JANIS_PARALLEL` says |
| A dense model's weights are read once for all B | batching is close to B times the throughput until caches fill memory |
| A mixture of experts touches more experts as B grows | its batching gain is smaller; count u(B) |
| A looped layer runs once a pass | its weights are read once a pass: count passes |
| Caches fill memory before bandwidth runs out | the cache's type and bytes a token decide how many conversations fit |

## Batched decode for a family

| Part of the forward | Batched step |
|---|---|
| Embedding, norms, projections, MLP, routed experts, gates, depth mixing | once, on [1, B, hidden]: the B decode tokens as the token axis |
| Attention: its cache update, positions, masks, the scores | per conversation, its cache and its position; or once over a pool of the B rows, each row's position and mask an input |
| Short convolutions over the sequence, recurrent or linear states | per conversation, or stacked [B, ...] and run once |
| The head | once, B rows of logits |

Implement `qwen.BatchStepper` (`Step(b, toks, offsets, caches) []float32`, B rows of the vocabulary's logits) plus the slot decoder's `Settle`, `Drop`, `Ran`; let `Engine.Slots()` return `parallel` for the family; make slot sessions without speculation (a draft head's cache is not advanced by a batched step). Reference: `qwen35/batch.go`, `inkling2/batch.go` (#75).

A step whose node count grows with B is host-bound on a GPU: each conversation's attention is a dozen kernels a layer, recorded and launched. Pool the rows so the count stays flat, and record the step so it is replayed: what moves from step to step (tokens, positions, cache slots, masks) is an input of the graph. `inkling2/rows.go` (`engine.RelRows`) puts every row's next token at the same slot of its pool, so the distance from the query to a slot, and the bias it reads, is the same in every row; only a mask tells the rows apart.

## Tests a family's decoding needs

| Test | Backends |
|---|---|
| Every layer visit matches the reference | MLX against the reference implementation |
| ggml follows the reference | ggml (CPU here, CUDA on a GPU host) |
| Steps give the logits of one pass | both |
| A batched step gives each conversation the logits of its step alone: B ≥ 3, different prompts and lengths, one past any sliding window | both |
| Replies decoded together are the replies decoded alone (greedy, several steps); marks and truncation still work | both |
| The engine decodes the family's slots together | MLX; ggml with `JANIS_BACKEND=ggml -tags ggml` |

A check that the tests catch a broken batch: read one conversation's cache for all rows, or one position for all; the tests must fail.

## Measuring on a GPU

| Step | How |
|---|---|
| Card | one on-demand vast box, `hyperscalr up --with janis --model M --janis-ref BRANCH`, under $1, destroyed after |
| Requests | N at once, `JANIS_PARALLEL=N`, each its own prompt, the same `max_tokens`, streamed |
| Rate | each stream from its first token to its last; the box's is tokens ÷ wall time |
| Together or queued | time to first token growing by a fixed step per request means queued |
| Ceiling | `hyperscalr speed M --batch N --context C`, C = prompt + half the output |
| Report | card, `JANIS_PARALLEL`, measured, ceiling, share, GPU memory used |

The RTX 5090 sweep of 2026-11-28 is the example: on main, Inkling at `JANIS_PARALLEL` 1, 4, 8 and 16 made 78–79 tok/s every time, time to first token grew by ~13 s per request, so the requests were queued: 19% of the one-stream ceiling, 8% of the 16-stream one.
