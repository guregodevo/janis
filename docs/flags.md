# Flags: what each fast path does, what it measured, and its default

Every `JANIS_*` switch of a fast path, with the measurement behind it. `AGENTS.md` rule 9: a fast path is on by default once measured on a GPU, with an env var to turn it off; an unmeasured one is opt-in. The proposed default is resolved when janis starts, from the host: the backend (CUDA, Metal, CPU), whether janis's ggml patches are in the build (a probe, as `GDN_INPLACE` does), and the card's free memory against `JANIS_PARALLEL`. Setting a flag to `1` or `0` overrides it.

Numbers: Qwen3.8-27B 4-bit on an RTX 5090 unless the row names Inkling 2 Mini; findings are in `docs/performance.md`.

## Qwen3.5 family and the ggml backend

Since #131 janis resolves these when it opens a model (`defaults.go`, `resolveFastPaths`): each is set to the value in "Today" when its env var is not set, and an env var set, to `0` among others, decides its own. janis prints what it turned on. One host, the 27B (r49): 20 streams with no flag set 630.5 and 618.8 tok/s, with every flag set by hand 623.9 and 617.1; staggered 258.3 and 258.6; 12 streams 468.3 with no flag set, 314.6 with every one off.

| Flag | What it does | Measured | Same bits | Today | Proposed default |
|---|---|---|---|---|---|
| `JANIS_PARALLEL_SAMPLE=1` | samples a step's rows on every core, not in turn | 20 streams 351.1 → 373.7 tok/s, 12 streams 300.6 → 320.3 (2026-11-30); Inkling 107 → 62 ms a step at 32 rows (finding 23) | yes (`TestRowsDrawnInParallelAreTheRowsDrawnInTurn`) | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_GQA_ROWS=1` | a pool's attention reads each key once for the query heads that share it | 20 streams 425.5 → 449.7 tok/s (#113) | batched = alone (aeda6a3) | on, CUDA, Qwen3.5 family | as today |
| `JANIS_FUSE_PROJ=1` | a layer's projections of one input in one matmul (~500 → ~260 a step) | 20 streams 308.4 → 327.7 tok/s (#113) | exact on the CPU tests | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_GDN_INPLACE=1` | a recorded step's delta net writes its state in place (patch `gdn-inplace.py`) | 20 streams 376.7 → 404.3 tok/s; 3.0 GB of copies a step gone (#113) | yes | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_FEWER_COPIES=1` | the delta net reads q, k, v, the conv's input and the gate where they lie | prefill 438 → 426 ms, strided copies 17.6 → 8.3 ms (r28, branch `chunked-gdn` for the conv and gate); decode +0.2–1% (#113) | yes (CUDA test) | on, CUDA, Qwen3.5 family | as today |
| `JANIS_MOVE_ROWS=1` | rows stay stacked when a reply joins or ends | 16 and 20 streams fit where they ran out of memory; 12 streams 309.9 → 302.5 tok/s (#100) | yes | on, CUDA, Qwen3.5 family, `JANIS_PARALLEL` ≥ 2 (r58, with the conv update it carries: 12 streams 480.8 → 497.6 tok/s in a burst, 221.1 → 224.6 staggered; 6 streams 276.0 → 279.3 and 175.5 → 178.7; 2 streams 134.3 → 138.1; finding 87) | as today |
| `JANIS_HOST_MARKS=1` | a recurrent layer's prompt mark in host memory | 20-stream peak 31.7 → 27.5 GB; 24 streams fit (582.2 tok/s); 20 streams −2.6% (finding 46); four agents of ~19k tokens: 18 errors of 92 calls → 0 of 144, 0 of 232 and 3 of 238 (finding 95) | yes | on, CUDA, Qwen3.5 family, `JANIS_PARALLEL` ≥ 2 | as today: it adds 25–30 ms to a prompt and no tok/s (r58), frees 2–7 GB at 12 streams, and is what lets four long conversations fit a 32 GB card |
| `JANIS_HOST_MARKS_LATER=1` (with `JANIS_HOST_MARKS=1`) | a prompt's marks stay on the device at its end and move to host memory between the steps that follow, the last prompt's before the next is read | first token p50 −20 to −40 ms and a prompt −30 to −70 ms with staggered arrivals; a burst of 20 the same tok/s, peak +2–3 GB (finding 94) | yes: the next turn's logits the same read from a mark on the device or moved (`TestMarksMovedToHostMemoryLaterGiveTheNextTurnsLogits`) | off | opt-in: a burst's peak |
| `JANIS_PREFILL_ALL=N` | up to N waiting requests begin before the next step | N=6: 20 streams 447.5 → 522.5 tok/s, last first token 14.1 → 11.0 s; all 20 ran out of memory before host marks (findings 44, 45) | yes | 6, CUDA, Qwen3.5 family, `JANIS_PARALLEL` ≥ 6; else 1 | as today |
| `JANIS_GGML_GDN_TILES=6` | the delta net over a prompt, 4 lanes a state column (patch `gdn-tiles.py`) | delta net 47.5 → 25.8 ms a prompt (finding 54); a 1,100-token prompt 557.5–561.0 → 516.5–527.5 ms against main on one host, burst 517.1 → 523.5 tok/s (finding 74, r43) | no: next-token KL to the kernel 0.003–0.013 nats on the 27B, as two other orders differ from each other (0.004–0.059); perplexity +0.0021 ± 0.0018 nats a token over 16 windows, not significant (finding 73, r42) | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_TOPK=84` | a replayed step reads 84 candidates a row, selected on the device (patch `topk-select.py`; `JANIS_GGML_TOPK_SELECT=0` sorts instead), not every logit | a 20-row step 24.71 / 25.17 → 24.13 / 24.28 ms, burst 582.8 / 575.5 → 590.2 / 587.0 tok/s; the select 0.16–0.24 ms against ggml's sort 1.26–1.49 (finding 75, r47) | yes: top-k 20, top-p 0.95 and a repeat penalty draw what they draw from every logit at k ≥ 84; sampled replies the same | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_CONV_UPDATE=1` | a stacked decode step's conv is one kernel a layer that reads each row's new input where it lies and shifts the stored inputs in place, by slot (patch `conv-update.py`; janis builds the node only where ggml-cuda exports the patch's marker) | a 20-row step 23.85 / 24.20 → 22.97 / 23.17 ms, burst 599.7 / 588.8 → 612.0 / 607.3 tok/s (finding 78, r48) | yes: the op's outputs, after SiLU too, and 8 batched steps' logits and tails (r48) | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_GDN_FUSE=1` | a decode step's delta net layer prepares the scan's inputs in one kernel (q and k normalized, scaled and repeated; the log decay and the write, read where they lie in the fused projection) and its output in another (silu(z) · norm(y)), in place of ~16 a layer (patch `gdn-decode.py`; where the conv update runs) | a 20-row step 22.73 / 23.00 → 22.23 / 22.46 ms, burst 632.2 / 622.8 → 640.3 / 633.9 tok/s, staggered 258.9 / 258.5 → 260.7 / 260.9; a step 3,560 → 2,792 nodes (finding 86, r57) | yes: 8 batched steps the same logits and states (`TestBatchedStepsWithTheFusedDeltaNetDecodeAreTheStepsWithoutIt`) | on, CUDA, Qwen3.5 family | as today |
| `JANIS_BEGIN_LATE=1` | a prompt's last token is read by the next batched step, not a forward of its own, on moving rows as on fixed rows | a prompt 421–426 → 402–411 ms, a stream's longest gap 0.53 → 0.51 s, burst +0.2 to +0.9%; first token p50 0.551–0.565 → 0.556–0.577 s (finding 89, r60, r61) | greedy replies the replies alone (engine tests) | off | opt-in: the first token is not better |
| `JANIS_PREFILL_SLICE=N` (with `JANIS_FIXED_ROWS=1 JANIS_HOLD_BY_GATE=1 JANIS_ROW_PREFIX=1`, Qwen3.5 family) | a prompt is read N tokens at a time and the running replies decode a token between two slices | staggered, 20 requests: a stream's longest gap 0.54 → 0.20 s at N=512 with the first token unchanged, → 0.12 s at 256 with the first token 0.06 s later; tok/s +1 to +2% over main; a burst of 12 −7% (finding 95) | the next token within KL 0.0006 nats of the prompt read whole on the 27B; each reply the reply of the same slices alone (tests) | off | opt-in until fixed rows hold in a burst |
| `JANIS_GGML_GDN_PROMPT=1` | a prompt's delta net layer through vLLM's prefill conv in f32: conv over the stored tail and the inputs where they lie, SiLU, q and k norm, gates in one kernel; the output in the fused op (patch `gdn-prompt.py`) | a prompt −9 to −11 ms; burst +0.7%, staggered the same (finding 97, r72) | no: the 27B's next token within KL 0.0017 nats, the same top token; the op alone: the tail bit for bit, y and state within 1e-8 | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_FLASH_PROMPT=1` | a prompt chunk's attention in ggml's flash kernel, the value cache copied back from its transposed layout; decode steps as before | a prompt's kernels −7 to −9 ms, wall −6 to −8 ms; staggered +0.3%, burst +0.6% (finding 99, r71) | no: KL 0.000003–0.0006 nats to the three ops on the 27B, the same top token | on, CUDA, Qwen3.5 family | as today |
| `JANIS_GGML_GDN_TILES=1-5`, `7` | other layouts of the same kernel | 1–5: the kernel's bits, 1.09–1.47 ms a scan, no gain; 7: 1.00 ms | 1–5 yes, 7 no | off | for measuring only |

## Inkling 2 family

| Flag | What it does | Measured | Same bits | Today | Proposed default |
|---|---|---|---|---|---|
| `JANIS_GGML_SHORTDOTS=1` | dots of ~8 as products and adds, not a warp an element | prefill −21%, 40 streams +10% (#91, finding 34) | no: ggml's dot uses FMA | off | to review: needs a quality figure (rule 9, playbook 7.6) |
| `JANIS_GGML_FLATCONV=1` | the conv's taps summed as ggml-cuda's `sum_rows` does | part of 69.6 → 52.4 ms a step at 32 rows (finding 21) | yes, by construction | off | to review |
| `JANIS_FIXED_ROWS=1`, `JANIS_INKLING_HOST_MARKS=1` | rows kept in place across joins; sliding windows of marks in host memory | Inkling: joins and ends 26.1 → 3.6 s at 32 streams, 272.5 → 348.6 tok/s (#90). The 27B with `JANIS_HOLD_BY_GATE=1 JANIS_ROW_PREFIX=1`: 1–3% above moving rows in bursts of 6, 12 and 20 and with staggered arrivals, the stall at an arrival 0.55 → 0.45 s; a burst of 20 peaks at 31,970 MiB of 32,607 while the prompts are read (finding 92) | yes | off | opt-in until a step's token budget is fixed at start (finding 93) |
| `JANIS_HOLD_BY_GATE=1` (with `JANIS_FIXED_ROWS=1`, Qwen3.5 family) | a held row's state kept by its gates, the scan in place, the conv update skipping the row; not a blend of old and new states | a step 29.2 → 20.0 ms at 12 slots of the 27B, 41.6 → 23.6 at 20; staggered +17% and +23% (finding 81) | yes for the rows on; a held row's state is the one it had | off | on with fixed rows once a second host agrees |
| `JANIS_ROW_PREFIX=N` (with `JANIS_FIXED_ROWS=1 JANIS_HOLD_BY_GATE=1`, Qwen3.5 family) | a step computes the slots up to the last reply's, by multiples of N, on a recorded step kept for that count; the last reply's rows move to a free slot before it | staggered 257.5 → 262.7 tok/s at 20 slots, the longest gap 0.57 → 0.48 s, peak −2.6 GB; a burst of 12 −2%; a burst of 20 runs out of memory on fixed rows (finding 82) | each reply the reply alone (tests) | off | opt-in: bursts are slower |
| `JANIS_GGML_MXFP8=q8_0` | 8-bit float experts as Q8_0 | −3.6 GB idle; off by 0.54–0.59% of the weights' norm (finding 12) | no | off | opt-in: no quality figure |

## Debug switches (no default to choose)

| Flag | Prints |
|---|---|
| `JANIS_GGML_MEMLOG=1` | what device memory each buffer holds (`ggml resident`) |
| `JANIS_GGML_COPYLOG=1` | the bytes each backend method copies, by call site (branch `host-paths`) |
| `JANIS_GGML_HOSTLOG=1` | the host's reads, writes and waits on the device, by call site, with time, every 10 s (branch `host-paths`) |
| `JANIS_PPROF=ADDR` | Go's profiles over HTTP (branch `host-paths`) |
| `JANIS_PREFILL_TRACE=1`, `JANIS_BATCH_STATS=1`, `JANIS_GGML_TIMING=1` | where a prefill's and a step's wall time goes |

## Before a default changes

| Check | Why |
|---|---|
| One GPU run with no `JANIS_*` set matches the run with the flags set (tok/s, the GPU tests) | the resolution picks what was measured |
| The Mac (MLX) and CPU tests unchanged | nothing was measured there; the defaults leave them as they are |
| A threshold (streams, memory share) comes from a sweep across it | `MOVE_ROWS` lost 2.4% at 12 streams; `HOST_MARKS` 2.6% at 20 |
