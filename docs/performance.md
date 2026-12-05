# Decode performance: what is known

What memdoorllm's decode speed and cost are, how they are computed and measured, and what each change did. The rules that follow from it are in `AGENTS.md`; the method in `.agents/skills/model-decoding.md`. Numbers here are measured unless a row says "ceiling" or "formula".

## The ceiling

A decode step makes one token for each of the B conversations decoding together. It reads every weight it uses once for all B, and each conversation's cache. On a GPU that reading, not arithmetic, sets the time.

| Term | Formula |
|---|---|
| bytes a step | Σ layers · passes · (dense + experts · u(B)) + head + B · cache read |
| u(B), a layer's experts touched | 1 − (1 − k/E)^B; uniform routing reads the most bytes (Jensen) |
| cache read a conversation | full attention: 2 · kv heads · head dim · bytes · context; sliding: up to the window; linear: the state, read and written |
| step time | max(bytes ÷ bandwidth, B · FLOPs a token ÷ FLOPS) |
| tok/s | 1/step a stream; B/step the box |
| $/M | $/h ÷ (3,600 · box tok/s) · 10⁶ |
| share | measured tok/s ÷ ceiling |

`hyperscalr speed MODEL --batch N --context C --gpu "CARD"` (guregodevo/hyperscalr) computes it from the model's safetensors headers and the card's vast offer (measured `gpu_mem_bw`, `gpu_ram`). `--split tensor|layers` covers several GPUs; `--openrouter ID` prints the cheapest API host's prices beside it.

## The models

| | Inkling 2 Mini 4-bit | Qwen3.8-27B 4-bit |
|---|---|---|
| Weights | 17.31 GB (experts NVFP4-style: 4-bit, U8 scale per 16) | 16.05 GB |
| Layers, passes a token | 24, 48 (layers 6–17 run 3 passes) | 64, 64 |
| Attention | 20 sliding (window 1,024), 4 global (8 global passes) | 16 full, 48 linear (float32 state) |
| Experts | 128, 8 a token, 4,478,976 bytes each | dense |
| Active params | 5.17B | 25.62B |
| Cache a stream at 16k tokens, bf16 | 0.70 GB | 1.23 GB |
| Sampling (`generation_config.json`) | temperature 1.0 | temperature 1.0, top_p 0.95, top_k 20 |

## Measured on GPUs (Inkling 2 Mini, 2026-11-28)

Requests: N at once, each its own ~1,400-token prompt, 1,024 tokens out, streamed. Ceilings at a 1,900-token context.

| Card | Build | Streams | Box tok/s | Ceiling | Share | $/M out | GPU MiB |
|---|---|---|---|---|---|---|---|
| RTX A6000 ($0.54/h) | main | 1 | 45.7 (a stream, ~7k context) | 184 | 25% | ~3.3 | 22,745 idle |
| RTX 5090 ($0.62/h) | main (queued) | 1–16 | 78–79 | 431 | 18% | 2.18 | 24,986–25,006 |
| RTX 5090 | #75, per conversation, unrecorded | 4 | 42 | 654 | 6% | 4.10 | 26,804 |
| RTX 5090 | #75 | 8 | 48 | 777 | 6% | 3.59 | 29,168 |
| RTX 5090 | #75 | 16 | out of memory: 2.4 GB of step results | 973 | — | — | — |
| RTX 5090 | #83, pooled, recorded (`MEMDOORLLM_INKLING_ROWS=1`) | 1 | 78 | 431 | 18% | 2.21 | 24,990 |
| RTX 5090 | #83 | 4 | 161 | 654 | 25% | 1.07 | 27,572 |
| RTX 5090 | #83 | 8 | 196 | 777 | 25% | 0.88 | 30,718 |
| RTX 5090 | #83 | 12, 16, 32 | out of memory (cache buffers of 2–4.5 MiB) | | | | |
| RTX 5090 | #83 + `MEMDOORLLM_KV=q8_0` | 8 | 162 | 777 | 21% | 1.06 | 29,170 |
| RTX 5090 | #83 + `MEMDOORLLM_KV=q8_0` | 12 | 150 | 870 | 17% | 1.15 | 31,544 |
| RTX 5090 ($0.66/h) | #88 + `MEMDOORLLM_GGML_MXFP8=q8_0` | 8 | 177 | 775 | 23% | 1.04 | 19,438 (17,142 idle) |
| RTX 5090 | #88 + `MEMDOORLLM_GGML_MXFP8=q8_0` | 16 | 198 | 973 | 20% | 0.93 | 21,454 |
| RTX 5090 | #88 + `MEMDOORLLM_GGML_MXFP8=q8_0` | 32 | 187 | 1,350 | 14% | 0.98 | 28,128 |
| RTX 5090 | + `MEMDOORLLM_GGML_FLATCONV=1 MEMDOORLLM_PARALLEL_SAMPLE=1` | 8 | 225 | 775 | 29% | 0.82 | 19,450 |
| RTX 5090 | + `MEMDOORLLM_GGML_FLATCONV=1 MEMDOORLLM_PARALLEL_SAMPLE=1` | 16 | 262 | 973 | 27% | 0.70 | 21,454 |
| RTX 5090 | + `MEMDOORLLM_GGML_FLATCONV=1 MEMDOORLLM_PARALLEL_SAMPLE=1` | 32 | 258 | 1,350 | 19% | 0.71 | 28,202 |
| RTX 5090 | + both, 48 | 48 | out of memory (a key and value pool) | 1,729 | | | |

OpenRouter's cheapest Inkling host, Darkbloom (nvfp4), lists $0.02625/M in and $0.105/M out; its measured speed a stream was 51.6 tok/s (median of 38 calls; p10 36.9, p90 73.2).

## Where a batched step's time goes (Inkling 2 Mini, RTX 5090, 2026-11-29)

A replayed batched step of the real model, measured apart from the server: `TestGGMLMeasureRealBatchedSteps` (`MEMDOORLLM_MEASURE_INKLING=<model dir>`), B conversations of ~1,400-token prompts joined one by one as the server joins them, 40 greedy steps timed, experts Q8_0 where 8-bit (`MEMDOORLLM_GGML_MXFP8=q8_0`), $0.66/h.

| How | What it gives |
|---|---|
| The test's timing | a step's wall time, its graph calls (the device) and the rest (the host) |
| nsys, `--capture-range=cudaProfilerApi --cuda-graph-trace=node`, `MEMDOORLLM_MEASURE_NCU=1` | every kernel of the timed steps; ncu reads GPU counters, which the vast host refused (`ERR_NVGPUCTRPERM`) |
| `MEMDOORLLM_MEASURE_CPUPROF=<path>` | the host's profile of the timed steps |
| `MEMDOORLLM_MEASURE_HASH=1` | a hash of every row's logits over the timed steps, to hold a change to the same bits |

| B | Step ms | Graph calls ms | Host ms | Box tok/s |
|---|---|---|---|---|
| 8 | 24.5 | 20.4 | 4.2 | 326 |
| 16 | 41.7 | 31.9 | 9.8 | 384 |
| 32 | 69.6 | 51.1 | 18.5 | 460 |

From 8 to 32 rows a step grows 45 ms: 31 on the device, 14 on the host. The ceiling grows 13.4 ms (10.3 to 23.7).

Kernels a step (nsys, 5 steps):

| Kernel | B = 8, ms | B = 32, ms | What |
|---|---|---|---|
| Routed experts: `mul_mat_vec_q_moe` (8 tokens), `mul_mat_q` + stream-k fixup (32) | 4.75 | 18.6 | at 32: 44 NVFP4 passes, 22 GB in 15.1 ms, the card's bandwidth |
| Dense projections (Q4_1) | 1.75 | 1.54 | |
| `concat_f32_non_cont` | 1.52 | 4.88 | `ShiftIn`: the windows' 4 taps innermost, a block of 256 threads for 4 values |
| `reduce_rows_f32` | 1.34 | 4.90 | `ConvTaps`: a sum over 4 taps, a warp a row |
| `mul_mat_f` (f16) | 1.21 | 4.42 | attention over the pooled caches |
| `mul_mat_vec_f` (f32) | 0.94 | 3.38 | `WeightedSum`, `DepthMix`: dots of 8 |
| cuBLAS | 0.18 | 1.97 | |
| Logits, device to host | 0.90 | 3.62 | 25.7 MB at 32 rows |
| All kernels | 18.55 | 47.46 | 4,896 and 5,290 a step |

The host at 32 rows (pprof, 100 steps): the graph call 53 ms a step, the logits read 3.9 ms, each row's argmax in turn 5.1 ms, a 25.7 MB slice of logits made and cleared every step and the collections it causes (1 s of 6.9).

What changed, opt-in:

| Env | Change | Bits |
|---|---|---|
| `MEMDOORLLM_GGML_FLATCONV=1` | `ShiftIn` of B > 1 rows: the concat with the channels innermost, then a copy back. `ConvTaps` and `ConvTapsDyn` of B > 1 rows on a GPU: the taps summed by element-wise adds in the order `reduce_rows_f32` adds them (`warpSum`) | the same on the GPU (`TestTheFlatConvolutionGivesTheBitsOfTheConcatAndTheRowSum`, and the rows' logits hash at 8 and 32 rows); the CPU backend keeps its row sum, which adds in double precision |
| `MEMDOORLLM_PARALLEL_SAMPLE=1` | a batched step's rows drawn in parallel, committed in row order; a recorded step's logits read into one buffer it keeps | the same tokens: each row draws from its own random source |

| B | Step ms before | after | Graph calls before | after | Host before | after | Box tok/s before | after | Ceiling | Share before | after | $/M out before | after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 24.5 | 23.1 | 20.4 | 19.9 | 4.2 | 3.2 | 326 | 347 | 775 | 42% | 45% | 0.56 | 0.53 |
| 16 | 41.7 | 33.4 | 31.9 | 28.6 | 9.8 | 4.8 | 384 | 479 | 973 | 39% | 49% | 0.48 | 0.38 |
| 32 | 69.6 | 52.4 | 51.1 | 42.3 | 18.5 | 10.0 | 460 | 611 | 1,350 | 34% | 45% | 0.40 | 0.30 |

These are decode steps alone. The server's sweep (below) also holds the prompts' prefill, replies joining and ending, and sampling at the model's temperature.

`memdoorllm serve`, `MEMDOORLLM_INKLING_ROWS=1 MEMDOORLLM_GGML_MXFP8=q8_0 MEMDOORLLM_PARALLEL=N`, N requests of ~1,400-token prompts and 1,024 tokens out, streamed, temperature 1.0 (`sweep.py`); after = `MEMDOORLLM_GGML_FLATCONV=1 MEMDOORLLM_PARALLEL_SAMPLE=1`:

| N | Wall s before | after | Box tok/s before | after | Ceiling | Share before | after | $/M out before | after | Last first token s before | after | Decoded together s before | after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 46.0 | 36.2 | 177 | 225 | 775 | 23% | 29% | 1.04 | 0.82 | 7.3 | 7.4 | 37.2 | 27.5 |
| 16 | 82.2 | 62.1 | 198 | 262 | 973 | 20% | 27% | 0.93 | 0.70 | 16.4 | 16.2 | 61.0 | 40.8 |
| 32 | 172.7 | 126.4 | 187 | 258 | 1,350 | 14% | 19% | 0.98 | 0.71 | 43.9 | 42.4 | 87.8 | 63.0 |

The first token comes ~1.3 s later for each request: the prompts are prefilled one at a time, and the replies decode together once begun (rule 6). Where the 32-request sweep went (`MEMDOORLLM_BATCH_STATS=1`, seconds of the run):

| Phase | Before | After |
|---|---|---|
| Decode steps (987) | 105.3 (107 ms a step) | 60.8 (62 ms a step) |
| Prefills (32) | 23.3 | 23.0 |
| Rows taken back from the pools (`settle`) | 23.6 (124×) | 21.9 (108×) |
| Steps recorded again | 20.2 (65×) | 17.6 (57×) |

A step of the server took 107 ms against the test's 70: each row's draw at temperature 1.0, in turn, is ~1.2 ms. Drawn in parallel, 62 ms. Each reply that joins or ends costs every row's copy out of the pools and a new recording, ~0.5 s: 40 s of the 126.

## Fixed rows (Inkling 2 Mini, RTX 5090, 2026-11-29)

`MEMDOORLLM_FIXED_ROWS=1` with `MEMDOORLLM_INKLING_ROWS=1`: every slot keeps a row of the pool. A reply that ends takes back its own row; a reply that begins is written into its row after its prefill. The pools and the recorded step stay. With it, `MEMDOORLLM_INKLING_HOST_MARKS=1` (finding 31). All runs with #89's settings (`MEMDOORLLM_GGML_FLATCONV=1 MEMDOORLLM_PARALLEL_SAMPLE=1 MEMDOORLLM_GGML_MXFP8=q8_0`), ~1,400-token prompts, 1,024 out, temperature 1.0. Box 63156362, $0.50/h, 8 cores; ceilings from `hyperscalr speed --context 1900`.

| Streams | Build | Box tok/s | Ceiling | Share | $/M out | Joins and ends, s | Prefill, s | Peak MiB |
|---|---|---|---|---|---|---|---|---|
| 16 | without | 254.1 | 972 | 26% | 0.55 | | | 23,706 |
| 16 | fixed rows | 270.8 | 972 | 28% | 0.51 | | | 24,760 |
| 32 | without | 272.5 | 1,354 | 20% | 0.51 | 26.1 (86 settles, 46 recordings) | 21.7 | 31,380 |
| 32 | fixed rows, run 1 | 348.3 | 1,354 | 26% | 0.40 | 3.6 (31 joins, 1 recording) | 20.7 | 30,898 |
| 32 | fixed rows, run 2 | 348.9 | 1,354 | 26% | 0.40 | | | 30,898 |
| 40 | fixed rows | 373.4 | 1,539 | 24% | 0.37 | 4.9 (39 joins, 1 recording) | 25.5 | 30,864 |
| 48 | fixed rows | out of memory: 48 rows' pools, 11 GB | 1,726 | | | | | |

On box 63148436 (Japan, $0.51/h, 8 cores), fixed rows without the fixes of findings 30–32:

| Streams | Box tok/s without → with | Joins and ends, s | Step recorded |
|---|---|---|---|
| 8 | 167.1 → 184.8 | 3.4 → 1.1 | 10 → 2 |
| 16 | 177.2 → 199.6 | 18.4 → 3.6 | 33 → 2 |
| 32 | 165.7 → out of memory (findings 30, 31) | 68 of 189 | 52 → |

Every reply of the box 63156362 runs ran to its 1,024 tokens. Requests decoded together: the first token comes ~0.7 s later a request, the prefills one at a time; every stream decoded at once for 65–73 s.

## Short dots and streamed replies (Inkling 2 Mini, RTX 5090, 2026-11-29)

Box 63176518, billed $0.63/h. Every row on that box, with #89's settings and `MEMDOORLLM_INKLING_ROWS=1`. ~1,400-token prompts, 1,024 out, temperature 1.0. Ceilings: 1,354 tok/s at 32, 1,539 at 40.

| memdoorllm | 32 streams | 40 streams | $/M out at 40 | Share at 40 |
|---|---|---|---|---|
| pooled rows | 290.5 tok/s | | | |
| + fixed rows (#90, `MEMDOORLLM_FIXED_ROWS=1 MEMDOORLLM_INKLING_HOST_MARKS=1`) | 383.7 | 404.5 | 0.433 | 26% |
| + short dots (#91, `MEMDOORLLM_GGML_SHORTDOTS=1`) | 418.9 | 446.7 | 0.392 | 29% |
| + replies streamed by their tail (#92, on by default, `MEMDOORLLM_INKLING_TAIL=0` turns it off) | 436.5 | 462.5 | 0.378 | 30% |

Prefill of a 2,201-token prompt: 1,085 → 853 ms with short dots. Darkbloom's $0.105/M needs 1,667 tok/s at $0.63/h, above one 5090's ceiling at 40 streams.

## Measured on GPUs (Qwen3.8-27B 4-bit, RTX 5090, 2026-11-29)

memdoorllm main (8e50346, 3cc5f80 for the second box), `MEMDOORLLM_PARALLEL=N`, the model's own sampling, N requests at once, 1,024 tokens out. One short request after each start: the first forward takes ~26 s (finding 38). Ceilings from `hyperscalr speed Qwen3.8-27B-4bit --batch N --context C`.

~1,400-token prompts, box 63176518 ($0.63/h):

| N | Box tok/s | tok/s a stream | Ceiling | Share | Peak GB | $/M out |
|---|---|---|---|---|---|---|
| 1 | 67.5 | 70.0 | 97 | 69% | 18.6 | 2.59 |
| 2 | 114.3 | 59.8 | 191 | 60% | 19.9 | 1.53 |
| 4 | 186.9 | 51.1 | 361 | 52% | 21.2 | 0.94 |
| 8 | 231.5 | 31.9 | 653 | 35% | 26.5 | 0.76 |
| 12 | 305.5 | 28.8 | ~870 | ~35% | 29.2 | 0.57 |
| 16 | out of memory | | | | 30.7 | |

~1,400-token prompts, box 63206145 ($0.49/h):

| Caches | N | Box tok/s | Peak GB | $/M out |
|---|---|---|---|---|
| bf16 | 12 | 312.8 | 28.2 | 0.435 |
| `MEMDOORLLM_KV=q8_0` | 12 | 276.6 | 28.6 | 0.492 |
| `MEMDOORLLM_KV=q8_0` | 16, 20, 24 | out of memory (finding 37) | 29.4 | |

~16,000-token prompts, box 63176518 ($0.63/h):

| Caches | N | Box tok/s | Ceiling | Peak GB | $/M out |
|---|---|---|---|---|---|
| bf16 | 1 | 48.0 | 92 | 24.7 | 3.65 |
| bf16 | 2 | 67.9 | 169 | 26.3 | 2.58 |
| bf16 | 4 | out of memory ("no room on the device for a key and value pool") | 287 | | |
| `MEMDOORLLM_KV=q8_0` | 2 | 66.4 | 169 | | 2.64 |
| `MEMDOORLLM_KV=q8_0` | 4 | 81.2 | 287 | | 2.16 |
| `MEMDOORLLM_KV=q8_0` | 8 | out of memory | 452 | | |

OpenRouter's cheapest host, StreamLake, lists $1.05/M out. Short prompts beat it from 4 streams; 16k prompts do not.


## More streams on a 32 GB card (Qwen3.8-27B 4-bit, RTX 5090, 2026-11-30)

`MEMDOORLLM_MOVE_ROWS=1` (#95), opt-in. Box 63311860 ($0.63/h billed). 1,135-token prompts (13,619 tokens for 12), 1,024 tokens out, the model's own sampling, one short request after the start.

| Flag | N | Box tok/s | Tokens out | Peak GB | $/M out |
|---|---|---|---|---|---|
| off | 12 | 309.9 | 12,262 of 12,288 | 28.2 | 0.565 |
| on | 12 | 302.5 | 12,260 of 12,288 | 28.1 | 0.579 |
| on | 16 | 333.1 | 16,358 of 16,384 | 29.7 | 0.525 |
| on | 20 | 346.4 | 20,439 of 20,480 | 31.5 | 0.505 |

Off, 16 streams run out of memory (finding 37). Every reply above ends at its token limit.

| Event | Off | `MEMDOORLLM_MOVE_ROWS=1` |
|---|---|---|
| Another slot is prefilled, or the batch changes | the recorded step ends; every row is taken back to buffers of its own | the recorded step ends; the rows stay in the stacks and pools |
| A reply ends | every row is taken back | its row alone is taken back |
| The next step | stacks every row again, inside the step | stacks and pools the rows from the old stacks and pools, 256 MiB of rows a flush, before the step; frees the old ones |
| The first step of a new batch | plain, new states beside the old | plain, new states written over the stacks |
| The step after | recorded on a copy of the stacks | recorded on the stacks themselves |

Engine time by phase, the same runs (`MEMDOORLLM_BATCH_STATS=1`, the windows after the first):

| Flag | N | Settle | Plain step | Recorded step | Replayed step |
|---|---|---|---|---|---|
| off | 12 | 23 ms | 90 ms | 60 ms | 31 ms |
| on | 12 | 0 ms | 227 ms | 54 ms | 31 ms |
| on | 16 | 0 ms | 250 ms | 65 ms | 35 ms |
| on | 20 | 0 ms | 275 ms | 75 ms | 40 ms |

## Against vLLM on the same host (Qwen3.8-27B 4-bit, RTX 5090, 2026-11-30 to 2026-12-01)

The same sweep on both servers, on the same box: N requests at once, 1,100-word prompts (~1,120 tokens), 1,024 tokens out, temperature 1.0. vLLM 0.34.0 serves `cyankiwi/Qwen3.8-27B-AWQ-INT4` (Marlin W4A16), `--max-model-len 4096 --gpu-memory-utilization 0.92`. Host 61150352 (California) unless noted; runs r9–r26b (kits in the PR of each change).

| memdoorllm | Streams | memdoorllm tok/s | vLLM tok/s | memdoorllm / vLLM |
|---|---|---|---|---|
| main with `MEMDOORLLM_MOVE_ROWS=1`, box 63319744 (Indiana) | 20 | 343.4 | 844.2 | 41% |
| + `GDN_INPLACE`, `FUSE_PROJ`, `GQA_ROWS`, `PARALLEL_SAMPLE` (r9) | 20 | 456.8 | 774.9 | 59% |
| + `PREFILL_ALL=6`, `FEWER_COPIES` (r13) | 20 | 557.0 | 771.9 | 72% |
| the same (r13) | 12 | 450.5 | 601.3 | 75% |
| + `HOST_MARKS` (r20) | 24 | 582.2 | (772 at 20) | |
| + layout 6 of the delta net, branch `chunked-gdn` (r26b) | 24 | 595.1 | (772 at 20) | |
| main 41b52ef (#121, #122, #124), another host (r47) | 20 | 579.2 (582.8, 575.5) | (771.9 at 20, r13) | ~75% |
| + `MEMDOORLLM_GGML_TOPK=84` (#125), the same host (r47) | 20 | 588.6 (590.2, 587.0) | (771.9 at 20, r13) | ~76% |
| + `MEMDOORLLM_GGML_CONV_UPDATE=1`, another host (r48; 594.3 without it there) | 20 | 609.7 (612.0, 607.3) | (771.9 at 20, r13) | ~79% |

| main bb2099d, no flag set (#131), both servers on host 192.234.50.233, alternating (r50) | 20 | 559.4 (559.1, 559.6) | 750.1 (750.2, 749.9) | 75% |
| main 88f3782 (#142–#147), no flag set, the same host as the row above, alternating (r61) | 20 | 658.5 (661.3, 655.6) | 798.6 (800.3, 796.9) | 82% |
| the same (r61) | 6 | 296.7 | 380.5 | 78% |
| main with #155–#159 (the prompt's kernels and host time), no flag set, the same machine as r61, another day; vLLM not run again (r79) | 20 | 654.6 (645.1 without `MEMDOORLLM_GGML_EMBED_ROWS`) | (798.6, r61) | ~82% |

The three rows before the last three are on another host than vLLM's (principle 2.11): their share is an estimate. The last three rows are both servers on one host, one day; the last two after #142–#147.

Requests arriving one at a time: 20 requests, one every 1.5 s, ~1,100-token prompts, 512 tokens out (`stagger.py`).

| memdoorllm | memdoorllm tok/s | First token p50 | Longest gap of a stream | vLLM, the same host as the first row (r33) |
|---|---|---|---|---|
| branch e2d527d (r33) | 202.7 | 1.13 s | 1.30 s | 286.7 tok/s, 0.32 s, 0.15 s |
| main 8b3a165, another host (r40) | 227.4 | 0.87 s | 1.24 s | |
| + a sweep's flush without the collector (#121, r40) | 240.7 | 0.77 s | 0.87 s | |
| main 41b52ef (#121, #122, #124's copy-free paths) + `MEMDOORLLM_GGML_TOPK=84`, another host (r47) | 255.6 | 0.63 s | 0.60 s | |
| + `MEMDOORLLM_GGML_CONV_UPDATE=1`, another host (r48) | 257.7 | 0.62 s | 0.59 s | |
| main bb2099d, no flag set, the same host as vLLM, alternating (r50) | 248.4 (249.3, 247.4) | 0.67 s | 0.66–0.76 s | 284.3 tok/s (284.3, 284.2), 0.37 s, 0.18 s |
| main 88f3782 (#142–#147), no flag set, the same host as vLLM, alternating (r61) | 262.7 (262.5, 262.8) | 0.55–0.57 s | 0.54 s | 285.8 tok/s (285.9, 285.7), 0.34 s, 0.17 s |
| the same, 12 requests (r61) | 228.9 | 0.51 s | 0.49 s | 258.2 tok/s, 0.34 s, 0.17 s |
| main with #155–#159, no flag set, the same machine as r61, another day (r79) | 262.0 / 260.3 | 0.53–0.54 s | 0.51–0.52 s | (285.8 tok/s, r61): ~91% |

| Measure | memdoorllm | vLLM |
|---|---|---|
| Prefill kernels, by kernel name | 365.8 ms (finding 51) | 265.4 ms |
| Steady decode, 20 rows | 24.1–24.3 ms a step with `MEMDOORLLM_GGML_TOPK=84` (r47); 25.5 before | about 20 ms (derived from its run) |
| One prefill after a warm-up | 434–473 ms, ~1,100 tokens (r47); 410 ms, 1,118 tokens (r21, another host); 373.1 ms, 1,113 tokens, alone on the host (r69); 340–341 ms, 1,118 tokens, with #155–#159 (r79) | 324 ms, 1,170 tokens (r13); 314.8 ms, 1,165 tokens, alone on the host (r69) |
| Slowest first token, 20 streams | 9.2–9.4 s (r47); 10.1 s before | 6.4 s |
| Memory, 20 streams | 27.5 GB peak with `HOST_MARKS` | `--gpu-memory-utilization 0.92` |

What each flag did is in #113 and findings 42–54.

#155–#159 took one prompt from 373 to 341 ms (findings 97–102); each gained 0.3–3% in a burst of 20 against itself on one host, and the loads on the machine of r61 are where r61 left them: 654.6 against 658.5 tok/s in a burst, 262.0 / 260.3 against 262.7 staggered (r79). The instances on that machine differ in CPU from run to run (EPYC 9474F, 9655, 9755), so loads compare within a run, not across runs. At 20 streams a run is mostly decode steps: the gap to vLLM is the step, 24.1–24.3 ms against about 20.

## Findings

| # | Finding | Evidence | Where |
|---|---|---|---|
| 1 | Before #75, Inkling was served one request at a time whatever `MEMDOORLLM_PARALLEL` said | time to first token grew by ~13 s per request; 79 tok/s at 1, 4, 8, 16 | #75 |
| 2 | Batching with per-conversation nodes and no recording is slower than one stream | GPU 26% busy; ~92 ms a step at 4 streams against ~14 ms for one replayed stream; nodes 6,409 at 4, 36,886 at 32 | #75 → #83 |
| 3 | Pooled rows and a recorded step make batching pay | 196 tok/s at 8 against 48; nodes ~2,990 at any B; host time a replayed step 0.07–0.54 ms (CPU) | #83 |
| 4 | Memory a stream is 3.4× the formula | 716 MiB a stream ((30,718 − 24,990) ÷ 8) against 0.22 GB; 12 streams do not fit 32 GB | open |
| 5 | memdoorllm idle holds ~9 GB beyond the weights | 24,990 MiB used with 17.31 GB of weights | open |
| 6 | Q8_0 keys free memory and slow the step | 12 streams fit; 162 against 196 tok/s at 8 | #77 |
| 7 | On a GPU, `MEMDOORLLM_KV=q8_0` makes the keys alone Q8_0 unless flash attention is on | values transposed f16 without flash attention: −23% a token, not −47% | #77, #79 |
| 8 | Inkling's values stay f16 under Q8_0 with or without flash attention | `AppendValuesT` keeps them transposed for RelAttend | open |
| 9 | One stream reaches 18–25% of its ceiling | 82 against 431 (RTX 5090), 45.7 against 184 (RTX A6000) | open |
| 10 | `MEMDOORLLM_GGML_REL_F32=1` with a replayed pooled step drifts from the step alone | 2.8% of the largest logit over 6 steps (M4 CPU test) | #83 comment |
| 11 | A model sampled with another model's settings loops | Inkling at temperature 0.2 repeated itself to the 65,536 cap: 31 min of box time a call | `serve/sampling.go` |
| 12 | Inkling's 4 layers of 8-bit float experts are f16 on ggml, twice their bytes | `mxfp8 experts` 7,776 MiB against 3,888 in the file (RTX 5090 alloc log); ggml has no 8-bit float type, f16 holds every value exactly; Q8_0 takes 4,131 MiB and is off by 0.54–0.59% of the weights' norm on 4 real experts | `MEMDOORLLM_GGML_MXFP8=q8_0`, opt-in until measured on a GPU |
| 13 | A repacked stack of experts kept its scales beside the repack | 1,336 MiB of the 5090's idle memory (20 × 60.75 + 4 × 30.4 MiB of U8 scales) | scales and zero points freed with the words |
| 14 | 640 MiB of arenas were made at start and never used | no flush has placed a batch in one since a4fa082 | arenas removed |
| 15 | Freed survivor buffers were kept up to 1 GiB, in sizes that never came back | 46–54% of what 4 to 32 conversations of the tiny model held (`TestGGMLMeasureMemory`) | freed after 64 graphs not taken |
| 16 | A pooled sliding visit held its rows' whole history and the pool's spare | `pool f16 [8 8 2304 128]` for a window of 1,024 on the 5090; pools of 8 rows of the tiny model 10.5 MiB | a ring of the window's slots: 3.3 MiB |
| 17 | Rows taken back from a pool got half their length again of room | an ended conversation's caches `[1 8 3264 128]` for 2,176 tokens on the 5090 | the rows' tokens and no more: 6.1 → 1.1 MiB for 8 ended conversations of the tiny model |
| 18 | A trim kept a mark with fewer keys than its window | the next prompt from the end-of-prompt mark: logits off a fresh session's by 80% of the largest (tiny model, main) | the latest mark keeps a copy of its window (`TestGGMLATrimKeepsTheNextTurnsMark`) |
| 19 | A prompt's last pass keeps its convolutions' whole inputs until its first decode step | 4 windows of [n, channels] f32 a visit: about 1.5 GB at 1,169 tokens of Inkling 2 Mini (from the code, not measured); 1.6 MiB a conversation of the tiny model, the larger part of what is held at a batch's 20th step | open |
| 20 | The routed experts' matmuls read at the card's bandwidth | at 32 rows the NVFP4 `mul_mat_q` read 22 GB in 15.1 ms (1,457 GB/s); at 8 rows `mul_mat_vec_q_moe` took 4.75 ms, under uniform routing's 7.6 | not the per-stream cost |
| 21 | A batched step's cost per stream is small kernels and the host | 8 to 32 rows: +29 ms of kernels, 13.7 of them the experts touched (u(B)), 3.4 the windows' concat, 3.6 the taps' sum, 3.2 attention, 2.4 f32 dots of 8; +14 ms on the host: each row's argmax in turn, a 25.7 MB logits slice made each step | `MEMDOORLLM_GGML_FLATCONV`, `MEMDOORLLM_PARALLEL_SAMPLE`: 69.6 → 52.4 ms at 32 |
| 22 | ggml-cuda (b8640) gives up CUDA graphs for a `MUL_MAT_ID` of more than 8 tokens, or of f16 experts | `ggml_cuda_graph_check_compability`; at 8 rows with Q8_0 experts a replayed step took 20.7 ms of graph call with graphs, 20.1 with `GGML_CUDA_DISABLE_GRAPHS=1` | open: past 8 rows the step's 11,684 nodes launch one by one; the device was busy so far |
| 23 | The server samples a step's rows in turn | 107 ms a step at 32 rows against 70 decoding greedy in the test | `MEMDOORLLM_PARALLEL_SAMPLE=1`: 62 ms |
| 24 | Each reply that joins or ends takes every row back from the pools and records the step again | 32 requests: 22 s of `settle` and 18 s of recording in a 126 s sweep, ~0.5 s a change | open (1c) |
| 25 | Prefilling every waiting request before the next step runs out of memory past 8 | 8 requests: 34.0 s, 239 tok/s against 225; 16 and 32: out of memory, each prefill holding its last pass's convolution inputs until its first step (finding 19) | dropped until 1d |
| 26 | ggml-cuda's `SET` writes an input of [1, C, B] wrong | its copy takes a source with ne0 = 1 for a transpose; the flat shift's first form gave other values than the concat on the GPU, the same on the CPU | the shift is a concat with the channels innermost |
| 27 | Prompts of different lengths begun one after another, then joined, failed with a CUDA misaligned address in a `CONT` of a prefill | the measuring test with `Begin`, lengths 1,400 + (37 j mod 101); not seen in the server's sweeps, whose prompts differ in length too | open; the test runs equal lengths (`MEMDOORLLM_MEASURE_SPREAD=1`) |
| 28 | Logits read into page-locked memory did not shorten the step | 53.1 against 52.4 ms at 32 rows | dropped |
| 29 | On fixed rows a full visit's ring of the longest row and the spare fills mid-reply | 1,400-token prompts and 1,024 out against a ring of ~2,048: every row's pool made again, the old ones held | the ring holds every row's reply to its end (`qwen.LengthHinter`: prompt + `max_tokens`) |
| 30 | A conversation keeps its sliding layers' window at its latest mark on the device | 40 visits × 1,023 keys and values, 160 MiB a conversation: the "survivors" of `MEMDOORLLM_GGML_MEMLOG=1` grew 164.8 MiB with each reply that joined, 5.2 GB at 32; a stream holds ~390 MiB, not the formula's 228 | `MEMDOORLLM_INKLING_HOST_MARKS=1`: kept in host memory, made again on the device when a turn returns there; survivors flat at ~290 MiB |
| 31 | A row taken back on fixed rows is its caches twice | the pool keeps every row: 32 replies ending together asked ~230 MiB each and one batch of 232 MiB found no room | a row is given back when the device holds it and 1 GiB more (`engine.DeviceMemory`), else dropped: its next prompt is read from its start |
| 32 | Some vast images list CUDA's compat `libcuda` in ld.so.conf | on a GeForce card `ggml_cuda_init` failed ("forward compatibility was attempted on non supported HW") and memdoorllm served on the CPU: GPU 1 MiB, 640% CPU | hyperscalr#21 drops the entry when the driver's CUDA major is the toolkit's; check `found 1 CUDA devices` before measuring |
| 33 | Prefill and decode are what is left at 32 fixed rows | 93 s: 65 s of replayed steps (54 ms of graph, 11 ms between steps), 21 s of prefill one prompt at a time | open (1f, 3) |
| 34 | `mul_mat_vec_f` gives each output element a warp, whatever the dot's length | DepthMix and WeightedSum (dots of ~8) were 886 ms of 3,718 ms of prefill kernels | `MEMDOORLLM_GGML_SHORTDOTS=1` (#91): products and adds; prefill −21%, 40 streams +10% |
| 35 | A streamed Inkling reply was decoded whole at every token | `chat.InklingReply` read the reply so far at each token (from the code) | #92: the tail since the last header only (`inklingTail`), 446.7 → 462.5 tok/s at 40 |
| 36 | Every expert on every row, to keep ggml-cuda's CUDA graphs past 8 rows, is slower | the step became one graph, 418.9 → 305.1 tok/s at 32 | dropped; AGENTS.md "ggml-cuda (b8640) facts" |
| 37 | The 27B runs out of memory at 16 streams of 1,135-token prompts on a 32 GB card, on activation leaves, not the pool | `no room on the device for a leaf of [256 5120]`, 2–5 MiB `cudaMalloc` failures, sampled peak 29.4 GB; bf16 and `MEMDOORLLM_KV=q8_0` alike | `MEMDOORLLM_MOVE_ROWS=1` (#95): 16 and 20 streams fit (findings 40, 41) |
| 38 | The first forward after a start takes ~26 s and ~30 GB | the MLX 4-bit weights are repacked to Q4_1 on first use: 938 flushes, 0.09 s of them on the GPU; a sweep without a warm-up read 25 tok/s at N=1 | open: repack at load |
| 39 | On the 27B, `MEMDOORLLM_KV=q8_0` makes the keys alone Q8_0 and copies them to f32 each step | `CPY<VIEW q8_0>f32 256x1143x4` in the step; 12 streams 312.8 → 276.6 tok/s; 16k prompts: 4 streams fit instead of 2 | finding 7 on another model |
| 40 | Taking a batch's rows back held each row three times | 14 rows of the 27B: one flush of 1,792 results, all held (3,094.7 MiB), beside the stacks and the buffers each row was then copied to | `MEMDOORLLM_MOVE_ROWS=1`: a row is copied straight into its own buffer at the flush; the batch holds none |
| 41 | Stacking the rows again held each twice, beside the step's new states | the plain step at 15 rows needed 2,395 MiB of graph, 1,561 MiB of pools and 48 × 45 MiB of new states while the rows' own copies were held | `MEMDOORLLM_MOVE_ROWS=1`: rows stay stacked across a change; the new states are written over the stacks |
| 42 | vLLM 0.34.0 on the same box ran the 27B 2.1–2.5× memdoorllm | box 63319744: 12 streams 637.5 against 300.0 tok/s, 20 streams 844.2 against 343.4 (cyankiwi AWQ-INT4, Marlin W4A16) | the section "Against vLLM on the same host" |
| 43 | memdoorllm's steady decode was already vLLM's rate; the ramp was the gap | 20 rows replayed: 25.5 ms a step, 784 tok/s, against vLLM's whole run 775 (r9) | prefill and joins (findings 44, 45, 51) |
| 44 | Starting up to 6 waiting requests a round raised 20 streams 17% | 447.5 → 522.5 tok/s, last first token 14.1 → 11.0 s (r11); all 20 at once ran out of memory: the 20th prefill beside 19 replies needed 4.2 GB (r10) | `MEMDOORLLM_PREFILL_ALL=N` (#113) |
| 45 | Starting every waiting request at once is worth little | 571.9 against 556 tok/s, first token 9.7 against 10.1 s (r16); the slowest first token is at least N × one prefill: 20 × 0.41 s = 8.2 s; vLLM's 6.4 s is its 0.32 s prefill | prefill speed is the lever, not the order |
| 46 | A 27B conversation holds its recurrent state twice on the device | each prompt added 299.2 MiB of survivors at 4, 12 and 20 streams: 2 × 149.6 MiB (48 layers × 48 heads × 128 × 128 f32, conv 5.6 MiB); the second copy is the prompt's mark (`qwen/session.go` `mark`) (r17) | `MEMDOORLLM_HOST_MARKS=1` (#113): 20-stream peak 31.7 → 27.5 GB, 24 streams fit (582.2 tok/s), −2.6% tok/s at 20 (r20) |
| 47 | ggml-cuda's pool of temporaries grows under load and is not given back | memory outside memdoorllm's buffers 1.1 GB idle, 2.5–4.1 GB at 20 streams (r17) | open |
| 48 | At 31 of 32 GB, a reclaim before failing a flush finds little | 0–1 GB after a collection, the finalizers and the freed-buffer pool (8823a2b, r16): the memory was live | the retry stays; it cut the failed-flush lines a 20-stream run from 6–23 to 1–2 |
| 49 | A graph allocator whose reserve failed cannot lay a graph out again | SIGSEGV in `ggml_gallocr_alloc_graph` on the retry (r19) | ffba416 (#113): a new allocator; the engine's panic is recovered and memdoorllm keeps running (r21) |
| 50 | A long first request without a warm-up runs the 27B out of memory | the weights' repack (finding 38) and a 2,048-token prefill together: 15.7 → 32 GB (r18, r19); a short first request avoided it in every sweep | #103 |
| 51 | Prefill: the 4-bit matmul is within 4% of vLLM's; the rest is not | nsys, one ~1,150-token prompt, by kernel name: 4-bit matmul 254.6 ms (`mul_mat_q`, `mul_mat_vec_q`, input quantize, stream-k fix-ups) against 244.2 (Marlin); gated delta net 48.9 against 7.8 (FlashInfer's chunked kernels); copies 21.5 against 0; attention 13.9 (softmax 6.1, QK gemm 2.5, f16/f32 converts 5.3) against 2.4 (flash attention, cache write); the rest 26.9 against 11.1; all kernels 365.8 against 265.4; GPU busy 89% against 94% (r21, r18). #113's table counted vLLM's delta net and attention as matmul (their kernel names contain `cutlass`) | open: findings 52–54 |
| 52 | The copies left in a 27B prefill are ~10 a delta-net layer | 480 `cpy_scalar` f32, 17.3 ms (r21); on the 0.8B (CPU profile): `qwen.SplitLast`'s slices of a fused projection (a cut along the last axis of more than one token is not contiguous, so `Slice` copies it), the conv's concat, two reshapes | open: views instead of copies |
| 53 | ggml's gated delta net kernel is bound by its instruction count | a warp a state column, 128 rows over 32 lanes: two 5-step shuffle reductions a token; 1.25–1.4 ms a scan of 1,124 tokens × 48 heads. Shared-memory tiles, loads issued together and prefetched, 5 block shapes: the same bits, 1.09–1.45 ms (r22, r23, r25) | finding 54 |
| 54 | 4 lanes a column halves the 27B's delta net in prefill | 0.91–0.94 ms a scan; the delta net kernel in a prefill 47.5 → 25.8 ms, a prefill 424 → 404 ms; 24 streams 595.1 tok/s (branch `chunked-gdn` 1f9bccc, r26b). Other bits: 3 of 4 greedy replies part from the kernel's, after 4, 21 and 63 words. The op on unit q and k: within 3.6e-7 of the kernel's. The model's next tokens over 16 steps after 300–1,100-token prompts: the 0.8B mean KL 0.0056–0.0096 nats, top token 48 of 48; the 27B 0.0026–0.029 nats, top token 44 of 48, largest logit difference 1.6–3.5 (r27, ce59795) | findings 73, 74: no quality loss measured, opt-in (`MEMDOORLLM_GGML_GDN_TILES=6`) |
| 55 | ncu cannot read the GPU's counters on a vast host | `ERR_NVGPUCTRPERM` (r25) | nsys (no counters needed) and timed variants |
| 56 | hyperscalr resolves a branch through the GitHub API | seconds after a push it gave the previous head: r26 built 335aa57, not 1f9bccc | pin the commit (`--memdoorllm-ref <sha>`); read the manifest's memdoorllm line before the results |
| 57 | A host can fail memdoorllm's setup for reasons of its own | one RTX 5090 host reached neither go.dev nor proxy.golang.org; an RTX 3060 host's Pentium G5420 has no AVX and memdoorllm stops with SIGILL as ggml loads | replace the host; hyperscalr #25 installs a release without Go |
| 58 | A newer Go makes memdoorllm no faster | the same commit (015a3ab) with Go 1.25.0 and 1.26.0, RTX 5090: prefill 433 / 432 ms, 20 streams 549.6 / 554.8 tok/s, replayed step 24.7–25.3 ms both; `GODEBUG=gctrace=1`: 468 collections a sweep, 0% of the CPU (r29) | the bump is for fixes, not speed (#119) |
| 59 | A replayed 20-row decode step leaves the GPU idle ~4.3 ms; vLLM's leaves it ~0 | memdoorllm 25.3 ms wall, 21.0 ms of kernels; vLLM 19.4 ms wall, 19.6 ms of kernels. Kernels a step: matmul 15.2 against 13.7 (Marlin and a bf16 head), delta net 2.49 against 2.45, copies 1.5 against 0.1 (nsys, the same host, r30) | finding 60 |
| 60 | The idle is the host's calls and its Go work between steps | a replayed step: 54 reads of embedding rows (`dequantRows`: words, scales, biases a token, dequantized on the host), 23 int32 writes, 2 float writes, one 19.4 MB read of every row's logits (`MEMDOORLLM_GGML_HOSTLOG=1`, r31); nsys put ~1.4 ms of the step in these copies (r30) | open: the Go work measured next (`MEMDOORLLM_PPROF`) |
| 61 | A burst's wall time is the last first token plus its steps | 20 streams of 1,024 tokens: vLLM 6.4 s + 1,024 × 19.4 ms = 26.3 s against 26.4 measured; memdoorllm 10.3 s + 1,024 × 25.3 ms = 36.2 s against 36.4 (r30, r31) | prompt chunks mixed into decode steps would not shorten a burst; prefill speed and the step do. Staggered arrivals measured apart (r33) |
| 62 | Every current Go refuses the tokenizer archive | Go 1.26.11 and 1.27.4: `disallowed LTO section ".llvmbc"` (Linux), `__LLVM,__bitcode` (macOS) in daulet/tokenizers' prebuilt v1.27.0; rebuilt with `-Cembed-bitcode=no` it kept 270 of 646 objects' bitcode | #119: the build script strips the sections; README.md's 7,240 token ids the same |
| 63 | A strided concat costs about what the strided copy it replaced did | the conv's join read in place: `cpy_scalar` 17.6 → 8.3 ms a prompt, `concat_f32_non_cont` 1.4 → 5.6 ms (r28) | the conv tail kept in the layout the conv reads, no join |
| 64 | Attention now makes most of the 27B's prompt copies | `MEMDOORLLM_GGML_COPYLOG=1`, 6 prompts of 1,118 tokens with the delta net's paths in place: 38.2 GB, the conv's join 12.7 GB (33%), attention's q/k/v cut, transposes, rope, slices and SDPA 24.5 GB (64%) (r29) | open: attention's layouts |
| 65 | Staggered arrivals stop every stream for about a second each | 20 requests one every 1.5 s, 1,100-token prompts, 512 tokens out: memdoorllm 202.7 against vLLM 286.7 tok/s; first token p50 1.13 against 0.32 s; each stream's longest gap 1.30 against 0.15 s. A join was its prefill (~0.56 s) and a plain step (0.45–0.61 s at 8–20 rows) (r33, branch e2d527d) | findings 66–68 |
| 66 | Fixed rows at 20 slots do not fit the 27B on a 32 GB card | `MEMDOORLLM_FIXED_ROWS=1`, staggered: longest gap 1.43 → 0.53 s, first token p50 1.18 → 0.67 s, but `cudaMalloc` out of memory, peak 32.1 GB, the replayed step 17–30 → 42–44 ms; a 20-stream burst: 354.8 tok/s and 20 engine failures (r35, branch cc865bc) | opt-in stays; not for 20 slots of the 27B |
| 67 | A join's plain step was forced collections | `MEMDOORLLM_GGML_TIMING=1`: a join made 33–48 flushes (qwen35 `joinAhead` stacks every row of every layer again); each over `MEMDOORLLM_GGML_REUSE_ABOVE` (64 MiB) ran `runtime.GC()` in its build: median build 6.98 ms over the threshold, 0.02 ms under, 1,467 collections in a 53 s run. The joins' builds: 100 ms at 5 rows, 345 at 12, 547 at 18; their GPU compute 12–33 ms (r36, branch cc865bc) | finding 68 |
| 68 | A sweep's flush needs no collection | `Sweep` frees every result not pinned right after its flush, so those are temporaries. Main against this change on one host: staggered 227.4 → 240.7 tok/s, first token p50 0.87 → 0.77 s, longest gap 1.24 → 0.87 s; burst 500.2 → 514.8 tok/s; peak 27.4 → 26.8 GB staggered, 27.5 → 27.8 burst. The test: 199 of 200 results held and 200 MiB before, 0 and 1 MiB after, the same values (r40) | #121 |
| 69 | The pool of freed buffers is ~1 GB at the 27B's peak | `survivor buffers kept` 0.6–0.9 GB at the peak; capped at 0 (a throwaway build): peak −0.8 GB staggered, −1.0 GB burst; staggered 240.8 against 240.7 tok/s, burst 506.5 against 514.8 (one run each) (r40) | open: a memory lever where the card is tight |
| 70 | A baseline from another run is not a baseline | r37's default (branch cc865bc, one host) did 200.0 tok/s staggered; the change looked +17% against it (r38, another host). Against main on its own host: +5.9% (r40). r39's seven arms all measured main: its servers were stopped by name (`memdoorllm serve`) and the binaries were `memdoorllm-main` and `memdoorllm-fix` | principles 2.11, 2.12 |
| 71 | A new conversation began from zero states copied from the host | 48 zero states of 3 MiB a 27B prompt, made in Go and copied to the GPU, ~0.9 ms each (`MEMDOORLLM_GGML_HOSTLOG=1`, r36). Made on the device (`engine.Zeros`, a memset): a prompt of 1,100 tokens 553.5–577.5 → 494.0–524.0 ms, in each of the three arms that had it against the three of main (r41) | #122 |
| 72 | Stacking rows by pairs instead of one after another gains nothing measured | ~90 row copies a layer at 20 rows instead of ~210; staggered 242.2 against main's 241.9–244.4 tok/s, the plain step after a join 141–149 against 128–155 ms (r41) | dropped |
| 73 | Layout 6 is no worse than any other summation order of the delta net | the 27B, next-token KL over 16 steps after 300, 700, 1,100-token prompts: layouts 0 and 6 0.0039, 0.013, 0.0032 nats; 0 and 7 0.0033, 0.0076, 0.0031; 6 and 7 0.0037, 0.015, 0.059; top token the same at 13–16 of 16. Perplexity of 16 windows of 256 tokens after 1,024 (memdoorllm's README, docs, sources): 5.1431 (0), 5.1540 (6), 5.1615 (7); differences a token +0.0021 ± 0.0018 (6), +0.0036 ± 0.0020 (7) (r42) | a loss above ~0.35% of perplexity is excluded; both other orders came out a little above the kernel's |
| 74 | Layout 6 reads a prompt 30–40 ms faster; the copy-free paths read it no faster | one host, main against this change (r43): a 1,100-token prompt 557.5 / 561.0 ms (main) → 527.5 (layout 6) staggered, 556.5 → 516.5 burst; the copy-free paths with the kernel as it was 556.0. Staggered 243.7 / 242.3 tok/s (main), 243.3 (layout 6), 244.3 (copy-free); burst 517.1 → 523.5. Peak memory 26.8 (main), 27.3, 27.6 staggered; 27.8 → 25.8 burst | the copies the paths remove are not where the time is (finding 51) |
| 75 | A replayed step that reads 84 candidates a row is 0.7 ms shorter | one host, main against `MEMDOORLLM_GGML_TOPK=84` (r47): a 20-row step 24.71 / 25.17 → 24.13 / 24.28 ms, burst 582.8 / 575.5 → 590.2 / 587.0 tok/s, staggered 255.0 → 255.6. The 20 rows' logits were 19.4 MB a step (0.93 ms, finding 60). ggml-cuda's TOP_K sorts each row: 1.26–1.49 ms for 20 rows of 248,320; a radix select a row, 0.16–0.24 ms, the same indices with and without ties. Sampled replies the same with candidates on and off (r47, r34b) | #125 |
| 76 | Recording the step at a join, not a plain step first, gains nothing measured | `MEMDOORLLM_RECORD_AT_JOIN=1` (a throwaway build): the work after a join 71–99 ms plain + 28–32 recorded → 57–96 ms recorded; staggered 254.3 / 253.8 → 254.4 / 255.8 tok/s, burst 568.1 → 562.0 (r45). A join's step is the host building a forward of ~4,000 ops either way; a timed run put 50–80 ms of the plain step outside any flush (r44) | dropped |
| 77 | A prompt is GPU-bound; decode replay is most of the engine's time | Go CPU profile, 30 s of staggered arrivals on main (r46): replayed steps 16.8 s, prompts 7.5 s (~375 ms each: the prompt's graph 6.4 s, its mark copied to host 0.75 s, Go recording its ops ~0.5 s), joins 1.6 s (`joinAhead`, mostly sweeping freed buffers), host sampling 1.0 s, the collector 4.2 s on other threads. Batch stats put a prompt at 455–577 ms against 340 ms of graph compute (r44); a CPU profile does not see a thread asleep in a device wait, so the rest is not attributed | principle 2.13; the gap wants a GPU timeline (nsys) |
| 78 | A decode step's conv in one kernel a layer is 0.95 ms shorter, the same bits | `MEMDOORLLM_GGML_CONV_UPDATE=1` (patch `conv-update.py`), one binary, the switch alternating on one host (r48): a 20-row step 23.85 / 24.20 → 22.97 / 23.17 ms, burst 599.7 / 588.8 → 612.0 / 607.3 tok/s, staggered 255.4 → 257.7 (step 19.71 → 19.02 ms). The op against the joined conv: the same bits, with rows in slots 0..3 and in permuted slots, the other slots untouched; 8 batched steps (plain, recorded, 6 replayed) the same logits and tails with and without it | #130 |
| 79 | With no flag set memdoorllm now runs what the flags ran | the measured fast paths on by default for the Qwen3.5 family on CUDA (`defaults.go`); one host (r49): 20 streams 630.5 / 618.8 tok/s with no flag set, 623.9 / 617.1 with every flag set by hand; a 20-row step 22.70 / 23.13 against 22.95 / 23.15 ms; staggered 258.3 against 258.6 tok/s. `MEMDOORLLM_GGML_TOPK=0 MEMDOORLLM_GGML_CONV_UPDATE=0` set: 583.9 tok/s, the step 24.97 ms. 12 streams: 468.3 tok/s with no flag set (rows not kept stacked there), 314.6 with every fast path off, what `memdoorllm serve` did before | #131 |
| 80 | On one host memdoorllm main is 75% of vLLM at 20 streams and 87% with staggered arrivals | r50, both servers alternating on one RTX 5090: burst 559.1 / 559.6 against 750.2 / 749.9 tok/s; staggered 249.3 / 247.4 against 284.3 / 284.2; first token p50 0.67 against 0.37 s; a stream's longest gap 0.66–0.76 against 0.18 s; a 20-row step 24.8 against ~20.1 ms, a prompt 480 against ~335 ms. Of the burst's 9.2 s, ~4.8 s is the step and ~3.6 s the prompts. The 79–81% quoted from r48 and r49 compared hosts: the same memdoorllm did 559, 625 and 667 tok/s on three RTX 5090 hosts (r50, r49, r51). `pip install vllm` gave 0.34.0; ReplaySSM is not in it and is off by default in vLLM's source | principle 2.11; the README's comparison |
| 81 | A held row's blend was fixed rows' cost on the 27B | fixed against moving rows at 12 slots (r50): a replayed step 28.2 against 18.1 ms, 4,664 against 3,560 nodes: 192 multiplies and 96 adds over the states (old·off + new·on a layer), and the copies of a scan that cannot write in place. A burst of 12 ran out of memory in its first step (22.9 GB of results). Held by its gates instead (decay 1, write 0, the scan in place, the conv update skipping the row): the step 29.2 → 20.0 ms at 12 slots and 41.6 → 23.6 at 20, staggered 192.6 → 226.2 and 202.4 → 248.2 tok/s, peak 25.1 → 23.1 and 26.8 → 23.5 GB, the burst of 12 runs (489.3 tok/s) (r51). Moving rows still do more: 235.7 and 268.9 tok/s, because a fixed-row step computes idle slots. A burst of 20 on fixed rows still runs out of memory when rows fill their pool | `MEMDOORLLM_HOLD_BY_GATE=1`, opt-in; open: a step over the rows in use, by index (#133) |
| 82 | Fixed rows over the slots in use are 2% above moving rows with staggered arrivals, 2% below in a burst | r54, one host: 20 requests one every 1.5 s 262.7 against 257.5 tok/s (3 and 2 runs), the longest gap 0.48 against 0.57 s, first token p50 0.54 against 0.61 s, peak 23.9 against 26.5 GB; 12 requests 226.8 against 221.3; a burst of 12 468.0 against 477.2; a burst of 20 on fixed rows still runs out of memory. Without the move of the last reply to a free slot the first slots stayed busy-and-idle: replies end in the order they came (r52: 250.4–251.6 against 253.4–253.7, a step 20.9 against 19.0 ms). On a host at load 106–127 a row write a flush made a join 65–164 ms and a move 120–274 ms (r53) | `MEMDOORLLM_ROW_PREFIX=N`, opt-in |
| 83 | With staggered arrivals the wall is the last arrival plus its reply: the step at few rows decides it, not the joins | 20 requests 1.5 s apart: the last is sent at 28.5 s; vLLM ends at 36.1 s (first token 0.37 s, then 14.1 ms a token), memdoorllm at 38.8–39.8 s (0.54–0.61 s, then ~19–20 ms a token). A step's time by rows: memdoorllm ~14.9 ms at 1 (67 tok/s), 19.7 at 12, 23.6 at 20; vLLM ~14.1 at ~7, ~20.1 at 20: the same ~0.45 ms a row, a floor ~3.5 ms higher. The 27B's 16.05 GB of weights read at 1,456 GB/s are 11 ms of it. A replayed step's graph call was 17.7 ms of its 19.5 (r54) | open: the step's fixed cost (findings 59, 60): the host's work between and inside steps |
| 84 | A decode step is ~2,200 kernels, most of them tiny, and hardly depends on the rows | nsys of steady decode, main's behaviour, one RTX 5090 (r56). 20 rows: a step 23.0 ms, kernels 20.8 ms, 2,230 a step, 1,876 of them under 5 µs (3.83 ms): `cpy_scalar` 384, `quantize_mmq` 257, stream-k fix-ups 257 (1.06 ms), `rms_norm` 257, add 176, mul 96, silu/softplus/sigmoid/scale ~256; the 4-bit matmul 12.9 ms, the delta net 2.40. 6 rows: a step 20.1 ms, kernels 18.0 ms, 2,165 a step, the matmul 13.3 ms. A graph launch is 1.5 ms of API time. vLLM on the same host: 14.9 ms a step at 6 rows (66.9 tok/s a stream against 48.6–49.1), ~20.1 at 20; ~650 kernels a step (r30) | finding 86; open: the matmul at few rows, 13.3 ms for 16 GB of weights |
| 85 | The host's calls between steps are not where the time is | a replayed 20-row step made ~85 device calls: three reads a token for its embedding row, a key-row input a row no node read. With the rows kept on the host and the unread inputs not written (branch `lean-step`, the same values): a step 22.98 / 23.22 → 22.83 / 23.03 ms, burst 622.1 / 614.6 → 623.0 / 617.5 tok/s, staggered 257.0 / 256.7 → 257.4 / 256.9; the time between graph calls 1.39 → 0.90 ms, the graph call 21.95 → 22.18 (r55) | not merged |
| 86 | A delta net layer's decode in two kernels around the scan is 0.5–0.6 ms a step shorter, the same bits | `MEMDOORLLM_GGML_GDN_FUSE=1` (patch `gdn-decode.py`): one kernel writes q and k normalized, scaled and repeated with the log decay and the write, one writes silu(z) · norm(y). A replayed step 3,560 → 2,792 nodes. One host, the switch alternating (r57): a 20-row step 22.73 / 23.00 / 23.05 → 22.23 / 22.46 / 22.49 ms, burst 632.2 / 622.8 / 621.2 → 640.3 / 633.9 / 632.0 tok/s; staggered 258.9 / 258.5 → 260.7 / 260.9 (a step 18.86 / 18.89 → 18.26 / 18.27 ms); 6 rows with moving rows 278.4 → 282.6. Eight batched steps (plain, recorded, six replayed): the same logits and states, bit for bit. ~770 kernels a step fewer for ~0.55 ms: ~0.7 µs each, not the ~5 µs of #130's | on by default on CUDA; principle 6.9 |
| 87 | Rows kept stacked win from 2 streams now that the conv update rides on them; the prompt marks' copy to host memory is not a prompt's lost time | one host, one run an arm (r58), no flag set against `MEMDOORLLM_MOVE_ROWS=1`, and with `MEMDOORLLM_HOST_MARKS=1` too. 12 streams: burst 480.8 → 497.6 → 498.3 tok/s, staggered 221.1 → 224.6 → 225.5, peak 27.7 → 28.7 → 23.2 GB (burst), 28.4 → 23.9 → 21.6 (staggered). 6 streams: burst 276.0 → 279.3 → 278.7, staggered 175.5 → 178.7 → 178.3. 2 streams: 134.3 → 138.1. Host marks: a prompt 390–397 → 413–423 ms at 6 and 12 streams staggered, 392.5 → 397.5–400 ms in a burst of 20; without them 20 streams peak at 32.1 GB with a failed allocation. Copying the marks off the engine's thread (branch `marks-later`): 633.9 against 640.4 / 636.3 tok/s, staggered 260.1 / 260.5 against 260.1 / 260.1, and a CUDA error in three runs of seven: a tensor read after it was freed | `MEMDOORLLM_MOVE_ROWS` on from 2 streams; the later copy dropped |
| 88 | A prompt's own graph is at vLLM's whole prompt; what memdoorllm adds is around it | a ~1,135-token prompt at 20 streams, 376–396 ms (`MEMDOORLLM_PREFILL_TRACE=1`, `MEMDOORLLM_GGML_TIMING=1`, r59): Go builds the graph in 12–15 ms; the graph computes in 304–312 ms (build 4, alloc 1); the marks' copy to host memory ~20–45 ms (the mark phase less the graph's compute, from 16 streams); the last token's own forward 3.7 ms to build and ~15 to compute; pins, sweeps and the logits read a few ms. vLLM's prompt ~310–335 ms (its slowest first token ÷ 20, r61, r50) | finding 89; open: the marks' copy, the graph's build |
| 89 | A prompt's last token left to the next step shortens the prompt 11–24 ms and the stall at an arrival 20 ms, for 0.2–0.9% more tok/s and a first token ~10 ms later | `MEMDOORLLM_BEGIN_LATE=1`, the switch alternating on one host (r60, r61): burst of 20 660.2 / 656.3 / 661.3 / 655.6 → 663.8 / 662.4 / 663.6 / 658.0 tok/s; 12 514.0 → 517.6; 6 293.9 / 296.7 → 295.7 / 297.6; staggered 263.8 / 263.7 / 262.5 / 262.8 → 263.8 / 263.9 / 263.0 / 263.3, a stream's longest gap 0.525–0.539 → 0.501–0.515 s, first token p50 0.551–0.565 → 0.556–0.577 s; a prompt 421–426 → 402–411 ms staggered, 388–392 → 375–380 in a burst | opt-in: the first token is not better |
| 90 | After #142–#147 memdoorllm is 82% of vLLM in a burst of 20 and 92% with staggered arrivals, on one host | r61, alternating: burst 661.3 / 655.6 against 800.3 / 796.9 tok/s; staggered 262.5 / 262.8 against 285.9 / 285.7; 6 streams 296.7 against 380.5 (78%); 12 staggered 228.9 against 258.2 (89%); first token p50 0.55–0.57 against 0.34 s; a stream's longest gap 0.54 against 0.17 s. The same host that morning: memdoorllm 559.1 / 559.6, vLLM 750.2 / 749.9 (r50): memdoorllm +18%, vLLM's own runs 6% apart | principle 2.11; the README's comparison |
| 91 | Four coding-agent conversations of ~19k tokens fit a 32 GB card once their prompt marks are in host memory | box 63718556, memdoorllm a02cb66, `MEMDOORLLM_PARALLEL=4`, a recorded coder trace replayed by `bench/agent_load.py` (median call 19,152 tokens in, 137 out), a fresh memdoorllm a row. 4 agents, 7 minutes: no flag 92 calls, 18 errors, 25.2 tok/s, peak 32.0 GB; `MEMDOORLLM_HOST_MARKS=1` 144 calls, 0 errors, 88.3 tok/s, 31.2 GB; `MEMDOORLLM_KV=q8_0` 66 calls, 0 errors, 50.8 tok/s, 30.8 GB. Host marks for 10 minutes: 232 calls, 0 errors, 76.6 tok/s, 30.9 GB, one failed allocation of 1.8 GB got back by a reclaim. The branch with no flag set, 10 minutes (box 63725528): 238 calls, 3 errors, 74.7 tok/s, 31.5 GB; one prefill batch of 1,815 results (1.8 GB) did not fit after a reclaim. 2 agents, 5 minutes: 62 calls, 73.9 tok/s, 29.1 GB without; 75 calls, 72.0 tok/s, 29.7 GB with. What held the device at 4 agents with no flag (`MEMDOORLLM_GGML_MEMLOG=1`): weights 15.3 GB, pools 4.2–7.9 (four rows of the longest conversation's room), survivors 2.4–2.8 (a session keeps up to 4 marks, 150 MiB each), a prefilling conversation's own caches 1.2–1.8, survivor buffers kept 0.9–1.0, 2.3 outside memdoorllm's buffers | `MEMDOORLLM_HOST_MARKS` on from 2 streams (#141); principle 3.12 |
| 92 | Fixed rows hold a burst of 20 and are 1–3% faster than moving rows in every load measured, at 3–6 GB more memory during the prompts | three faults fixed (r64–r66): a step read every logit instead of each row's candidates; the delta net's fused decode ran only with no row held; a pool a later, longer reply reached past ("session 0: 2080 tokens in a pool of 2080 (told 2159)") had every row of every layer taken back and stacked again, which 20 rows of the 27B had no memory for — the pool is now grown in place (`engine.PoolGrower`, one 70–120 ms growth a burst). Fixed rows over the slots in use against main, one host: burst of 20 663.5 / 655.8 / 662.9 / 658.2 against 649.9 / 641.6 / 648.2 / 642.1 tok/s, slowest first token 7.7–7.9 against 8.3–8.6 s; 12 510.3 / 509.7 against 502.3 / 500.7; 6 283.4 against 281.7; staggered 20 268.1 / 269.4 against 261.3, a stream's longest gap 0.44–0.46 against 0.55 s, first token 0.50–0.52 against 0.585 s (r65, r66). Peak in a burst of 20: 31,970 MiB against 25,832–27,350, reached while the prompts are read (memory every 250 ms: 23–32 GB a prompt for 8 s, then 25.5 GB), not at the growth (r66c): fixed rows hold every slot's stacks and pools from the first request, and a prompt's chunk is sized to half the free memory (`prefillChunkFor`). Prompts in chunks of 512: peak 28,758 MiB, tok/s 606.8 / 604.6 against 616.6 (main 603.3) on another host (r67) | `MEMDOORLLM_FIXED_ROWS=1` stays opt-in: the peak's margin |
| 93 | vLLM sizes a step's activations once, at start; memdoorllm sizes a prompt's chunk to the free memory of the moment | vLLM: `max_num_batched_tokens` (2,048 for the API server on a card under 70 GB), one dummy forward of that many tokens at start to measure the peak (`profile_run`), the rest × `gpu_memory_utilization` to the attention blocks and the recurrent-state pool, allocated once; each step spends the budget on the running requests' tokens first, then prompt chunks (`scheduler.py` `schedule`). memdoorllm: `prefillChunkFor` takes 256 to 2,048 tokens by half the free memory, so a prompt fills what the stacks leave | open: a token budget a step, measured at start, prompt chunks and decode tokens in one forward (#134) |
| 94 | A prompt's marks moved to host memory between the steps after it take 30–70 ms off a prompt and 20–40 ms off the first token with staggered arrivals | `MEMDOORLLM_HOST_MARKS_LATER=1`, off against on, one host each: staggered 20, first token p50 0.573 / 0.581 → 0.534 / 0.535 s, a stream's longest gap 0.532 / 0.535 → 0.493 / 0.495 s, a prompt 421–424 → 386 ms, 261.9 / 261.7 → 261.5 / 261.3 tok/s; staggered 12 0.534 → 0.513 s (r66); staggered 20 on another host 0.626 → 0.599 s, gap 0.658 → 0.574 s, a prompt 488 → 419 ms (r67). A burst of 20 with every prompt's marks left waiting: 639.2 → 630.8 tok/s, peak 25.8 → 31.6 GB (r66); with the last prompt's moved before the next is read: 588.2 / 592.0 → 591.6 / 588.5 tok/s, peak 25.8–26.8 → 28.6–28.8 GB (r67) | opt-in: a burst's peak +2–3 GB |
| 95 | A prompt read in slices with a step between them takes a stream's stall at an arrival from 0.54 s to 0.12–0.20 s | `MEMDOORLLM_PREFILL_SLICE=N` on fixed rows over the slots in use, 20 requests one every 1.5 s, one host (r62, r63). Main with no flag set: 262.7 / 261.3 / 261.5 / 259.9 tok/s, a stream's longest gap 0.535–0.564 s, first token p50 0.58–0.60 s. Fixed rows, the prompt in one piece: 267.2, 0.445 s, 0.505 s. Slices of 512: 266.2 / 265.5 / 263.7, 0.196–0.203 s, 0.582–0.596 s. 384: 264.4 / 264.0, 0.200 s, 0.582–0.591 s. 256: 266.1 / 265.8 / 262.4 / 262.7, 0.123–0.129 s, 0.636–0.670 s. 128: 263.9 / 264.0, 0.117 s, 0.78 s. 64: 260.6, 0.100 s, 1.08 s. vLLM on the same host that day: 285.8 tok/s, 0.17 s, 0.34 s (r61). 12 requests: 227.0 → 230.8 tok/s, 0.497 → 0.115 s, 0.514 → 0.589 s at 256. A burst of 12: 502.4 (main), 485.0 (fixed rows), 467.4 (slices of 256). The 27B's next token after a prompt in slices against the prompt read whole: KL 0.0001–0.0006 nats, the same top token, 300 to 700 tokens in slices of 256 and 64 | opt-in: it sits on fixed rows, slower in a burst; 512 is the slice that costs the first token nothing |
| 96 | A prompt with no room on the device fails only itself: it waits for a reply to end, and the replies beside it go on | box 63735664, branch `refuse-new-when-full` (3817ecf), the coder trace at 4 agents. `MEMDOORLLM_HOST_MARKS=0`, 7 minutes, to force it: 115 calls, 0 errors, 3 prompts waited ("no room for the cache" twice, a batch of 1,815 results once), 17 batches got back by a reclaim; the same flags on main failed 18 of 92 (finding 91). Defaults, 10 minutes: 200 calls, 0 errors, 100.5 tok/s, 31.1 GB. 1 agent, 5 minutes: 19 calls, 0 errors, 34.3 tok/s | `llm.ErrNoRoom`, the server's queue (#141) |
| 97 | A prompt's delta net layers through vLLM's prefill conv take 9–11 ms off a prompt | `MEMDOORLLM_GGML_GDN_PROMPT=1`: `scripts/ggml-patches/gdn-prompt.py` ports vLLM's `gdn_prefill_conv` (Apache-2.0) in f32: the conv over the stored tail and the prompt's inputs where they lie in the fused projection, SiLU, q and k normalized, the gates, one warp a (chunk, head); the layer's output in the fused silu(z) · norm(y) op. One host (r72): a prompt 380.8 / 382.8 → 370.2 / 371.6 ms, its kernels 341.0 / 342.1 → 332.4 / 333.6 ms (copies 15.9 → 9.8, norms 8.4 → 4.3, elementwise 14.8 → 12.3); staggered 20 261.3 → 260.8 tok/s, a prompt 437.6 → 428.8 ms; burst of 20 629.5 → 633.6, a prompt 415.0 → 402.5 ms. The op against the separate ops on random data: the new tail bit for bit, y within 3e-9, the state within 8e-9. The 27B's next token: KL 0.000002–0.0017 nats, the same top token; the 0.8B's 0.0005–0.0067, the first layer's tail bit for bit (the later layers' inputs move with the rounding before them) | on by default on CUDA for the Qwen3.5 family |
| 98 | One new prompt at a time, memdoorllm was 18% behind vLLM: its 4-bit matmul is faster, everything around it slower | r69, one host, ~1,100-token prompts, nothing else running, vLLM 0.34.0 with its prefix cache off: wall 373.1 ms (1,113 tokens) against 314.8 (1,165), 0.335 against 0.270 ms a token. Kernels a prompt 333.3 against 304.6 ms: 4-bit matmul 253.7 against 297.5 (Marlin), the delta net 27.6 against ~8.5 (FlashInfer's chunked rule), copies 15.4 against 0, elementwise in f32 14.6 against 4.0, attention ~14 (softmax, f16/f32 converts, GEMMs) against 2.5 (flash), norms 8.1 against 0.9, the conv 5.2 against 1.6. Around the kernels ~40 ms against ~10: the graph's build 11–12 ms (23–25 on a slower host CPU, r71), the last token's own forward ~20 ms. A vLLM run of r68 kept one server for every arm and its prefix cache served the repeated prompts (first token 0.10–0.13 s): only its first arm counts | findings 99; open: the delta net, copies, f32 activations, the last token's forward |
| 99 | A prompt's attention in ggml's flash kernel takes 7–9 ms off a prompt's kernels | `MEMDOORLLM_GGML_FLASH_PROMPT=1`: a prompt chunk on a GPU attends with `ggml_flash_attn_ext`, the value cache copied back from its transposed layout (+1.6 ms of copies). One host (r71): a prompt 396.3 / 400.5 → 390.5 / 392.0 ms, its kernels 335.3 / 337.2 → 328.2 / 328.6 ms; staggered 20 252.8 → 253.6 tok/s, a prompt 515.5 → 503.0 ms; burst of 20 573.6 → 577.3, a prompt 483.5 → 472.0 ms. The 27B's next token against the three ops: KL 0.000003–0.0006 nats, the same top token, prompts of 300 to 1,100 tokens read whole and in chunks of 256. A first form limited to a chunk with nothing cached never ran in serving: a served prompt reuses a few template tokens of the slot's last one (r70) | on by default on CUDA for the Qwen3.5 family |
| 100 | llama.cpp's chunked gated delta net takes a prompt's delta net from 26.5 to 17.5 ms | `MEMDOORLLM_GGML_GDN_MMA=1`: `scripts/ggml-patches/gdn-mma.py` writes in llama.cpp v1.1.0's `gated-delta-net-mma.cu` (#29353, MIT): chunks of 16 tokens through bf16 tensor cores, each value a high and a low term, for 64 tokens or more. One host (r74): the delta net 26.5 / 26.6 → 17.5 / 17.5 ms a prompt, its kernels 325.5 / 326.3 → 320.5 / 319.8 ms (the matmuls 3–4 ms slower in the arms with it, unexplained), a prompt 366.7 / 367.2 → 361.2 / 361.7 ms; staggered 20 260.7 → 260.1 tok/s, a prompt 420.0 → 417.1 ms; burst of 20 636.7 → 638.4, a prompt 383.8 → 380.0 ms. The scan alone at the 27B's sizes (1,124 tokens): 0.73–0.77 ms against 0.93–0.95 for tiles 6 (RTX 5090), 1.5–1.7 against 2.4–2.6 (RTX 3090). Against the kernel as it was on random data: within 8e-6; the 27B's next token KL 0.000006–0.0007 nats, the same top token; the 0.8B's 0.0008–0.0094 | on by default on CUDA |
| 101 | The mark one token short of a prompt's end, kept inside the prompt's forward, takes 15 ms off a prompt and gives a burst of 20 3% more tok/s | `MEMDOORLLM_PASS_MARK=1`: the delta net's scan runs the rows before the mark and the row after it from the same projections (`qwen35/deltanet.go` `scan`), so the last token is a row of the prompt's forward, not a forward of its own (r74: graph 1 2.6 ms, its run 19–21 ms). One host, alternating (r75): a ~1,100-token prompt 371.9 / 372.3 → 357.5 / 355.8 ms; burst of 20 598.6 → 616.3 tok/s, a prompt 437.0 → 394.5 ms; staggered 20 256.7 / 255.2 → 254.3 / 256.8 tok/s. Quality (r75c): the next token moves no more than when the prompt is read in other chunks: the 27B KL 0–0.0043 against 0.0023–0.0050, the 0.8B 0–0.0201 against 0.0107–0.0255; the two top tokens it changes, the other chunks change the same way. On MLX the turn read from the mark is the same bits. `MEMDOORLLM_BEGIN_LATE` (finding 89) left the token to the next step and made the first token later; this keeps it in the prompt's forward |
| 102 | A prompt's embedding lookup was most of the forward's recording: three synchronous reads to the host a token. On the device, as llama.cpp does, it is the same bits and takes 25 ms of host time off a prompt | `MEMDOORLLM_GGML_EMBED_ROWS=1`: `ggml_get_rows` on the table's Q4_1 repack (the same d*q + m), for prompts and recorded decode steps alike (the step's ids are its input); the packed table freed once the repack holds it (`ggml` `EmbedRows`, `engine.EmbedRower`). A CPU profile at 1 kHz of 30 prompts of 1,118 tokens on the 27B (r76): the forward recorded in 31 ms of wall for 7 ms of CPU, 5.8 of them the lookup (`leafRow`, `ggml_backend_tensor_get`), the rest waiting on ~3,000 reads; the ops themselves under 1 ms. One host, alternating (r79, with #158): the forward recorded in 30.1 / 29.9 → 4.6 / 4.5 ms, a prompt 343.8 / 347.6 → 334.4 / 337.0 ms in the test and 345.8 / 343.2 → 341.4 / 340.2 ms served; burst of 20 645.1 → 654.6 tok/s; staggered 20 261.0 / 260.1 → 262.0 / 260.3 tok/s; peak −212 to +130 MiB. The rows, the next token and a 12-token reply the same bits on the 0.8B and the 27B. Before freeing the packed table (r77) the 27B kept 758 MiB twice: +0.3 to +1.0 GB at the peaks |
| 103 | Inkling 2 Mini needs all seven of the README's flags at 40 streams: with none it runs out of memory, and each one taken away costs 4–27% or fails | One RTX 5090 host (r78), 40 requests, ~1,100-token prompts, a burst (1,024 out) and one every 1.0 s (512 out): the seven 475.4 / 473.2 and 298.1 / 298.4 tok/s, peak 31,154 and 30,930 MiB, 0 errors. None: 56.6 and 50.3 tok/s, out of memory. Less `MEMDOORLLM_GGML_FLATCONV` 419.1 and 275.9; less `MEMDOORLLM_GGML_SHORTDOTS` 424.3 and 285.6 (a prompt 515 → 644 ms); less `MEMDOORLLM_PARALLEL_SAMPLE` 344.8 and 247.6; less `MEMDOORLLM_GGML_MXFP8=q8_0`, less `MEMDOORLLM_FIXED_ROWS` with `MEMDOORLLM_INKLING_HOST_MARKS`, or less `MEMDOORLLM_INKLING_ROWS`: out of memory or engine errors. Quality, the next token against no flag (`TestInklingsOptInFastPathsMoveTheNextToken`, 300 and 1,100 tokens): the flat conv the same bits; short dots KL 0.00585 and 0.000325; Q8_0 experts 0.00143 and 0.000419; all three 0.0064 and 0.000394; the top token the same in each |
| 104 | With no env var set, memdoorllm serves as fast as with the tuned command: the device, the streams and the fast paths resolved when the model opens | `memdoorllm serve --model M` with every `MEMDOORLLM_*` unset against r79's command, one RTX 5090 host each run. r80, the 27B: one prompt 345.6 against 347.2 ms, staggered 20 263.4 / 263.5 against 263.5 / 263.4 tok/s; a burst of 20 380.3 against 670.2: the rule gave 19 streams (the card reads 33.7 GB in ggml, not 34.2) and the 20th request waited for a whole reply. A stream's share calibrated on the 33.7 GB, over the measured streams and a half (r81, a Ryzen 9 9950X3D host): the 27B 20 streams, burst 756.2 / 751.4 against 751.5 / 751.0; Inkling 2 Mini 40 streams and its seven defaults, burst 501.8 against 503.5, staggered 303.8 against 303.5; peaks the same, 0 errors. The same memdoorllm did 645–670 tok/s in a burst of 20 on EPYC 9474F, 9655 and 9755 hosts (r79, r80) and 751–756 on this one: the host's CPU is ~13% of a burst |
| 105 | memdoorllm serves 27% more than llama.cpp's server in a burst of 20; llama.cpp decodes one stream faster | One RTX 5090 host (EPYC 9755), the 27B, one server after the other (r84). memdoorllm main (no flag set, then `MEMDOORLLM_PARALLEL=20`): a burst of 20 644.9 / 648.6 tok/s, staggered 20 258.7 / 259.3, one prompt 391 ms, peak 25.2–27.3 GB. llama.cpp 05b9db8 (2026-12-03), `unsloth/Qwen3.8-27B-UD-Q4_K_M` (16 GB), `llama-server -np 20 -fa on -c 48000 -b 2048 -ub 2048`: burst 508.1 / 506.3, staggered 250.0 / 274.0 (a stream's stall of 1.28 s in the first), one prompt 431 ms, peak 22.2 GB. `llama-batched-bench -npp 1100 -ntg 256`: prompts 3,356–3,372 tok/s; decode 77.6 tok/s at 1 sequence, 402.4 at 6 (14.9 ms a step), 829.5 at 20 (24.1 ms a step, memdoorllm 21.1 ms, r82). Both run ggml's 4-bit `mul_mat_q` at 20 rows; vLLM's lead there is its matmul (Marlin, 16-bit activations) | moving memdoorllm to upstream ggml would not pass vLLM at 20 streams; a matmul for few rows would |
| 106 | Agents whose conversations do not fit together failed whole batches; a token budget holds a request back instead, and 8 agents of the 27B serve as many calls as vLLM with no error | r83's trace (40 sessions of 12 calls, conversations of 10k to 26k tokens, 150 out a call), one RTX 5090 host a run. main, 8 agents: 47–51 calls in 300 s, 14–23 errors (r90, r92): a step after rows joined asked for up to 7.1 GB of results, failed, and the engine answered every reply in the batch with the error; 6 streams 62 calls, 5 errors; 4 streams 70, none (r90). A budget of tokens worked out when the model opens (the device's memory less the weights and 4 GB, over a token's keys and values three times: the caches, the batch's results while it stacks them, the pools), a request's prompt and the most its reply may add held against it, a request past it waiting for a reply to end: ~69k tokens for the 27B. 8 agents 79 / 76 calls, median 24.2 / 24.6 s, 0 errors; 4 agents 191 / 149 calls, 0 errors (r94). Twice (104k) left 3 errors: 8 conversations of ~10k joined together (r92). vLLM, another host: 8 agents 79 calls, median 29.6 s; 4 agents 191 (r83b). A burst of 20 the same with and without (r92) |
| 107 | A matmul for few rows (llama.cpp's, with a Q4_1 decoder) takes 12–18% off a decode step at 8–24 rows and gives a burst of 20 4.5% more tok/s | `scripts/ggml-patches/mmq-few.py`: llama.cpp's few-row MMQ (#31533, merged 2026-11-12, MIT) back-ported to b8640, with a Q4_1 decoder upstream does not have (d·Σq·y on the int8 MMA plus m·Σy from the input's sums, its Q4_K path's layout). For 4–24 rows it reads each weight row once, its 4 warps split K and warp 0 adds their sums in a fixed order: no stream-k fix-up (finding 108). One RTX 5090 host (EPYC 9755), the 27B, two runs an arm. Recorded steps (r98, `TestRecordedBatchedDecodeSpeedOnGGML`): 8 rows 24.2 / 24.1 → 19.7 / 19.7 ms, 16 rows 30.7 / 30.9 → 25.5 / 25.5, 20 rows 34.6 / 34.2 → 29.6 / 29.5, 24 rows 37.1 / 37.0 → 32.6 / 32.3. Served (r98, r99): a burst of 20 687.2 / 684.3 → 716.6 / 717.1 tok/s; 20 staggered 1.5 s apart 264.6 / 264.4 → 273.4 / 273.3 (the median gap between chunks 18 → 15 ms); one prompt 45.7 / 45.5 → 45.3 / 45.6 tok/s (one row stays on MMVQ); peak 22.8 / 23.3 → 22.5 / 22.3 GB. Quality: against the pure-Go Q4_1 at the 27B's decode shapes (K 5,120 and 17,408, 2–25 rows) its largest error is MMQ's within a few percent (`TestAFewRowMatmulOfQ41WeightsIsTheCPUs`); 20 rows × 16 steps, KL(MMQ ‖ few-row) mean 7.3e-3 nats on the 0.8B and 4.5e-3 on the 27B, against 8.4e-3 and 2.2e-2 for the same row decoded alone (the floor memdoorllm ships with: a reply's logits move with the replies decoding beside it), the greedy token the same at all but one step a row | on by default on CUDA for the delta net architecture (`defaults.go`), `MEMDOORLLM_MMQ_FEW=0` off; Inkling 2 not measured, off |
| 108 | ggml's matmul at 20 rows needs stream-k: without it a step takes 26% longer and a burst of 20 does 58% fewer tok/s | `MEMDOORLLM_MMQ_NO_STREAMK=1` (a throwaway patch, branch `mmq-streamk`): MMQ with 128-row tiles has 40–130 tiles at the 27B's shapes for the 5090's 170 SMs; stream-k splits K across them and a fix-up kernel adds the parts (258 fix-ups a step, ~1 ms, r89b). One host (r96): a 20-row step at the burst's context 21.0 / 21.2 → 26.5 / 26.5 ms; a burst of 20 685.7 / 671.1 → 282.1 / 281.9 tok/s, the last first token 7.1–7.3 → 44.4 s (prompts' matmuls leave the SMs idle too). The fix-ups go away with a kernel made for few rows instead (finding 107) | dropped |
| 109 | A reply decoding alone ran plain, its graph built every token: 29 ms a token. Recorded and replayed as a batch of one, 13.3 ms, and one stream decodes at vLLM's speed | The server decodes every reply through the batch decoder; at one row `joinAhead` did not stack it, `record` returned nil, and the delta net's scan took one row for a conversation on its own (`B > 1` everywhere), so each token rebuilt and allocated the graph: 8,000 `cudaMalloc` and `cudaFree` and 155,000 kernel launches in 3 s (r103, nsys). `MEMDOORLLM_PARALLEL=1` (the single-session decoder, replayed) did 73.1 tok/s on the same host. One row is now stacked and its step recorded (`qwen35/join.go`, `batch.go`, `deltanet.go`: a one-row decode step over a stack is batched). One host (EPYC 9474F), the 27B, alternating, twice: one stream 34.0 / 34.8 → 74.4 / 74.4 tok/s (14.2 → 13.3 ms a token replayed against 27–29 ms plain); 20 staggered 259.9 / 260.8 → 264.8 / 264.8; a burst of 20 648.0 / 641.1 → 643.4 / 642.0; 0 errors. vLLM on that host's CPU model: 75.6 / 76.3 (r101). The qwen35 batch tests pass on the GPU; the engine's tests give main's results (an Inkling test's `ssm_conv` assert and two fixed-rows tests that fail only after the others in one process are main's too) | on |
| 110 | Against vLLM on one host after findings 107 and 109: 83% in a burst of 20, 92% staggered, 98% one stream | vLLM 0.34.0 (`cyankiwi/Qwen3.8-27B-AWQ-INT4`, r61's flags) and memdoorllm main, one RTX 5090 host (EPYC 9474F), one server at a time, two runs each (r101; memdoorllm's one stream from finding 109's host, the same CPU model). Burst of 20 (1,100 words, 1,024 out): memdoorllm 631.3 / 626.7, vLLM 765.5 / 755.9 tok/s, the last first token 9.0–9.1 against 6.4–6.5 s. 20 staggered 1.5 s apart: 261.9 / 258.8 against 284.1 / 284.1 tok/s, first token p50 0.66–0.71 against 0.36–0.37 s, a stream's longest gap 0.63–0.66 against 0.18–0.20 s. One stream: 74.4 against 75.6 / 76.3 tok/s (34.2 / 31.3 before finding 109). memdoorllm's burst was 717–722 on EPYC 9655 and 9755 hosts (findings 104, 107): the host's CPU sets ~12% of it | the gap is the burst's prompts (first token 9 against 6.5 s) and a stream's stalls while prompts are read (0.6 against 0.2 s) |
| 111 | Tokens drawn on the device with the next step launched first add 0.4–3% to a burst of 20 after the few-row matmul, inside the runs' spread | Branch `gpu-pipe` (vLLM's async scheduling: a sampler kernel in ggml's ARGMAX, two staged steps in flight, `MEMDOORLLM_GGML_GPU_SAMPLE=1 MEMDOORLLM_GPU_PIPE=1`). One host (EPYC 9655, r102): a burst of 20 720.0 / 702.1 → 726.9 / 722.9 tok/s, staggered 271.0 / 270.6 → 272.1 / 271.7, one stream the same; before the few-row matmul +2.3–3% (r93). The replies part from the host's only where ggml changes kernel with the number of rows: the step in flight when a reply ends still has its row, as vLLM's does (r95i: 8 of 20 replies part as built, none with MMVQ off; with every matmul on MMQ, 1 of 20 at token 371). ~1,200 lines and a kernel for a gain inside the noise | not merged; the branch kept |
| 112 | Every conversation shares the chat template's first 3 tokens: a slot kept a 150 MiB recurrent mark there and brought it back from host memory at each new conversation, ~85 ms a prompt. A prefix shorter than 256 tokens is now read again | `MEMDOORLLM_PREFILL_TRACE=1` (one host, EPYC 9474F, the 27B): a ~1,135-token prompt 483–496 ms with host marks, 334–337 ms without; the difference in a 3-token piece (133 ms against 22). nsys over 3 prompts: 338 host-to-device copies, 79.8 ms, with host marks; none without; the kernels the same (8,430 launches, 77 ms). `Session.prefill` returned to the mark where two prompts parted, or took one there, at any length. `MEMDOORLLM_MARK_MIN_TOKENS` (default 256: a mark brought back took ~27 ms of copies, a prompt token ~0.3 ms): an engine prompt 400.2 → 368.7 ms (`BeginChat`, host marks on). Served, main against this, alternating: 20 staggered first token p50 0.654 / 0.678 → 0.534 / 0.536 s, a stream's longest gap 0.654 / 0.645 → 0.508 / 0.513 s, 266.3 / 263.4 → 269.2 / 268.1 tok/s; a burst of 20 649.7 / 635.5 → 641.8 / 626.4 (fresh slots: no mark to bring back); one stream 74.8 / 74.1 → 73.8 / 74.1; 8 agents (r83's trace, three runs each) 73, 72, 77 calls → 66, 76, 76, 0–2 errors both. Host marks off do the burst in 7.3 s to its last first token against 8.7, +2.5% tok/s, and run out of memory staggered (13 errors, 31.9 GB) | on |
| 113 | Three ways to shorten a prompt's stop that did not: a step recorded at once after rows change, a prompt read in slices on moving rows, marks copied to pinned memory | One host (EPYC 9474F), the 27B, alternating, twice. Recording the step at once after a join (26–35 ms against a plain step's 75–150): staggered 267.0 / 265.5 → 268.0 / 268.0 tok/s, the longest gap 0.60–0.61 s both. `MEMDOORLLM_PREFILL_SLICE=512` on moving rows: the longest gap 0.61 → 0.28 s, first token p50 0.63 → 0.75 s, a burst 647.5 / 642.0 → 618.8 / 617.6 tok/s (256: 0.29 s, 0.84 s, 593); a reused slot's row read past a stack rebuilt smaller between slices (`GGML_ASSERT(view_src …)` in `LinearCache.own`). A mark's copy queued into pinned host memory: a prompt 493.5 / 496.8 → 492.9 / 495.0 ms; staggered, the longest gap 0.61 → 0.77–0.81 s: the copy was not the cost (finding 112) | dropped |
| 114 | A fresh prompt's mark was copied to host memory in 96 synchronous copies, 57–68 ms of a ~355 ms prompt: on a stream of its own into pinned memory the compute stream goes on, a prompt ~325 ms and a burst's prompts done 0.8–1.7 s sooner | One host (EPYC 9474F, RTX 5090), the 27B, prompts of 1,122 tokens none of which shares a prefix (`MEMDOORLLM_PREFILL_TRACE=1`): the mark copied during the prompt 354–362 ms, left for later (`MEMDOORLLM_HOST_MARKS_LATER=1`) 295–300, no mark 304–307; inside `ToHost` the forward's flush 283–290 ms and the copies 57–68 (r104). The host's link: 150 MiB in 22 ms either way, pageable or pinned (7.1 GB/s), `cudaMallocHost` 111 ms for 256 MiB. Pinned memory made at a mark: every other prompt 430 ms, the others no faster (finding 113). Now (`ggml/hostcopy.go`): a backend instance of its own on the device, each copy after an event on the compute stream, into slabs made in the background up to `MEMDOORLLM_PINNED_MB` (default 4,096), the source tensors held until the stream has run (`tensor.copying`). Fresh prompts 354.8–368.6 → 324.6–326.5 ms. Served, main 9b7d9ae against it, alternating, twice: a burst of 20 648.0 / 610.8 → 654.2 / 646.8 tok/s, its last first token 8.6 / 9.5 → 7.8 / 7.8 s; 20 staggered 269.5 / 264.7 → 268.0 / 267.1 tok/s, first token p50 0.53–0.57 → 0.54–0.55 s; one stream 74.3 / 72.0 → 72.9 / 72.0; 8 agents 65 / 65 → 70 / 70 calls, 2 / 2 → 1 / 1 errors; peak 30.9–31.6 GB both. A mark read back gives the next turn's logits (`TestAMarkKeptInHostMemoryGivesTheNextTurnsLogits` on the GPU) | on, CUDA |
| 115 | Against vLLM on one host after findings 107–114: one stream 74 against 75 tok/s, 78 with launch-ahead; a stream among 20 decodes at 43 against 45, 45 with launch-ahead; a burst of 20 at 87%, 91% with launch-ahead; staggered 95%, 97%; memdoorllm's peak 1.7 GB lower | One RTX 5090 host (EPYC 9474F, driver 580.119.02), the 27B, one server at a time, memdoorllm main 3a638a1 (no flag set), memdoorllm `gpu-pipe2` 8e3978f with `MEMDOORLLM_GGML_GPU_SAMPLE=1 MEMDOORLLM_GPU_PIPE=1`, vLLM 0.34.0 (`cyankiwi/Qwen3.8-27B-AWQ-INT4`, r61's flags: `--max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.92`), alternating, two runs each (r104). One stream (~1,100-token prompt, 1,024 out): 74.3 / 73.8, launch-ahead 78.1 / 77.8, vLLM 75.8 / 74.2 tok/s. A burst of 20: 678.2 / 664.2, 707.6 / 694.9, 778.0 / 761.9 tok/s; a stream 43.1 / 42.5, 45.4 / 44.8, 45.9 / 44.7; the last first token 7.3 / 7.6, 7.5 / 7.7, 6.4 / 6.4 s; peak 27.3 / 27.2, 27.9 / 27.3, 28.9 / 29.0 GB. 20 staggered 1.5 s apart (512 out): 269.9 / 268.3, 274.6 / 273.6, 283.8 / 282.7 tok/s; first token p50 0.51 / 0.53, 0.54 / 0.54, 0.36 / 0.36 s; a stream's longest gap 0.46 / 0.51, 0.48 / 0.48, 0.17 / 0.18 s. 8 agents (r83's trace, 300 s; vLLM with r83b's flags, 32k context, 16 sequences): 71, 70, 81 calls, 0 errors each. Launch-ahead's step: GPU busy 82–85% → 95% in steady 20-row decode, a step 22.1–22.7 → 20.2–20.8 ms (nsys, r103 host); the idle left: 3.6% between the ~1,500 kernels of a step, 1.0% the steps recorded again when rows reach a longer bucket. The kernels of a step are vLLM's: 19.1 ms against 18.9 (r82b) | vLLM's lead is prompts read while others decode (#134) |
| 116 | Launch-ahead on by default for the delta net architecture on CUDA: a reply launched ahead parts from the host's only from a step whose rows differed, as vLLM's; agents serve as many calls with no error | Branch `gpu-pipe3` (#176). Replies drawn on the device are the host's, every one (6 prompts, 300 tokens; 20 prompts, 600; the 0.8B). Launched ahead, the step in flight when a reply ends still has its row, and the one in flight when the replies change has the old ones; ggml picks a matmul by the rows, so that step rounds otherwise. Each reply records its first token drawn by such a step (`Gen.LaunchedRowsDifferAt`): 3 of 6 replies part at tokens 154–156, their rows first differed at 31; 16 of 20 at 89–101, first differed at 34; none before. A row alone against the same row among 3 on MMQ for every matmul moved up to 0.78 in its logits, so a batch-invariant MMQ mode was no reference and is gone. 8 agents, three rounds each, main against launch-ahead alternating (r103 host): 66, 65, 65 calls against 63, 64, 63; out 5,647 / 6,351 / 6,075 against 5,952 / 7,026 / 6,875 tokens; 0 errors each; requests that waited for room 54 / 47 / 45 against 45 / 44 / 43; peak 31.3–31.9 against 30.9–31.8 GB. Two hangs found and fixed: a finished reply stepped beside a live one returned without a step, without launch-ahead and on fixed rows (which never launch ahead). Served with no flag set: the server prints `MEMDOORLLM_GGML_GPU_SAMPLE=1 MEMDOORLLM_GPU_PIPE=1 MEMDOORLLM_MMQ_FEW=1`; a burst of 20 693.7 tok/s, one stream 77.4, 0 errors | on, CUDA, Qwen3.5 family |
| 117 | The marks' pinned memory made when the model opens, one copier per device: the first burst after a start 3 s sooner to its last first token | `ggml/hostcopy.go`: the copier and its 4 GiB of pinned slabs were made at the first mark, in the background, beside the first requests; `cudaMallocHost` took 111 ms for 256 MiB and holds up the device's other calls. Now made when the model opens (`PrepareHostCopies`, with host marks on), once per device, shared by the device's backend instances. One host (EPYC 9474F), the 27B, main 0949a37 against it, alternating, twice, each server's first load a burst of 20 with no warm-up (the weights' repack in it too): 320.3 / 322.1 → 334.3 / 341.1 tok/s, the last first token 42.8 / 42.0 → 39.8 / 38.5 s. Then 20 staggered 274.9 / 274.7 → 274.8 / 275.1 tok/s, one stream 79.2 / 78.3 → 78.6 / 78.4: the same. A mark read back gives the next turn's logits (GPU test) | on |
| 118 | memdoorllm v0.1.29 as released against vLLM 0.34.0 on one host: one stream 103%, a stream among 20 101%, a burst of 20 89%, staggered 94%, 8 agents 86% of the calls; memdoorllm's runs under load spread more than vLLM's, cause unknown | One RTX 5090 host (EPYC 9474F, driver 580.119.02), the 27B, memdoorllm v0.1.29 installed by `install.sh` (`MEMDOORLLM_CUDA=1 MEMDOORLLM_VERSION=v0.1.29`, binary sha256 79b03ec8…, no flag set: the server printed `MEMDOORLLM_GGML_GPU_SAMPLE=1 MEMDOORLLM_GPU_PIPE=1 MEMDOORLLM_MMQ_FEW=1`), vLLM 0.34.0 with r61's flags, one server at a time, alternating, four runs each (r105, r105b). One stream: 77.6 / 76.5 / 75.8 / 75.9 against 74.3 / 74.0 / 73.8 / 73.8 tok/s. A burst of 20: 705.8 / 652.0 / 681.9 / 655.5 against 759.8 / 753.7 / 750.5 / 750.7 tok/s; a stream 46.1 / 43.8 / 44.5 / 44.1 against 44.6 / 44.2 / 44.0 / 44.0; the last first token 7.6 / 8.8 / 7.8 / 8.9 against 6.5 s; peak 27.2–27.9 against 28.9–29.0 GB. 20 staggered: 273.3 / 269.8 / 260.0 / 262.3 against 282.6 / 282.4 / 282.2 / 282.2 tok/s; first token p50 0.544 / 0.622 / 0.679 / 0.584 against 0.363–0.371 s; a stream's longest gap 0.493 / 0.606 / 0.632 / 0.632 against 0.178–0.180 s. 8 agents (vLLM with r83b's flags), two runs: 68, 70 against 81, 79 calls, 0 errors. memdoorllm's first run was its best in both halves (r105, r105b); nothing else ran on the host (checked during the runs); vLLM's runs agree within 1% | the spread is to explain; vLLM's lead is prompts read while others decode (#134) |
| 119 | A prompt read on a second backend instance beside the decode steps: the streams' stalls shorter in some runs, the first token later in all, a burst 5% lower, an intermittent crash. Dropped | Branch `async-prompt2` (not merged). A goroutine reads the prompt on a second ggml-cuda backend instance of the device (its own stream, the model's weights shared) while the engine's thread steps the replies; the reply joins when its prompt is read. A spike on the 27B: a prompt beside 20 rows 404 → 591 ms, the steps meanwhile at about half speed, a stream's longest stall ~404 → ~166 ms. Served, 20 staggered: longest stall 0.49 → 0.12–0.27 s in four of five runs, 0.45 in the fifth; first token p50 0.54 → 0.68–0.74 s; a burst of 20 707 → 659–672 tok/s. The prompt's stream at the device's highest priority (`cudaStreamCreateWithPriority`, applied: the server logged it) changed nothing; decode steps spaced 40 or 80 ms apart while a prompt is read brought the first token to 0.60–0.66 s, never to the 0.54 inline. The race detector found the two backends' ownership of a session's tensors racing: fixed by handing them over before and after each prompt (0 races in four staggered loads), but one served run in five still crashed (a freed attention pool in `KVCache.Own`) | dropped: prompt chunks inside the decode step (#134) is what vLLM does |
| 120 | A join's sweeps counted the layer's stack once a row: a 20-row join swept every layer, 217 ms; counted once, 60 ms. 20 staggered: first token 0.54–0.56 s and a stream's longest gap 0.48–0.49 s in every run, where main spread to 0.67 s and 0.65 s | Rows joining a batch (`qwen35/join.go`, engine.MoveRows) stack their recurrent states and pool their keys and values a few layers at a time; `qwen.Mover` sweeps (copies run, old rows freed) every MoveChunk (64M elements) copied. Each row's `Tensors()` names the layer's one stack and the row's marks, so the stack was counted once a row: at 20 rows every layer passed MoveChunk, 69 sweeps of ~1.5–3.5 ms. A trace on the 27B (RTX 5090, `MEMDOORLLM_JOIN_TRACE`, throwaway): the joins of a burst's ramp to 6, 12, 18, 20 rows 66 / 160 / 218 / 217 ms. The Mover now counts a tensor once, only when the layer copied it (not in `old`): ~16 sweeps, the 20-row join 60 ms, 12 rows 42 ms. The states are also stacked into a stack made at its size, each row written once (`stackOnce`, engine.RowWriter): the concatenation copied row k B-k+1 times (217 → 193 ms alone). One host (EPYC 9474F), main a8bf9dc against it, alternating, three passes (ab7) and two agent passes more (ab8): 20 staggered first token p50 0.639 / 0.673 / 0.597 → 0.553 / 0.539 / 0.558 s, longest gap 0.599 / 0.647 / 0.521 → 0.484 / 0.489 / 0.493 s, tok/s 270.3 / 267.8 / 271.5 → 273.4 / 269.6 / 273.6. A burst of 20 695.6 / 685.6 / 657.0 → 658.3 / 678.1 / 656.7 tok/s, one stream 77.0 / 76.7 / 76.0 → 76.5 / 76.0 / 75.9: no change. 8 agents 67, 67, 70, 71 → 71, 68, 68, 70 calls, peak 31.4–31.6 GB both. Both builds ran out of memory once in an agents run (ab7: a row's keys and values taken back from the pool, 785 MiB at once with 4.9 MiB free) and not in ab8: not this change | on |
| 121 | 8 agents wrote over each other's conversations and a step with no room failed every reply: each conversation now keeps its slot, and a backend out of room is given the least recently used waiting conversation. 8 agents 67, 69 calls with 1 and 4 failed → 71, 74 with none | `pickSlot` took the free slot sharing the longest prefix. 8 agents whose conversations begin with one system prompt of 8,004 tokens (r83's trace: 10,000 tokens growing 1,500 a call): a prompt whose own slot was gone took another agent's slot for the 8,004 tokens they share, 12 of 20 slots empty, and that agent's next call did the same. A traced run (`MEMDOORLLM_PREFILL_TRACE`, 300 s, the 27B, RTX 5090): of 61 prefills 18 reused their own conversation (1.4k tokens read each), 31 only the shared 8,004 (9.1k each), 12 nothing; 442k prompt tokens read where each on its own slot reads ~100k; prompts were 70% of the engine's time, decode 20%. Now a prompt that shares the prompt a slot's conversation began with is that conversation (its next turn, a reply made again, an edited or rewound turn) and takes it; another conversation takes an empty slot, else the least recently used (`Engine.sameConversation`, `slotFirst`). Alone, that kept every conversation and filled the card: 38 prefills on their own conversation, none on another's, the median call 31.1 → 19.5 s, and 4 steps with no room, each failing every reply and dropping every conversation (60 calls, 4 failed). The token budget counts the replies decoding, not the conversations waiting for their next call. An allocation that finds no room now asks the engine (`engine.RoomMaker`, `Backend.OnNoRoom`: a flush, a leaf, a cache, a pool, a recorded step) and is given the caches of the least recently used waiting conversation, freed and tried again (`Engine.giveUpWaiting`, `Session.GiveUp`); with none waiting it fails as before. Both, traced: 69 calls, 0 failed, 45 prefills on their own conversation, 21 conversations dropped one at a time. One host (EPYC 9474F), main after #179 against it, alternating, twice (ab10): 8 agents 67, 69 → 71, 74 calls, failed 1, 4 → 0, 0, median call 25.9, 25.8 → 23.0, 23.3 s, 42 and 43 conversations dropped for room, peak 31.5 → 32.1 GB; a burst of 20 715.2 / 696.8 → 707.0 / 707.8 tok/s, 20 staggered 274.1 / 274.8 → 274.0 / 272.9, one stream 78.3 / 77.5 → 78.2 / 78.0: no change. vLLM on this load: 79–81 calls, prefix cache hit rate 43.6% (r105). Tried and dropped: counting a waiting conversation once against the token budget and dropping the least recently used at admission (48 calls, 32 dropped: the budget counts a decoding reply three times, and the card holds more than that says) | on; a dropped conversation is read again (~17k tokens, ~7 s): moving it to host memory is next |
| 122 | Fixed rows on today's main: behind the default in bursts and on one stream, and every call of 8 agents fails | `MEMDOORLLM_FIXED_ROWS=1 MEMDOORLLM_HOLD_BY_GATE=1 MEMDOORLLM_ROW_PREFIX=1 MLX_PREFILL_CHUNK=512`, with and without `MEMDOORLLM_PREFILL_SLICE=512`, against no flag, main after #179, one host, alternating, twice (ab9). A burst of 20: 723.2 / 707.8 (default), 643.7 / 613.4 (fixed rows), 620.1 / 598.2 (slices). 20 staggered: 274.0 / 272.8, 271.1 / 266.6, 263.9 / 259.2 tok/s; first token p50 0.575 / 0.612, 0.481 / 0.491, 0.527 / 0.544 s; a stream's longest gap 0.537 / 0.548, 0.418 / 0.435, 0.192 / 0.209 s. One stream: 79.0 / 78.0, 60.5 / 60.5, 66.4 / 65.1 tok/s. 8 agents: 66, 67 calls (default); on fixed rows every call failed ("no room on the device for a key and value pool", and a nil dereference with slices). Findings 82 and 92 had fixed rows 1–3% ahead: the default has since taken the few-row matmul, the one-row replay and the launch-ahead (#169–#176), which the fixed-rows step does not run | fixed rows stay opt-in; the slices' 0.2 s gap needs them on the default's path |
## Fixed rows (Qwen3.8-27B 4-bit, RTX 5090, 2026-12-02)

Fixed rows on the 27B (`MEMDOORLLM_FIXED_ROWS=1`), with a held row blended as on main and kept by its gates (`MEMDOORLLM_HOLD_BY_GATE=1`), against moving rows; one host, branch 89b815d (r51):

| Slots | Load | Rows | Box tok/s | Replayed step | Longest gap of a stream | First token p50 | Peak GB |
|---|---|---|---|---|---|---|---|
| 12 | one every 1.5 s | moving | 235.7 | 16.8 ms | 0.51 s | 0.49 s | 22.2 |
| 12 | one every 1.5 s | fixed, blend | 192.6 | 29.2 ms | 0.35 s | 0.44 s | 25.1 |
| 12 | one every 1.5 s | fixed, gates | 226.2 | 20.0 ms | 0.38 s | 0.41 s | 23.1 |
| 12 | one every 1.5 s | fixed, gates, `MEMDOORLLM_GGML_CONV_UPDATE=0` | 221.4 | 21.2 ms | 0.38 s | 0.41 s | 23.2 |
| 12 | burst | moving | 515.0 | 18.3 ms | | | 23.2 |
| 12 | burst | fixed, blend | out of memory in its first step | | | | 26.8 |
| 12 | burst | fixed, gates | 489.3 | 20.4 ms | | | 26.1 |
| 20 | one every 1.5 s | moving (no flag set) | 268.9 | 17.2 ms | 0.51 s | 0.51 s | 22.5 |
| 20 | one every 1.5 s | fixed, blend | 202.4 | 41.6 ms | 0.47 s | 0.55 s | 26.8 |
| 20 | one every 1.5 s | fixed, gates | 248.2 | 23.6 ms | 0.46 s | 0.49 s | 23.5 |
| 20 | burst | moving (no flag set) | 667.3 | 21.5 ms | | | 25.8 |
| 20 | burst | fixed, gates | out of memory at ~940 tokens a reply | | | | 28.9 |

A fixed-row step computes every slot, idle ones too: its step is the full batch's from the first arrival. Moving rows compute the rows in use.

Fixed rows computing the slots in use only (`MEMDOORLLM_ROW_PREFIX=1` with `MEMDOORLLM_FIXED_ROWS=1 MEMDOORLLM_HOLD_BY_GATE=1`): a step over the first slots, the last reply's rows moved to a free slot before it. One host, vLLM 0.34.0 on it too, commit 0981f24 (r54; load 0.7–3.5 on 48 threads):

| Slots | Load | Rows | Box tok/s | Replayed step | Longest gap of a stream | First token p50 | Peak GB |
|---|---|---|---|---|---|---|---|
| 20 | one every 1.5 s | moving (no flag set) | 258.2, 256.7 | 18.7–19.1 ms | 0.57 s | 0.60–0.61 s | 26.5 |
| 20 | one every 1.5 s | fixed, gates, every slot | 247.4 | 23.6 ms | 0.49 s | 0.54 s | 23.6 |
| 20 | one every 1.5 s | fixed, gates, the slots in use | 263.1, 262.4, 262.5 | 19.3–19.5 ms | 0.48 s | 0.54 s | 23.9 |
| 20 | one every 1.5 s | the same, slots by twos (`MEMDOORLLM_ROW_PREFIX=2`) | 260.4 | 19.6 ms | 0.48 s | 0.54 s | 23.8 |
| 20 | one every 1.5 s | vLLM | 283.8, 283.4 | | 0.18 s | 0.36–0.37 s | |
| 20 | burst | moving (no flag set) | 605.4 | 23.6 ms | | | 26.9 |
| 20 | burst | fixed, gates, the slots in use | out of memory at ~940 tokens a reply | | | | 29.3 |
| 20 | burst | vLLM | 737.0 | | | | |
| 12 | one every 1.5 s | moving | 221.3 | 19.3 ms | 0.57 s | 0.55 s | 22.3 |
| 12 | one every 1.5 s | fixed, gates, the slots in use | 226.8 | 19.7 ms | 0.44 s | 0.50 s | 23.9 |
| 12 | burst | moving | 477.2 | 19.7 ms | | | 23.2 |
| 12 | burst | fixed, gates, the slots in use | 468.0 | 20.6 ms | | | 26.0 |

A move of a reply to a free slot took 15–17 ms, a join's row writes 1.5–2 ms in one flush (7–8 ms a flush a row, r51).

## Against OpenRouter (ceilings, 16k context)

| Model | Machine | KV | Split | Streams | Ceiling $/M | vs cheapest host |
|---|---|---|---|---|---|---|
| Inkling 2 Mini | 1× RTX 5090 | bf16 | — | 21 | 0.206 | 2.0× Darkbloom |
| Inkling 2 Mini | 1× RTX 5090 | Q8_0 keys and values | — | 42 | 0.111 | 1.06× |
| Inkling 2 Mini | 2× RTX 5090 | Q8_0 | layers | 139 | 0.106 | 1.0× (a stream at 18 tok/s) |
| Inkling 2 Mini | 2× RTX 5090 | Q8_0 | experts | 139 | 0.060 | 0.57× |
| Inkling 2 Mini | 4× RTX 5090 | Q8_0 | experts | 333 | 0.048 | 0.46× |
| Qwen3.8-27B | 1× RTX 5090 | bf16 | — | 13 | 0.286 | 0.27× StreamLake ($1.05) |

Break-even share = ceiling $/M ÷ the host's $/M: 57% on 2× RTX 5090 with Q8_0 caches split by experts.

Measured on 1× RTX 5090, ~1,400-token prompts (2026-11-29):

| Model | Streams | Share | $/M out | vs cheapest host |
|---|---|---|---|---|
| Inkling 2 Mini | 40 | 30% | 0.378 at $0.63/h | 3.6× Darkbloom |
| Qwen3.8-27B | 12 | 36% | 0.435 at $0.49/h | 0.41× StreamLake |

## Open, in order

| # | Work | Target |
|---|---|---|
| 1 | Memory a stream to the formula, measured on a GPU after findings 16–17 | pooled: ~0.23 GB a stream at 2,193 tokens (the formula 0.22): sliding rings 160 MiB, full visits' rows 72 MiB |
| 1a | Rows of different lengths pad to the longest in a full visit's pool | one 16k row beside seven 1k rows: 7 × 15k slots × 8 visits × 4 KB, 3.4 GB |
| 1b | A conversation decoding alone keeps a sliding layer's keys up to 1,023 + 4,096 (`trimSlack`) | 5× the window a layer |
| 1c | A reply joining or ending copies every row out of the pools and back | 7,488 cache and 1,344 pool buffers made in one 8-stream run on the 5090; on the 27B (Qwen3.5) `joinAhead` stacks every row again by a chain of concats, 196 GB of copies in a 53 s staggered run, the plain step after a join still 176–206 ms at 12–20 rows (finding 67, r38): a stack a layer sized for the slots, a row written in at a join and the last row moved into a hole at an end |
| 1d | Finding 19: the last pass's convolution inputs | keep what a cut back into the pass needs, not the whole inputs |
| 2 | memdoorllm's idle memory beyond the weights | measured on a GPU after findings 13–15: the `ggml resident` line of `MEMDOORLLM_GGML_MEMLOG=1` says what each buffer holds and how much of the device's use is outside them (CUDA context, ggml-cuda's pool) |
| 2a | `MEMDOORLLM_GGML_MXFP8=q8_0` on a GPU: speed, and a quality check against f16 experts | 3,645 MiB less idle on Inkling 2 Mini; on by default once measured |
| 1e | Fixed rows by default once a second GPU host agrees; 48 streams (11 GB of pools) need the values in Q8_0 (4) | done opt-in: joins and ends 26.1 → 3.6 s at 32, 272.5 → 348.6 tok/s |
| 1f | Prefill: ~1.3 s a 1,400-token prompt on the RTX 5090, ~1,000 tok/s | 23 s of the 126 s sweep |
| 3 | The share at many streams | ≥ 57% for the 2-GPU setup; the server at 40 streams: 30% (462.5 against 1,539 tok/s); f32 dots of 8 done (finding 34); CUDA graphs past 8 rows (finding 22) |
| 4 | Inkling's values Q8_0 (RelAttend on untransposed values) | the cache a token −47% |
| 5 | Experts split across GPUs | bandwidth and memory add up |
| 6 | Qwen3.8-27B: more streams on a 32 GB card (finding 37, #95) | done opt-in (`MEMDOORLLM_MOVE_ROWS=1`): 20 streams 346.4 tok/s against 309.9 at 12 off, the same box; on by default once a second host agrees; 24 streams |
| 7 | Repack the weights at load (finding 38) | no ~26 s first request, no ~30 GB peak |
| 8 | Prefill to vLLM's: layout 6 (#124), zero states on the device (#122), flash attention for prompt chunks (#155), vLLM's prefill conv (#156), llama.cpp's chunked delta net (#157), the end mark inside the forward (#158) and the embedding on the device (#159) done: 340–341 ms a 1,118-token prompt (r79). Left: the kernels (320 against 305 ms, r74 and r69: f32 elementwise 12 against 4 ms, copies 11 against 0), the graph's build and allocation on the host | 315 ms a 1,165-token prompt (r69) |
| 8a | The decode step at 20 rows: 24.1–24.3 ms against vLLM's about 20 (r47): what a burst of 20 is made of. The matmul for few rows done (finding 107, a burst 684–687 → 717 tok/s); one stream at vLLM's (finding 109). Against vLLM on one host: 83% burst, 92% staggered (finding 110): the prompts' first tokens and the stalls while they are read; a conversation's 3-token template mark no longer brought back (finding 112): staggered first token 0.53 s, vLLM 0.36. The step's kernels are vLLM's (19.1 against 18.9 ms); launch-ahead keeps the GPU 95% busy (finding 115). Left: ~240 copies a step, ~15 in each of the 16 attention layers (the views and permutes of q, the gate, k and v for the rows' attention, r97), ~1 in a delta net layer; ~1,380 kernels a step against vLLM's ~790 (r89b) | vLLM's step, then its 798.6 tok/s |
| 9 | ggml-cuda's pool of temporaries (finding 47) | give it back after a burst, or bound it |
| 10 | The host's work between decode steps (findings 59, 60): the logits read done (`MEMDOORLLM_GGML_TOPK`, #125, −0.7 ms a step) | the GPU busy as vLLM's: ~4.3 ms a step |
| 12 | One kernel for a decode step's convolution: done opt-in (`MEMDOORLLM_GGML_CONV_UPDATE=1`, finding 78), −0.95 ms a step; it addresses states by slot, as vLLM does: a slot pool would let a join write one row and move none (item 1c) | vLLM's `_causal_conv1d_update` 0.15 ms a step |
| 11 | Defaults resolved from the host (`docs/flags.md`): done for the Qwen3.5 family on CUDA (finding 79); `MEMDOORLLM_MOVE_ROWS` on from 2 streams (finding 87), `MEMDOORLLM_HOST_MARKS` with it (finding 91); other GPUs than the RTX 5090; Inkling's seven opt-in flags, measured one at a time against the README's set (r78, 2026-12-03) | every measured fast path on where it was measured |

## Operating notes

| Note | Detail |
|---|---|
| Setup on a vast box | `hyperscalr up --with memdoorllm --model M --memdoorllm-ref REF`: 3 min 55 s to 7 min on 5090/A6000 hosts; one host took ~10 min to build ggml's CUDA kernels |
| A host's network can fail | one RTX 5090 host timed out on GitHub and proxy.golang.org: replace the host, do not patch it |
| Cut-off downloads | `make tokenizer-lib` keeps the archive only when whole (#78) |
| `pkill -f "memdoorllm serve"` over ssh | kills the ssh shell running it (its command line matches): stop memdoorllm by `pgrep -x memdoorllm` in a script on the box |
| Cost of these measurements | ~$0.20–0.40 a sweep on a $0.62/h RTX 5090, box destroyed after |
| GPU counters | ncu on a vast host: `ERR_NVGPUCTRPERM`. nsys needs none: `apt-get install cuda-nsight-systems-12-9` on the box, `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node` with `MEMDOORLLM_MEASURE_NCU=1` |
| Pin what the host builds | `--memdoorllm-ref <commit sha>`, not a branch, right after a push (finding 56); the manifest's memdoorllm line names what ran |
| Warm up before timing | one short request after each start: the first forward repacks the weights (findings 38, 50) |
| nsys on a vast host | not in the image: `apt-get install -y cuda-nsight-systems-12-9`; `nsys launch --cuda-graph-trace=node` then `nsys start`/`stop` around the requests; `nsys stats --report cuda_gpu_kern_sum` |
| Stopping a measuring loop | `kill -9` the loop's bash first: a SIGTERM'd bash waits for its child, and the loop runs on |
