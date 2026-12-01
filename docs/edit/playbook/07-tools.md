# 07 Tools

| Step | Command | Source |
|---|---|---|
| Serve with edits on | `JANIS_PARALLEL=8 janis serve --edit --model Qwen3.5-4B-MLX-4bit` | janis #70 |
| List weights and edits | `GET /v1/weights`, `GET /v1/weights/{name}` | janis #70 |
| Shift | `janis weights shift --match REGEX --by X` | janis #72 |
| Project | `POST /v1/weights/{name}/project` | janis #70 |
| Revert, save, load | `janis weights revert / save / load` | janis #72 |
| Read hidden states | `POST /v1/hidden` with `messages`, `reasoning_effort`, `prefix`, `layers`, `last` | janis #111 |
| Score | `janis eval --problems P.jsonl --seed S --max-tokens N --parallel K --out SCORE.json` | janis #72, #97 |
| Thinking off | `janis eval --effort none …` | |
| Compare two arms | `janis eval compare BASE.json EDIT.json` | janis #74 |
| Score at smaller caps | `janis eval curve --budgets … SCORE.json` | janis #99 |
| Read wrong answers | `janis eval failures SCORE.json` | janis #74 |
| Leave the think block to the model | `JANIS_OPEN_THINK=0` | janis #114 |
| The whole protocol as a workflow | `memdoor workflow run weight-edit` (settings, checkpoint, optional ceiling, control, edit, judge, held-out on a PASS, report) | memdoor #413, #416, #424 |
| Rent a host with janis and the model | `hyperscalr up --with janis --janis-ref COMMIT --model … --replace-after 15m` | hyperscalr #24 |

Sampling defaults of `janis eval`: temperature 0.6, top_p 0.95, top_k 20, effort high (the paper's settings).
