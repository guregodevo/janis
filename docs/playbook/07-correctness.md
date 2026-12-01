# 07 Correctness

A faster path is worth nothing if it changes the answers unnoticed. Every change states whether it keeps the bits, and is tested at the level that matches.

## Principles

| # | Principle | Evidence |
|---|---|---|
| 7.1 | One conversation alone stays bit-identical through a change to a model's forward, proven by the family's reference tests. | `AGENTS.md` rule 1 |
| 7.2 | A path that keeps each value's arithmetic order is tested for the same bits (tolerance 0). | `TestTheTiledGatedDeltaNetGivesWhatTheKernelGave`, layouts 1–5 |
| 7.3 | A path that changes the order is tested twice: the op against the old op within a tolerance, and the model's next-token distributions (mean KL, top token) over prefills and steps fed the same tokens. | layout 6: `TestAPromptReadWithTheTiledGatedDeltaNetGivesTheKernelsNextTokens` |
| 7.4 | Test inputs have the model's ranges. Random keys made the delta net's state grow to 1e18 over 70 tokens; a tolerance relative to the largest value then passed anything. Use unit q and k, as the model's. | r26b test log; finding 54 |
| 7.5 | A greedy reply can part on a near tie. When a numeric change breaks a greedy test, force the new tokens with the change off before blaming it. | `AGENTS.md` rule 16 |
| 7.6 | A change that alters bits ships opt-in, with a quality figure, until measured. | `AGENTS.md` rule 9; #104 |
| 7.7 | A reclaimed failure must leave the server serving: the engine recovers the panic, and the process stays up. | finding 49 |
