# EAGLE-4 results

Historical device measurements, **not** fresh hardware results for the cleaned code. Fresh offline checks are recorded in `results/validation_20261203.json`. Packaging performed no full-model run, device compilation, or checkpoint download.

## Controlled draft optimization — November 12, 2026

AI100, one device × 16 cores, full 4K retained history. Active spans restrict attention without reducing cache capacity. Timings are host wall time around sequential draft calls on captured inputs—not pure kernel time.

| Measurement | Original | Active spans |
| --- | ---: | ---: |
| Sequential step | 7.3425 ms | 6.2708 ms |
| Draft calls/s | 136.19 | 159.47 |
| Retained context | 4096 | 4096 |

Optimized timing: 600 calls across three repeats. Separate captured-input comparisons preserve 1,100 teacher-forced and 1,100 free-running proposal tokens against the original QPC. This is a **draft-level result**, not end-to-end acceptance, quality, or throughput. Captures/QPCs are not bundled; invalid historical SPEED placeholder averages are excluded.

Sources: `eagle4-dlm1c16-profile-active-context.json`, `eagle4-dlm-active-context-parity.json`, and the November 12 acceptance report. Sanitized summary: `results/draft_active_span_20261112.json`.

## HumanEval generation gate — December 2, 2026

Qwen3.8-27B/EAGLE-4, target/draft each 4 devices × 8 cores, greedy/non-thinking, 4K context, prefill 128, seven proposals, 128 output tokens/task, two 32-token warmups. Independent baseline: different physical group, same target QPC/allocation.

**Partial strict-parity failure:** target-only completed 164 tasks; speculation attempted 84, with 83 exact matches before HumanEval/83 diverged at output index 86. Full speculative correctness did not pass. Programs were not executed; no pass@1 was measured.

| Measurement | Scope | Value |
| --- | --- | ---: |
| Target-only decode | All 164 tasks | 10.402 output tok/s |
| Target-only decode | Matched passing prefix | 10.406 output tok/s |
| EAGLE-4 decode | Same 83-task passing prefix | 32.798 output tok/s |
| Ratio vs same-QPC greedy | Partial only | 3.152× |
| Historical unoptimized EAGLE | Same prefix, archived run | 19.027 output tok/s |
| Ratio vs historical EAGLE | Partial, historical | 1.724× |
| Sequential draft step | Host wall time, passing prefix | 2.605 ms |
| Draft call rate | Not committed-output rate | 383.9 calls/s |
| Target verification + replay | Host wall time, passing prefix | 101.637 ms/round |

Decode excludes prefill, warmup, QPC loading, cache resets, and reference generation. Archived draft: `all_positions` with active spans, not a fresh compile of cleaned code or newer `last_valid`.

**The partial 3.152× ratio is not a validated full-suite/general speedup.** Draft calls/s, target rounds/s, verified positions/s, and committed output tok/s are different metrics. Full-checkpoint parity remains unresolved.

Source: December 2 `RESULTS.json`; sanitized record: `results/humaneval_20261202.json`.

## Fresh offline validation — December 3, 2026

All 456 selected tests passed: 159 EAGLE/example tests, 198 adjacent transform regressions, and 99 Qwen target/cache regressions. Five CLI help checks passed. New EAGLE code passed lint; shared files introduced no lint findings versus the upstream base. Dependency pins were retained unchanged. These checks use tiny fixtures and mocked sessions, not full checkpoints or AI100 execution. See `results/validation_20261203.json`.

## Reproduction boundary

`EAGLE4.md` supplies fresh compilation, inference, offline tests, and strict HumanEval commands. Historical reproduction additionally requires checkpoint revisions, captures, original ONNX/QPCs, compile plans, and SDK/runtime versions. Summary JSON alone does not permit bit-identical reproduction.
