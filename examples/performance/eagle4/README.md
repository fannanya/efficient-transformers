# EAGLE-4 normal argmax inference

This example ports the dense, single-layer EAGLE-4 draft to the Qwen3.5
target/replay implementation in PR #1519. It does not train or modify checkpoints,
implement diffusion, or enable tree attention. The local `Qwen3.8-27B` checkpoint
name is a label: its config selects the Qwen3.5 hybrid architecture.

## What runs where

- The target owns the draft's **pre-FC normalization and unscaled FC projection**.
  The draft's decoder and final output norms remain on the draft.
- The draft preserves the checkpoint's low-rank candidate shortlist and exact
  rescoring within that shortlist, returning one argmax token rather than logits.
- `--num-draft-tokens 7` means seven sequential proposals plus one target root:
  **eight verification positions**, not 128 proposals.
- `--prefill-seq-len 128` is the padded prompt/initial draft-extension shape.
  Decode draft shapes are one token and an extension of up to eight tokens.
- The Qwen hybrid target uses the PR's two-block fused replay input: with a block
  size of eight, decode input has 16 slots, including the previous accepted block
  and padding. This is not 16 new proposals.

## Compile fresh 4×8 target and 4×8 draft QPCs

Run from the repository root with its compatible environment activated. Use
local checkpoint paths or already-cached repositories; set `HF_HUB_CACHE` to the
existing cache. The names below are local labels, not promised Hub identifiers.
The compiler and runtime require the QAIC SDK; do not reset or reclaim devices.

```bash
export TARGET=/path/to/checkpoints/Qwen3.8-27B
export DRAFT=/path/to/checkpoints/Qwen3.8-27B-EAGLE4
export BASE="$PWD/artifacts/eagle4-pr1519-4x8"
export QEFF_HOME="$PWD/artifacts/eagle4-pr1519-qeff"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python -m examples.performance.eagle4.eagle4 compile-target \
  --target "$TARGET" --draft "$DRAFT" --output "$BASE" \
  --num-devices 4 --num-cores 8 --num-draft-tokens 7 \
  --prefill-seq-len 128 --context-length 4096 --mxfp6 --mxint8-kv

python -m examples.performance.eagle4.eagle4 compile-draft \
  --draft "$DRAFT" --output "$BASE" \
  --num-devices 4 --num-cores 8 --num-draft-tokens 7 \
  --prefill-seq-len 128 --context-length 4096 --mxfp6 \
  --draft-output-mode all_positions
```

EAGLE target conv/recurrent retained state defaults to FP32; the requested
attention-KV compression stays independent. The PR's explicit
`recurrent_state_dtype` API override still takes precedence. Draft retained KV
uses FP16, with FP32 target-hidden and recurrent-hidden interface tensors.
Compilation alone does **not** establish numerical parity or performance.

## Candidate: last-valid-position head and minimal outputs

```bash
export HEAD="$PWD/artifacts/eagle4-pr1519-4x8-last-valid"
python -m examples.performance.eagle4.eagle4 compile-draft \
  --draft "$DRAFT" --output "$HEAD" \
  --num-devices 4 --num-cores 8 --num-draft-tokens 7 \
  --prefill-seq-len 128 --context-length 4096 --mxfp6 \
  --draft-output-mode last_valid
cp "$BASE/target.json" "$HEAD/target.json"
```

The CLI defaults **new** draft exports to `last_valid`; the baseline above
explicitly uses the legacy `all_positions` contract for a matched comparison.
The Python model/wrapper defaults remain `all_positions`. The optimized mode
selects the last non-padding decoder hidden state **before** final norm and the
unchanged low-rank/128-candidate head. The draft returns one token and one hidden
vector, without broadcasting them over discarded sequence positions.

All decoder positions and full retained KV updates remain intact. The optimization
does not change weights, shortlist size, top-k sorting, quantization, target replay
or rejection handling. FP32 hidden-output payload at hidden size 5120 becomes
20 KiB instead of 2.5 MiB for a 128-position prefill/extend or 160 KiB for an
8-position extend. Length-one autoregressive steps already have one head row;
this does not establish a single-token latency improvement.

Output mode is hashed into exports and recorded in `draft.json`. Build fresh
ONNX/QPC artifacts; do not overwrite/relabel an old QPC. Runtimes treat manifests
without `output_mode` as legacy `all_positions`, and validate returned shapes.
Compilation rejects graphs with a different output contract. Every call must have
at least one valid `position_ids` entry. Padding never selects the final padded
slot instead of the last valid slot.

## Candidate: active attention spans without discarding KV

```bash
export OPT="$PWD/artifacts/eagle4-pr1519-4x8-active"
python -m examples.performance.eagle4.optimize_qpc \
  --source "$HEAD" --role draft --output "$OPT" \
  --tmpdir "$PWD/artifacts/eagle4-compiler-tmp" \
  --context-scatter --attention-context-lengths 128 256 512 1024 2048 4096
cp "$BASE/target.json" "$OPT/target.json"
```

This replays the archived native compiler command, preserving device allocation,
custom IO, precision and partitioning flags. Scheduling (`--mos`, `--ols`) and
projection fusion (`--fuse-qkv`, `--fuse-mlp`) are separate opt-in candidates, not
automatically faster choices. Existing output directories are rejected.

Retained `ctx_len` remains 4096. Only the attended span (`attn_ctx`) changes;
the runtime supplies `key_positions` and chooses the smallest configured span
covering the valid absolute positions. Masking excludes padding and speculative
suffixes. This is **not** KV puncturing, sliding-window eviction or prompt-length
inflation. Active-context compilation requires a graph exported or rewritten
with `key_positions`. Tree QPC metadata is rejected by this normal-only optimizer.
The target's existing attention/recurrent-state replay protocol is unchanged.

## HumanEval parity before performance claims

Use the complete 164-task source dataset. The runner never executes generated
programs; this is a generation/parity benchmark, not a HumanEval pass@1 result.
Choose idle, disjoint device groups matching the QPCs; 4×8 uses four devices with
eight cores each, for each of the target and draft.

```bash
export DATASET=/path/to/HumanEval.jsonl.gz
export GREEDY="$PWD/artifacts/eagle4-pr1519-greedy"
python -m examples.performance.eagle4.humaneval \
  --mode same-qpc-greedy --target "$TARGET" --draft "$DRAFT" \
  --dataset "$DATASET" --qpcs "$BASE" --output "$GREEDY" \
  --limit 164 --max-new-tokens 512 --warmup-runs 2 \
  --target-devices 0,1,2,3 --draft-devices 4,5,6,7

python -m examples.performance.eagle4.humaneval \
  --mode spd --target "$TARGET" --draft "$DRAFT" \
  --dataset "$DATASET" --qpcs "$HEAD" \
  --output "$PWD/artifacts/eagle4-pr1519-spd-last-valid" \
  --limit 164 --max-new-tokens 512 --warmup-runs 2 --draft-depth 7 \
  --target-devices 0,1,2,3 --draft-devices 4,5,6,7 \
  --check-every 1 --require-output-parity \
  --reference-samples "$GREEDY/samples.jsonl"
```

Repeat the SPD command with `--qpcs "$BASE"` and a new output directory for the
unoptimized comparison. The optional active-span combination uses `--qpcs "$OPT"`
and another new output directory. Keep target QPC, device allocation, prompts, token
budget, precision and warmups identical. The runner records committed-output
throughput, separate target/draft timings, weighted draft acceptance and the
first divergent token; it fails immediately if strict parity fails.

`acceptance_length_including_target` is **1 + accepted draft tokens per round**.
For example, 1.12 means about 0.12 accepted draft tokens per round, not 1.12 draft
tokens. Initial prefill output is excluded from decode throughput.

## Validation boundary

### Eight-token draft-only diagnostic

`profile_draft` runs eight **sequential** one-token draft steps without graph
unrolling or a target session. Supply captured real prefill/recurrent inputs and
an archived native compile plan. Every warmup and measured trial restores the
same captured prefix, so warmup does not lengthen the measured context. QPC load,
cache initialization, prefill, warmup and SDK stats collection are outside the
timed region. All eight token IDs are recorded and identical-prefix repeats must
agree. Use a new output file for every run.
One-token output buffers are prebound outside the timed region, excluding
prefill-to-decode output rebinding without adding an unmeasured warmup token to
the restored prefix.

```bash
python -m examples.performance.eagle4.profile_draft \
  --artifact-root /path/to/artifact-root \
  --manifest /path/to/draft.json --compile-plan /path/to/compile-plan.json \
  --inputs /path/to/captured-draft-inputs.npz --devices 0,1,2,3 \
  --warmup-trials 5 --repeats 20 --cpu-reference \
  --output /path/to/new-eight-token-result.json
```

The runner refuses activation unless all selected devices are Ready, have all
16 NSPs free and have no active networks; it never resets a device. Device/core
allocation must match the manifest/compile plan. `--driver-profiling` requests the
legacy SDK program stats and `--host-stages` measures individual SDK call wall
times. Run these as a separate diagnostic from the uninstrumented baseline.
If the SDK does not return eight valid samples, the result records the error
instead of inventing device timing.
Driver execution stats include transfers, and `waitForCompletion` is not pure
device computation. Pure-device and operator timings remain unavailable unless
the installed SDK and compiled QPC support the required instrumentation.

`--cpu-reference` compares the eight tokens to the FP32 checkpoint draft using
the same captured inputs. A quantized QPC is not an identical-precision CPU
reference; results record exact match or mismatch without claiming acceptance.
This is an EAGLE-only diagnostic, not a matched Llama benchmark or fresh-QPC
validation merely because an archived manifest was supplied. A Llama comparison
requires its actual checkpoint/QPC and matching precision, valid context,
device/core allocation, warmup policy and timing boundary. Do not treat the
reported 327 tokens/s reference as a controlled comparison without those details.

The unit tests exercise reference attention, strict checkpoint structure,
PyTorch/ORT draft parity, target HF/PyTorch/ORT replay at widths 1, 2, 4 and 8,
retained-state precision, buffer reuse and the strict benchmark failure gate.
Last-valid-mode regressions also compare tokens, recurrent hidden states and
full retained caches against per-position mode, including padding, batch-specific
last positions, dynamic sequence lengths 1/8/128, chunk boundaries, rollback,
graph rewrites, export hashes and tiny hybrid-target acceptance histories.
They use tiny models and mocked compiler/device adapters where appropriate;
they are not large-checkpoint AI100 or GPU parity results.

Historical measurements from the old EAGLE workspace are not measurements of
this PR port. That run failed same-QPC parity at `HumanEval/83`; target-only
teacher forcing also reproduced block-width-dependent divergence. This port
does not claim to fix that numerical issue. Rebuild from this checkout and pass
the full on-device gate before reporting acceptance or speed improvements.

Tree attention is deferred. The local 27B target already includes linear/GDN
layers (48 linear-attention and 16 full-attention layers), so any future tree
path must verify their branch-state commit/rollback
contract in addition to the SPD verifier's attention-KV pruning contract.
The Qwen wrapper's `tree` chunk solver solves the gated-delta algebra; its name
does not establish support for a speculative token tree. This port preserves
the existing linear `cache_commit`/fused-replay interface.
