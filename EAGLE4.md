# EAGLE-4 on QEfficient / AI100

Dense autoregressive EAGLE-4 speculative decoding for Qwen3.8-27B on Qualcomm Cloud AI100. Includes the implementation, a DFlash-style text example, offline regression tests, and scoped historical results.

**Research implementation, not a validated production release.** The archived full-model HumanEval run failed same-QPC greedy parity on task 83. The 83-task passing-prefix measurements are partial, not a validated full-dataset speedup. See [Results](EAGLE4_RESULTS.md).

## Implementation

- Single-layer autoregressive draft, checkpoint-native normalization, rank-128 shortlist, and exact candidate rescoring.
- Target-side pre-FC norms and unscaled projection; decoder/output norms remain on the draft.
- Block verification and accepted-prefix replay for hybrid convolution/recurrent target state.
- Independent attention-KV compression and floating recurrent state.
- Full-context/active-span draft attention, context-scatter optimization, and strict parity gates.
- Text-only, batch-size-one, greedy decoding. No speculative-tree implementation.

## Setup

Device execution requires Linux, Python 3.12, and the Qualcomm AI100 SDK/runtime with `qaic-compile`. CPU/ONNX tests require neither checkpoints nor devices. The 27B target requires sufficient RAM, storage, compiler scratch, and accelerator capacity.

```bash
git clone https://github.com/fannanya/efficient-transformers.git
cd efficient-transformers
git switch eagle4
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,quality]'
export HF_HUB_CACHE=/path/to/your/huggingface-cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export QEFF_HOME="$PWD/.qeff-cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Dependency pins are inherited unchanged from upstream. Installation requires the configured Python/PyTorch indexes. With dependencies already installed, use `python -m pip install --no-deps -e .`. Models download into `HF_HUB_CACHE` on first load. For offline execution, supply local checkpoint directories and set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## Clean text example

```bash
python -m examples.performance.eagle4.basic_inference_text \
  --target Qwen/Qwen3.8-27B --draft EAGLE-Corp/Qwen3.8-27B-EAGLE4 \
  --tlm-devices 0,1,2,3 --dlm-devices 4,5,6,7 \
  --tlm-cores 8 --dlm-cores 8 \
  --ctx-len 4096 --prefill-seq-len 128 \
  --num-draft-tokens 7 --max-new-tokens 128 \
  --qpcs qpcs/eagle4-4x8 --output run-results/example.json \
  --prompt 'Write a Python function that adds two integers.'
```

Missing manifests are compiled automatically; matching QPCs are reused. Choose available, disjoint device groups; IDs above are examples. The runner does not reset devices or manage other workloads. Configuration changes require a new `--qpcs` directory.

Same-QPC greedy checking is **enabled by default**, stopping on mismatch. Reference generation is validation overhead, not speculative decode throughput. `--compile-only` prepares QPCs without generation; `--no-verify` is diagnostic only. The default `all_positions` output contract matches the archived benchmark. Optional `last_valid` has offline coverage, not a fresh full-model hardware result here.

For a 1-device/16-core draft, use `--dlm-devices 4 --dlm-cores 16` and a different QPC directory. Seven proposals plus one target position form an eight-position verification block; the generation budget is separate.

## Offline tests

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest \
  tests/unit_test/models/test_model_quickcheck.py \
  tests/unit_test/transforms/test_dflash_transform.py \
  -k eagle4 -q --tb=short
```

Tiny fixtures/mocked sessions cover checkpoint contracts, PyTorch/ONNX parity, precision, replay, rejection/EOS, optimizations, and the clean example. They do not replace full-checkpoint AI100 parity. December 3 validation: **456 offline tests passed** (159 EAGLE/example, 198 adjacent transform, 99 Qwen/cache regressions). Details: `results/validation_20261203.json`.

## Strict HumanEval generation benchmark

Supply all 164 HumanEval tasks as JSONL or JSONL.gz with unique `task_id` and `prompt` fields. Checkpoints, datasets, captured features, and QPCs are not bundled.

```bash
python -m examples.performance.eagle4.humaneval \
  --mode same-qpc-greedy \
  --target Qwen/Qwen3.8-27B --draft EAGLE-Corp/Qwen3.8-27B-EAGLE4 \
  --dataset /path/to/HumanEval.jsonl.gz --qpcs qpcs/eagle4-4x8 \
  --target-devices 0,1,2,3 --draft-devices 4,5,6,7 \
  --limit 164 --max-new-tokens 128 --warmup-runs 2 \
  --output run-results/humaneval-greedy

python -m examples.performance.eagle4.humaneval \
  --mode spd \
  --target Qwen/Qwen3.8-27B --draft EAGLE-Corp/Qwen3.8-27B-EAGLE4 \
  --dataset /path/to/HumanEval.jsonl.gz --qpcs qpcs/eagle4-4x8 \
  --target-devices 0,1,2,3 --draft-devices 4,5,6,7 \
  --limit 164 --max-new-tokens 128 --draft-depth 7 --warmup-runs 2 \
  --check-every 1 --require-output-parity \
  --reference-samples run-results/humaneval-greedy/samples.jsonl \
  --output run-results/humaneval-spd
```

Use new output directories and matching model/QPC, prompt, precision, allocation, budget, and warmup settings. This measures token parity, acceptance, and throughput—not program execution or pass@1. Same-QPC greedy is not a separately compiled native one-token baseline.

## Advanced tools and provenance

Use `python -m examples.performance.eagle4.eagle4 --help`, `optimize_qpc --help`, or `profile_draft --help` for advanced compilation and draft diagnostics. Optimization requires source ONNX, manifests, original compile plans, and compiler scratch; profiling requires real captured inputs. Historical measurements cannot be reproduced from summary JSON alone.

Core code is under `QEfficient/generation/eagle4_generation.py`, `QEfficient/transformers/models/eagle4_draft/`, and `QEfficient/transformers/spd/eagle4.py`. The clean example delegates compilation/inference to `examples/performance/eagle4/utils.py`.

This EAGLE-only derivative uses QEfficient base `4a71a19aac4105f94eefb800f4f92456e1ba1a67` and EAGLE code selected from local snapshot `3c9c663a`. The latest local source commit checked, `7cf321f1`, adds DFlash2 tree changes; the EAGLE implementation is unchanged. Unrelated DFlash2 tree work, private workspace files, weights, datasets, compiled binaries, and raw operational logs are excluded. The existing repository README and upstream license notices are retained.

Algorithm attribution remains with the original EAGLE-4 authors. Platform integration/optimization is by FNU Annanya, with the Qwen target/cache base contributed by Vahid Janfaza and QEfficient. AI assistance was used for packaging, cleanup, and validation. Existing license notices are retained in `LICENSE` and source files.
