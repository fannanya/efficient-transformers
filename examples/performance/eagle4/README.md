# EAGLE-4 examples

Start with `basic_inference_text.py`: compile/reuse QPCs, validate configuration, and run text speculation with same-QPC greedy checking enabled by default.

```bash
python -m examples.performance.eagle4.basic_inference_text --help
```

Helpers live in `utils.py`; `eagle4.py` retains the advanced CLI. `humaneval.py` supplies strict generation/parity benchmarking. `optimize_qpc.py`, `qpc_optimization.py`, and `profile_draft.py` are separate advanced draft tools. See [EAGLE4.md](../../../EAGLE4.md) for complete commands and [EAGLE4_RESULTS.md](../../../EAGLE4_RESULTS.md) for scoped results and known parity failures.
