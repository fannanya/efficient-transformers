"""Experimental DFlash2 tree runner; normal inference remains the default entry-point path."""

from transformers import AutoConfig, AutoTokenizer

from examples.performance.dflash.utils import HostSelector, load_spd_sessions
from QEfficient.generation.dflash_tree_generation import DFlashTreeConfig, run_dflash_tree_sessions


def run_tree_example(args, target_repo, draft_repo, target_config, draft_config):
    if target_config.model_type != "qwen3_5" or "DFlash2DraftModel" not in (draft_config.architectures or []):
        raise ValueError("Experimental trees require a dense Qwen3.5 hybrid target and a DFlash2 checkpoint.")
    if not args.tlm_qpc or not args.dlm_qpc:
        raise ValueError(
            "--tree requires explicitly supplied tree TLM and DFlash2 DLM QPCs; normal TLM QPCs are unsafe."
        )
    if args.disagg_tlm or args.tlm_prefill_qpc or args.tlm_prefill_devices:
        raise ValueError("Experimental trees require one shape-specialized target QPC owning all retained states.")
    config = DFlashTreeConfig.from_model_config(draft_config, width=args.tree_width)
    tokenizer = AutoTokenizer.from_pretrained(target_repo, token=args.hf_token)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        **({} if args.enable_thinking is None else {"enable_thinking": args.enable_thinking}),
    )
    input_ids = tokenizer(prompt, return_tensors="np")["input_ids"]
    selector_repo = args.selector_checkpoint or draft_repo
    if args.selector_checkpoint:
        selector_config = AutoConfig.from_pretrained(selector_repo, token=args.hf_token, trust_remote_code=True)
        if selector_config.dflash_config != draft_config.dflash_config:
            raise ValueError("The selector checkpoint configuration must match the compiled DFlash2 draft.")
    selector = HostSelector.from_checkpoint(selector_repo, config.top_k)
    draft, target = load_spd_sessions(args.tlm_qpc, args.dlm_qpc, args.tlm_devices, args.dlm_devices)
    eos_ids = tokenizer.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    try:
        metrics = run_dflash_tree_sessions(
            input_ids,
            target=target,
            draft=draft,
            selector=selector,
            config=config,
            prefill_length=args.prefill_seq_len,
            context_length=args.ctx_len,
            mask_token_id=draft_config.dflash_config["mask_token_id"],
            hidden_size=draft_config.hidden_size,
            generation_length=args.generation_len,
            eos_token_ids=[token for token in eos_ids if token is not None],
            max_iterations=args.iteration,
        )
    finally:
        draft.deactivate()
        target.deactivate()
    print(tokenizer.decode(metrics.generated_ids, skip_special_tokens=True))
    rounds = metrics.num_total_iters
    print(f"Tree: {config.node_count} physical slots; maximum depth {config.block_size}; shortlist K={config.top_k}")
    print(f"Acceptance: {metrics.acceptance_rate():.3f} drafts + 1 target token per verification round")
    print(f"Target verification/replay: {1000 * metrics.tlm_verify_time / rounds if rounds else 0:.3f} ms/round")
    calls = metrics.draft_call_count
    print(f"Draft device-plus-host call: {1000 * metrics.dlm_decode_time / calls if calls else 0:.3f} ms/block")
    speed = metrics.total_generated_tokens / metrics.decode_wall_time if rounds and metrics.decode_wall_time else 0
    print(f"Committed decode including tree building: {speed:.3f} tokens/s; {rounds} decode rounds")
    if not rounds:
        print("No decode rounds: this output is not acceptance or throughput evidence.")
