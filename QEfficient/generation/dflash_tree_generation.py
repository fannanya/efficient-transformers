"""Bounded DFlash2 proposal trees with the normal bigram-greedy path preserved."""

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DFlashTreeConfig:
    block_size: int
    top_k: int
    width: int

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in (self.block_size, self.top_k, self.width)):
            raise ValueError("Tree dimensions must be positive integers.")
        if self.block_size < 2 or self.width > self.top_k:
            raise ValueError("Tree requires a root plus candidates and width no greater than selector top-k.")

    @property
    def node_count(self):
        return self.block_size * self.width

    @classmethod
    def from_model_config(cls, config, *, width=None):
        values = config.dflash_config
        top_k = values.get("selector_top_k")
        if top_k is None:
            raise ValueError("This tree path requires a DFlash2 checkpoint with selector_top_k.")
        return cls(values["block_size"], top_k, top_k if width is None else width)


@dataclass
class DFlashProposalTree:
    config: DFlashTreeConfig
    tokens: np.ndarray
    parents: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        shape = (self.config.block_size, self.config.width)
        if self.tokens.shape != shape or self.parents.shape != shape or self.valid.shape != shape:
            raise ValueError("Tree tokens, parents and validity must match the fixed depth-by-width layout.")
        if self.tokens.dtype.kind not in "iu" or self.parents.dtype.kind not in "iu" or self.valid.dtype != np.bool_:
            raise ValueError("Tree tokens and parents must be integers, with boolean validity.")
        if not self.valid[0, 0] or self.valid[0, 1:].any() or np.any(self.tokens < 0):
            raise ValueError("The tree must have one valid root in physical slot zero and nonnegative tokens.")
        if np.any(self.parents < 0) or np.any(self.parents >= self.config.width):
            raise ValueError("Tree parents must index the immediately preceding frontier.")
        for level in range(1, self.config.block_size):
            if not self.valid[level - 1, self.parents[level, self.valid[level]]].all():
                raise ValueError("A valid tree node cannot descend from a padded parent.")

    def positions(self, root_position):
        depth = np.arange(self.config.block_size)[:, None]
        return np.where(self.valid, root_position + depth, -1).reshape(1, -1).astype(np.int64)

    def ancestor_mask(self):
        mask = np.zeros((self.config.node_count, self.config.node_count), dtype=bool)
        width = self.config.width
        for level, slot in np.argwhere(self.valid):
            node = level * width + slot
            mask[node, node] = True
            if level:
                parent = (level - 1) * width + self.parents[level, slot]
                mask[node] |= mask[parent]
        return mask[None]

    def accepted_path(self, predictions):
        predictions = np.asarray(predictions).reshape(-1)
        if predictions.size != self.config.node_count:
            raise ValueError("Target predictions must preserve physical tree-node order.")
        slot = 0
        path = [0]
        for level in range(1, self.config.block_size):
            prediction = predictions[path[-1]]
            children = np.flatnonzero(
                self.valid[level] & (self.parents[level] == slot) & (self.tokens[level] == prediction)
            )
            if not children.size:
                break
            slot = int(children[0])
            path.append(level * self.config.width + slot)
        return path, int(predictions[path[-1]])


def build_dflash_tree(root, candidate_ids, unary_scores, projected, predecessor, successor, config, *, depth=None):
    """Select a fixed-width beam per depth, protecting the normal greedy chain in slot zero."""
    candidate_ids = np.asarray(candidate_ids)
    unary_scores = np.asarray(unary_scores, dtype=np.float32)
    projected = np.asarray(projected, dtype=np.float32)
    expected = (config.block_size, config.top_k)
    if candidate_ids.shape != expected or unary_scores.shape != expected:
        raise ValueError(f"Candidate IDs and scores must have shape {expected}.")
    if candidate_ids.dtype.kind not in "iu" or np.any(candidate_ids < 0):
        raise ValueError("Candidate IDs must be nonnegative integers.")
    if projected.shape[0] != config.block_size or not np.isfinite(unary_scores).all():
        raise ValueError("Selector features and scores must cover the whole block and be finite.")
    if not np.isfinite(projected).all():
        raise ValueError("Projected selector features must be finite.")
    predecessor = np.asarray(predecessor, dtype=np.float32)
    successor = np.asarray(successor, dtype=np.float32)
    if projected.ndim != 2 or predecessor.ndim != 2 or successor.ndim != 2:
        raise ValueError("Selector features and codebooks must be matrices.")
    if predecessor.shape != successor.shape or predecessor.shape[1] != projected.shape[1]:
        raise ValueError("Both codebooks must match the projected selector rank.")
    if max(int(root), int(candidate_ids.max())) >= predecessor.shape[0]:
        raise ValueError("Token IDs exceed the selector codebook vocabulary.")
    if int(root) < 0:
        raise ValueError("The target root token cannot be negative.")
    levels = config.block_size if depth is None else min(config.block_size, depth + 1)
    if levels < 1:
        raise ValueError("Tree depth cannot be negative.")
    tokens = np.zeros((config.block_size, config.width), dtype=np.int64)
    parents = np.zeros_like(tokens)
    valid = np.zeros_like(tokens, dtype=bool)
    tokens[0, 0], valid[0, 0] = root, True
    beam_scores = np.full(config.width, -np.inf, dtype=np.float32)
    beam_scores[0] = 0.0
    anchor_scores = unary_scores[0] + (predecessor[root] * projected[0]) @ successor[candidate_ids[0]].T
    normal_anchor = int(candidate_ids[0, anchor_scores.argmax()])
    for level in range(1, levels):
        previous_slots = np.flatnonzero(valid[level - 1])
        predecessor_vectors = predecessor[tokens[level - 1, previous_slots]] * projected[level]
        rescored = unary_scores[level][None] + predecessor_vectors @ successor[candidate_ids[level]].T
        normal_scores = (
            unary_scores[level] + (predecessor[normal_anchor] * projected[level]) @ successor[candidate_ids[level]].T
            if level == 1
            else rescored[0]
        )
        normal_candidate = int(normal_scores.argmax())
        maximum = rescored.max(axis=1, keepdims=True)
        normalized = rescored - maximum - np.log(np.exp(rescored - maximum).sum(axis=1, keepdims=True))
        scores = beam_scores[previous_slots, None] + normalized
        selected = [normal_candidate]
        order = np.argsort(-scores.reshape(-1), kind="stable")
        selected.extend(int(index) for index in order if index != normal_candidate)
        selected = selected[: config.width]
        beam_scores.fill(-np.inf)
        for slot, index in enumerate(selected):
            parent_offset, candidate_offset = divmod(index, config.top_k)
            parents[level, slot] = previous_slots[parent_offset]
            tokens[level, slot] = candidate_ids[level, candidate_offset]
            valid[level, slot] = True
            beam_scores[slot] = scores[parent_offset, candidate_offset]
    return DFlashProposalTree(config, tokens, parents, valid)


def run_dflash_tree_sessions(
    input_ids,
    *,
    target,
    draft,
    selector,
    config,
    prefill_length,
    context_length,
    mask_token_id,
    hidden_size,
    generation_length,
    eos_token_ids=(),
    greedy=False,
    max_iterations=None,
):
    """Run a batch-one hybrid tree QPC, committing only the previously accepted chain."""
    from QEfficient.generation.dflash_generation import SpecDecodingMetrics, _format_position_ids_for_session

    input_ids = np.asarray(input_ids, dtype=np.int64)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError("DFlash tree inference requires one nonempty unpadded tokenized prompt.")
    if prefill_length < 1 or prefill_length % config.block_size or generation_length < 0:
        raise ValueError("Prefill must be a positive block multiple and generation length nonnegative.")
    if input_ids.shape[1] + generation_length + config.block_size - 1 > context_length:
        raise ValueError("Prompt and requested generation must leave one draft block of chronological KV capacity.")
    target_names = set(target.input_names)
    if not {"dflash_tree_mask", "dflash_tree_parents"} <= target_names:
        raise ValueError("--tree requires a tree target QPC; normal QPCs cannot verify recurrent branches.")
    parent_binding = target.bindings[target.binding_index_map["dflash_tree_parents"]]
    if tuple(parent_binding.dims[1:]) != (config.block_size, config.width):
        raise ValueError("Tree target QPC parent layout does not match checkpoint-derived dimensions.")
    for name in target_names:
        if name.startswith(("conv_state.", "recurrent_state.")):
            binding = target.bindings[target.binding_index_map[name]]
            if np.dtype(target.aic_to_np_dtype_mapping[binding.type]) != np.dtype(np.float32):
                raise ValueError("Experimental tree QPCs require FP32 retained convolution and Gated-DeltaNet states.")
    if max_iterations is not None and max_iterations < 1:
        raise ValueError("max_iterations must be positive.")
    if not greedy and selector.top_k != config.top_k:
        raise ValueError("The host selector and draft checkpoint must have identical shortlist sizes.")
    metrics = SpecDecodingMetrics(config.block_size)
    metrics.tree_node_capacity = config.node_count
    metrics.tree_valid_nodes = []
    metrics.host_tree_time = 0.0
    metrics.draft_call_count = 0
    if generation_length == 0:
        return metrics
    if hasattr(target, "set_buffers"):
        capacity = max(prefill_length, config.node_count)
        target.set_buffers(
            {
                name: np.zeros(
                    shape, dtype=target.aic_to_np_dtype_mapping[target.bindings[target.binding_index_map[name]].type]
                )
                for name, shape in {"logits": (1, capacity), "hidden_states": (1, capacity, hidden_size)}.items()
            }
        )
    if not greedy and hasattr(draft, "set_buffers"):
        shapes = {
            "logits": (1, config.block_size, selector.predecessor.shape[0]),
            "selector_hidden": (1, config.block_size, selector.predecessor.shape[1]),
            "candidate_ids": (1, config.block_size, config.top_k),
            "candidate_scores": (1, config.block_size, config.top_k),
        }
        draft.set_buffers(
            {
                name: np.zeros(
                    shape, dtype=draft.aic_to_np_dtype_mapping[draft.bindings[draft.binding_index_map[name]].type]
                )
                for name, shape in shapes.items()
                if name in draft.output_names
            }
        )
    eos_token_ids = set(eos_token_ids)
    empty_parents = np.zeros((1, config.block_size, config.width), dtype=np.int64)
    empty_mask = np.zeros((1, config.node_count, config.node_count), dtype=bool)
    constants = {"dflash_tree_parents": empty_parents, "dflash_tree_mask": empty_mask}
    for name in ("vision_embeds", "image_idx"):
        if name in target_names:
            binding = target.bindings[target.binding_index_map[name]]
            shape = (1, 1) if name == "image_idx" else tuple(binding.dims)
            constants[name] = np.zeros(shape, dtype=target.aic_to_np_dtype_mapping[binding.type])
    target_length = 0 if greedy else int(draft.bindings[draft.binding_index_map["target_hidden"]].dims[1])
    if not greedy and (target_length < config.block_size or target_length % config.block_size):
        raise ValueError("Draft target_hidden width must be a positive block multiple.")

    def target_call(tokens, positions, tree=None):
        feed = {**constants, "input_ids": tokens, "position_ids": _format_position_ids_for_session(target, positions)}
        if "cache_commit" in target_names:
            feed["cache_commit"] = np.array([tree is None], dtype=np.int64)
        if tree is not None:
            feed["dflash_tree_parents"] = tree.parents[None]
            feed["dflash_tree_mask"] = tree.ancestor_mask()
        return target.run(feed)

    def draft_call(root, root_position, features, positions):
        target_hidden = np.zeros((1, target_length, hidden_size), dtype=np.float32)
        target_positions = np.full((1, target_length), -1, dtype=np.int64)
        count = features.shape[1]
        target_hidden[:, :count], target_positions[:, :count] = features, positions
        noise = np.full((1, config.block_size), mask_token_id, dtype=np.int64)
        noise[0, 0] = root
        return draft.run(
            {
                "input_ids": noise,
                "position_ids": root_position + np.arange(config.block_size)[None],
                "target_hidden": target_hidden,
                "position_ids_target": target_positions,
            }
        )

    prefill_started = time.perf_counter()
    for start in range(0, input_ids.shape[1], prefill_length):
        count = min(prefill_length, input_ids.shape[1] - start)
        tokens = np.zeros((1, prefill_length), dtype=np.int64)
        positions = np.full_like(tokens, -1)
        tokens[:, :count] = input_ids[:, start : start + count]
        positions[:, :count] = np.arange(start, start + count)
        outputs = target_call(tokens, positions)
        features = outputs["hidden_states"][:, :prefill_length].copy()
        root = int(outputs["logits"][0, min(count, config.block_size) - 1])
        if not greedy:
            for sub_start in range(0, count, target_length):
                sub_stop = min(count, sub_start + target_length)
                final = start + sub_stop == input_ids.shape[1]
                draft_outputs = draft_call(
                    root if final else mask_token_id,
                    start + sub_stop,
                    features[:, sub_start:sub_stop],
                    positions[:, sub_start:sub_stop],
                )
    metrics.total_prefill_time = time.perf_counter() - prefill_started
    root_position = input_ids.shape[1]
    replay_tokens = np.zeros((1, config.block_size), dtype=np.int64)
    replay_positions = np.full_like(replay_tokens, -1)
    decode_started = time.perf_counter()
    while len(metrics.generated_ids) < generation_length and (
        max_iterations is None or metrics.num_total_iters < max_iterations
    ):
        remaining = generation_length - len(metrics.generated_ids)
        if root in eos_token_ids:
            metrics.generated_ids.append(root)
            metrics.generated_sources.append("tlm")
            break
        tree_started = time.perf_counter()
        if greedy:
            tokens = np.zeros((config.block_size, config.width), dtype=np.int64)
            valid = np.zeros_like(tokens, dtype=bool)
            tokens[0, 0], valid[0, 0] = root, True
            tree = DFlashProposalTree(config, tokens, empty_parents[0], valid)
        else:
            if "candidate_ids" in draft_outputs:
                candidates, unary = draft_outputs["candidate_ids"][0], draft_outputs["candidate_scores"][0]
            else:
                logits = np.asarray(draft_outputs["logits"][0], dtype=np.float32)
                candidates = np.argpartition(-logits, config.top_k - 1, axis=-1)[:, : config.top_k]
                unary = np.take_along_axis(logits, candidates, axis=-1)
            tree = build_dflash_tree(
                root,
                candidates,
                unary,
                draft_outputs["selector_hidden"][0],
                selector.predecessor,
                selector.successor,
                config,
                depth=min(config.block_size - 1, remaining - 1),
            )
        metrics.host_tree_time += time.perf_counter() - tree_started
        metrics.tree_valid_nodes.append(int(tree.valid.sum()))
        positions = tree.positions(root_position)
        verify_started = time.perf_counter()
        outputs = target_call(
            np.concatenate([replay_tokens, tree.tokens.reshape(1, -1)], axis=1),
            np.concatenate([replay_positions, positions], axis=1),
            tree,
        )
        metrics.tlm_verify_time += time.perf_counter() - verify_started
        path, root = tree.accepted_path(outputs["logits"][:, : config.node_count])
        accepted_tokens = tree.tokens.reshape(-1)[path]
        stop = next((index + 1 for index, token in enumerate(accepted_tokens) if token in eos_token_ids), len(path))
        path, accepted_tokens = path[:stop], accepted_tokens[:stop]
        metrics.generated_ids.extend(int(token) for token in accepted_tokens)
        metrics.generated_sources.extend(["tlm"] + ["dlm"] * (len(path) - 1))
        metrics.num_total_iters += 1
        metrics.acceptance_history.append(len(path) - 1)
        metrics.total_accepted_tokens += len(path) - 1
        metrics.total_rejected_tokens += max(config.block_size - len(path), 0)
        if accepted_tokens[-1] in eos_token_ids or len(metrics.generated_ids) >= generation_length:
            break
        accepted_positions = positions[:, path]
        replay_tokens.fill(0)
        replay_positions.fill(-1)
        replay_tokens[:, : len(path)] = accepted_tokens
        replay_positions[:, : len(path)] = accepted_positions
        root_position += len(path)
        if not greedy:
            draft_started = time.perf_counter()
            draft_outputs = draft_call(root, root_position, outputs["hidden_states"][:, path], accepted_positions)
            metrics.dlm_decode_time += time.perf_counter() - draft_started
            metrics.draft_call_count += 1
    metrics.decode_wall_time = time.perf_counter() - decode_started
    metrics.tlm_decode_time = metrics.tlm_verify_time
    metrics.total_generated_tokens = len(metrics.generated_ids)
    return metrics
