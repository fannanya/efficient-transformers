"""Depth-batched tree kernels that never commit speculative recurrent states."""

import torch
from torch.nn import functional

from QEfficient.blocking.attention_blocking import recurrent_gdn_decode_forward
from QEfficient.customop import ctx_scatter_cb


def gather_tree_parents(states, parents):
    offsets = torch.arange(states.shape[0], device=states.device)[:, None] * states.shape[1]
    indices = (parents + offsets).reshape(-1)
    selected = states.flatten(0, 1).index_select(0, indices)
    return selected.reshape(*parents.shape, *states.shape[2:])


def tree_recurrent_gdn(query, key, value, decay, beta, state, positions, parents):
    """Fork the native one-token update by depth; retain only one frontier of states."""
    batch_size, _, num_heads, key_dim = query.shape
    depth, width = parents.shape[1:]
    value_dim = value.shape[-1]
    frontier = state[:, None].expand(-1, width, -1, -1, -1)
    outputs = []
    for level in range(depth):
        start = level * width
        stop = start + width
        if level:
            frontier = gather_tree_parents(frontier, parents[:, level])
        parent_state = frontier
        output, updated = recurrent_gdn_decode_forward(
            query[:, start:stop].reshape(batch_size * width, 1, num_heads, key_dim),
            key[:, start:stop].reshape(batch_size * width, 1, num_heads, key_dim),
            value[:, start:stop].reshape(batch_size * width, 1, num_heads, value_dim),
            decay[:, start:stop].reshape(batch_size * width, 1, num_heads),
            beta[:, start:stop].reshape(batch_size * width, 1, num_heads),
            frontier.reshape(batch_size * width, num_heads, key_dim, value_dim),
        )
        valid = positions[:, start:stop] >= 0
        output = output.reshape(batch_size, width, num_heads, value_dim)
        frontier = torch.where(
            valid[:, :, None, None, None],
            updated.reshape_as(frontier),
            parent_state,
        )
        outputs.append(torch.where(valid[:, :, None, None], output, torch.zeros_like(output)))
    return torch.cat(outputs, dim=1), state


def tree_causal_conv(hidden, state, weight, positions, parents, bias=None):
    """Apply each convolution to its actual parent window, not the preceding sibling."""
    batch_size, channels, _ = hidden.shape
    depth, width = parents.shape[1:]
    flat_state = state.reshape(batch_size, channels, -1)
    frontier = flat_state[:, None].expand(-1, width, -1, -1)
    outputs = []
    for level in range(depth):
        start = level * width
        stop = start + width
        if level:
            frontier = gather_tree_parents(frontier, parents[:, level])
        parent_state = frontier
        token = hidden[:, :, start:stop].transpose(1, 2)
        window = torch.cat([frontier[..., 1:], token[..., None]], dim=-1)
        output = (window * weight[None, None]).sum(dim=-1)
        if bias is not None:
            output = output + bias[None, None]
        output = functional.silu(output).to(hidden.dtype)
        valid = positions[:, start:stop] >= 0
        frontier = torch.where(valid[:, :, None, None], window, parent_state)
        outputs.append(torch.where(valid[:, :, None], output, torch.zeros_like(output)).transpose(1, 2))
    return torch.cat(outputs, dim=-1), state


def scatter_committed_prefix(cache, positions, updates):
    """Update chronological prefix KV without letting padding corrupt position zero."""
    valid = positions >= 0
    zero_rows = valid & (positions == 0)
    zero_index = zero_rows.to(torch.int64).argmax(dim=-1)[:, None, None, None]
    zero_update = updates.gather(2, zero_index.expand(-1, updates.shape[1], 1, updates.shape[3]))
    zero_value = torch.where(zero_rows.any(dim=-1)[:, None, None, None], zero_update, cache[:, :, :1])
    values = torch.where(valid[:, None, :, None], updates, zero_value.expand_as(updates))
    batch_index = torch.arange(positions.shape[0], device=positions.device)[:, None]
    return ctx_scatter_cb(cache, batch_index, positions.clamp_min(0), values)


def tree_attention(query, key, value, positions, past_key, past_value, ancestors, scaling, groups):
    """Keep canonical prefix KV contiguous and attend to transient ancestor-only tree KV."""
    node_count = ancestors.shape[-1]
    prefix_positions = positions[:, :-node_count]
    tree_positions = positions[:, -node_count:]
    prefix_key = scatter_committed_prefix(past_key, prefix_positions, key[:, :, :-node_count])
    prefix_value = scatter_committed_prefix(past_value, prefix_positions, value[:, :, :-node_count])
    cache_positions = torch.arange(past_key.shape[2], device=positions.device)[None, None]
    limits = torch.cat([prefix_positions, (tree_positions[:, :1] - 1).expand_as(tree_positions)], dim=-1)
    main_mask = (cache_positions <= limits.unsqueeze(-1)) & (positions.unsqueeze(-1) >= 0)
    local_mask = ancestors.bool() & (tree_positions[:, :, None] >= 0) & (tree_positions[:, None, :] >= 0)
    local_mask = torch.cat(
        [
            torch.zeros(
                positions.shape[0], prefix_positions.shape[1], node_count, dtype=torch.bool, device=positions.device
            ),
            local_mask,
        ],
        dim=1,
    )
    main_key = prefix_key.repeat_interleave(groups, dim=1)
    main_value = prefix_value.repeat_interleave(groups, dim=1)
    local_key = key[:, :, -node_count:].repeat_interleave(groups, dim=1)
    local_value = value[:, :, -node_count:].repeat_interleave(groups, dim=1)
    main_scores = (query.float() @ main_key.float().transpose(-1, -2)) * scaling
    local_scores = (query.float() @ local_key.float().transpose(-1, -2)) * scaling
    probabilities = functional.softmax(
        torch.cat(
            [
                main_scores.masked_fill(~main_mask[:, None], -10000.0),
                local_scores.masked_fill(~local_mask[:, None], -10000.0),
            ],
            dim=-1,
        ),
        dim=-1,
    ).to(value.dtype)
    output = (
        probabilities[..., : past_key.shape[2]] @ main_value + probabilities[..., past_key.shape[2] :] @ local_value
    )
    output = torch.where(positions[:, None, :, None] >= 0, output, torch.zeros_like(output))
    return output, prefix_key, prefix_value
