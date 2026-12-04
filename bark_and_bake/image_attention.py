# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Keep full spatial attention while bounding the ROCm math fallback workspace."""

from functools import wraps


def bounded_attention(native, *, max_workspace=192 * 1024**2):
    """Diffusers Z-Image uses [batch, sequence, heads, channels] attention."""
    @wraps(native)
    def dispatch(query, key, value, attn_mask=None, dropout_p=0., is_causal=False, **kwargs):
        batch, queries, heads, _ = query.shape
        # SDPA's math path can materialize the logits and softmax in FP32.
        # Every query still attends to every key; only the query axis is partitioned.
        bytes_per_query = 8 * batch * heads * key.shape[1]
        chunk = max(1, max_workspace // bytes_per_query)
        if queries <= chunk or is_causal or dropout_p or kwargs.get("parallel_config") is not None:
            return native(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)

        result = query.new_empty((batch, queries, heads, value.shape[-1]))
        for start in range(0, queries, chunk):
            end = min(start + chunk, queries)
            mask = attn_mask
            if mask is not None and mask.ndim >= 3 and mask.shape[-2] == queries:
                mask = mask[..., start:end, :]
            result[:, start:end] = native(query[:, start:end], key, value, attn_mask=mask, **kwargs)
        return result

    return dispatch


def install_z_image_attention():
    # Only this isolated image worker uses the adapter; mesh engines and other
    # pipelines continue to use their original attention implementations.
    from diffusers.models.transformers import transformer_z_image

    transformer_z_image.dispatch_attention_fn = bounded_attention(transformer_z_image.dispatch_attention_fn)
