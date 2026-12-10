# A checkpoint entry is the model by the last word of its name, never when that word names a cache, or by PyTorch parameter names among its keys

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

A mapping of tensors is not a model by its shape alone (a cache of tensors looks the same). Lane Z6 and L23 found caches such as `kv_cache` holding `layers.0.k`, `embedding_cache` holding `emb_weight`, and `model_cache`.

## Decision

An entry names a model when the last word of its last dotted part, once a trailing `state`, `states` or `dict` is set aside (`model_state`, `model_state_dict`), is in `_MODEL_WORDS` (`model`, `ema_model`, `student_model`, `model_ema`, `teacher_net` all qualify), or the name is `state_dict` itself (Lightning's). The last word is used because it says what the entry is: `model_cache` and `weights_cache` are caches. A last word in `_CACHE_WORDS` (`cache`, `caches`) makes the entry a cache, and no key evidence overrides it. Otherwise a key that is a parameter path also marks a model: a dotted path, or a name PyTorch's own modules give their parameters and buffers (`Linear`, `Embedding` and the norms: `weight`, `bias`; `BatchNorm`: `running_*`, `num_batches_tracked`; `MultiheadAttention`: `in_proj_*`, `bias_k`, `bias_v`; pruning and weight norm: `*_orig`, `*_mask`, `weight_g`, `weight_v`; a rotary embedding's `inv_freq`), or an RNN's (`weight_ih_l0`, `bias_hh_l0`, ...: a `weight_` or `bias_` prefix, or a `_weight` or `_bias` suffix).

## Consequences

A cache whose keys look like parameters is never taken for the model. The known limits are in `_model_state`'s docstring (L23).

## Where

- sdk/src/tensorquill/data.py
