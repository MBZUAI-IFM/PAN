"""Shim that exposes flash-attention v3's top-level `flash_attn_interface`
module by delegating to the locally-installed flash-attn v2 implementation.

v2 returns `attn_output` directly while v3 returns `(attn_output, lse)`. Code
that targets v3 (e.g. `out, _ = flash_attn_varlen_func(...)`) needs the tuple
shape, so we wrap accordingly.
"""
from flash_attn.flash_attn_interface import (
    flash_attn_func as _v2_flash_attn_func,
    flash_attn_varlen_func as _v2_flash_attn_varlen_func,
)


def flash_attn_func(*args, **kwargs):
    out = _v2_flash_attn_func(*args, **kwargs)
    return out, None


def flash_attn_varlen_func(*args, **kwargs):
    out = _v2_flash_attn_varlen_func(*args, **kwargs)
    return out, None
