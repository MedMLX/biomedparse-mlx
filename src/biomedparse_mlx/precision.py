"""Explicit precision policies and bfloat16/float32 autocast layer boundaries."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import mlx.core as mx
import mlx.nn as nn
from medmlx_core import runtime as core_runtime
from medmlx_core.errors import InvalidInputError
from medmlx_core.precision_tiers import (
    Precision,
    cast_visual_input,
    check_matmul_precision,
    copy_layer,
    precision_layers,
    request_precision,
)
from medmlx_core.typing import MlxRuntime

from biomedparse_mlx.backbone import FocalBlock
from biomedparse_mlx.layers import Attention
from biomedparse_mlx.mlx_types import unflatten_parameters
from biomedparse_mlx.pixel_decoder import NormalizedConv

if TYPE_CHECKING:
    from biomedparse_mlx.model import BioMedParse

__all__ = [
    "apply_cache_limit",
    "apply_precision_policy",
    "cast_visual_input",
    "check_matmul_precision",
    "request_precision",
]

_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_GIB = 1 << 30
_MIB = 1 << 20
_applied_cache_key: tuple[int, str | None] | None = None


@runtime_checkable
class _CacheLimitRuntime(Protocol):
    def apply_default_cache_limit(self, mx: MlxRuntime | None = None) -> int | None: ...


def apply_cache_limit(runtime: MlxRuntime) -> int | None:
    """Apply medmlx-core's default MLX cache limit, with a bounded fallback on core <0.3.8."""
    global _applied_cache_key
    raw = os.environ.get(_CACHE_LIMIT_ENV)
    key = (id(runtime), raw)
    if key == _applied_cache_key:
        return None
    if isinstance(core_runtime, _CacheLimitRuntime):
        limit = core_runtime.apply_default_cache_limit(runtime)
        _applied_cache_key = key
        return limit
    if raw is not None and raw.strip():
        text = raw.strip().casefold()
        if text in {"off", "unlimited", "none"}:
            _applied_cache_key = key
            return None
        if not (text.isascii() and text.isdigit()):
            raise InvalidInputError(
                f"{_CACHE_LIMIT_ENV} must be a non-negative integer (MiB) or "
                f"'unlimited'; got {raw!r}"
            )
        target = int(text) * _MIB
    else:
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, OSError, ValueError):
            total = 0
        if total <= 0:
            target = _GIB
        elif total <= 24 * _GIB:
            target = 512 * _MIB
        elif total <= 48 * _GIB:
            target = _GIB
        else:
            target = 2 * _GIB
    runtime.set_cache_limit(target)
    _applied_cache_key = key
    return target


def apply_precision_policy(model: BioMedParse, precision: Precision) -> None:
    """Apply ``precision`` to ``model`` in place after weights are loaded.

    ``"source-fp32"`` and ``"tf32"`` retain FP32 weights and standard MLX layers.
    ``"fast-bf16"`` casts backbone and decoder projections and 2-D convolutions
    to bfloat16 while retaining LayerNorm, GroupNorm, the 9x9 float32 depthwise
    kernel, the language encoder, and the final mask/existence projections in
    float32.
    """
    model.set_dtype(mx.float32)
    bf16 = precision == "fast-bf16"

    predictor = model.sem_seg_head.predictor
    fp32_ids: set[int] = {
        id(child) for _, child in predictor.language_encoder.named_modules()
    }
    fp32_ids.add(id(predictor.classifier))
    fp32_ids.add(id(predictor.mask_embed.layers[-1]))

    layers = precision_layers()
    implementations: dict[type[nn.Module], type[nn.Module]] = {
        nn.Linear: cast(type[nn.Module], layers.linear),
        nn.Conv2d: cast(type[nn.Module], layers.conv2d),
        nn.LayerNorm: cast(type[nn.Module], layers.layer_norm),
        nn.GroupNorm: cast(type[nn.Module], layers.group_norm),
    }
    if not bf16:
        implementations = {value: key for key, value in implementations.items()}

    replacements: list[tuple[str, nn.Module]] = []
    compilable: list[FocalBlock] = []
    for name, module in model.named_modules():
        if isinstance(module, FocalBlock):
            compilable.append(module)
        if id(module) in fp32_ids:
            continue
        if isinstance(module, NormalizedConv):
            if bf16:
                module.weight = module.weight.astype(mx.bfloat16)
            continue
        if isinstance(module, Attention):
            if bf16:
                module.in_proj_weight = module.in_proj_weight.astype(mx.bfloat16)
                module.in_proj_bias = module.in_proj_bias.astype(mx.bfloat16)
            continue
        if bf16 and isinstance(module, nn.Conv2d) and module.weight.shape[1] > 7:
            # 9x9 depthwise convolutions use a float32-only Metal kernel.
            continue
        implementation = implementations.get(type(module))
        replacement = copy_layer(module, implementation) if implementation else module
        if bf16 and isinstance(replacement, (nn.Linear, nn.Conv2d)):
            replacement.set_dtype(mx.bfloat16)
        if replacement is not module:
            replacements.append((name, replacement))

    if replacements:
        model.update_modules(cast(dict[str, object], unflatten_parameters(replacements)))

    for module in compilable:
        module.recompile()
    model.precision = precision
