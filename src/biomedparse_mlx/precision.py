"""Explicit precision policies and bfloat16/float32 autocast layer boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import mlx.core as mx
import mlx.nn as nn

from biomedparse_mlx.backbone import FocalBlock
from biomedparse_mlx.layers import Attention
from biomedparse_mlx.mlx_types import unflatten_parameters
from biomedparse_mlx.ontology import Precision
from biomedparse_mlx.pixel_decoder import NormalizedConv

if TYPE_CHECKING:
    from biomedparse_mlx.model import BioMedParse


class AutocastLinear(nn.Linear):
    """Linear layer that casts its input to the weight dtype before projection."""

    def __call__(self, x: mx.array) -> mx.array:
        """Cast ``x`` to the weight dtype before the linear product."""
        if x.dtype != self.weight.dtype:
            x = x.astype(self.weight.dtype)
        return super().__call__(x)


class AutocastConv2d(nn.Conv2d):
    """2-D convolution layer that casts its input to the weight dtype."""

    def __call__(self, x: mx.array) -> mx.array:
        """Cast ``x`` to the weight dtype before convolution."""
        if x.dtype != self.weight.dtype:
            x = x.astype(self.weight.dtype)
        return super().__call__(x)


class Float32LayerNorm(nn.LayerNorm):
    """Layer normalization evaluated in float32."""

    def __call__(self, x: mx.array) -> mx.array:
        """Cast ``x`` to float32 before layer normalization."""
        if x.dtype != mx.float32:
            x = x.astype(mx.float32)
        return super().__call__(x)


class Float32GroupNorm(nn.GroupNorm):
    """Group normalization evaluated in float32."""

    def __call__(self, x: mx.array) -> mx.array:
        """Cast ``x`` to float32 before group normalization."""
        if x.dtype != mx.float32:
            x = x.astype(mx.float32)
        return super().__call__(x)


def _copy_layer[T: nn.Module](source: T, implementation: type[T]) -> T:
    """Copy a flat MLX layer's state without altering its parameter tree paths."""
    result = implementation.__new__(implementation)
    dict[str, object].update(cast(dict[str, object], result), cast(dict[str, object], source))
    vars(result).update(vars(source))
    return result


def _reduced_float32_matmul() -> bool:
    # 1 + 2**-15 needs 16 mantissa bits and TF32 keeps 10, so a reduced product
    # rounds it to 1. MLX takes the reduced path from 2x2 upward.
    value = mx.full((2, 2), 1.0 + 2.0**-15, dtype=mx.float32)
    product = mx.matmul(value, mx.ones((2, 2), dtype=mx.float32))
    return product[0, 0].item() != 2.0 + 2.0**-14


def request_precision(precision: Precision) -> None:
    """Request MLX TF32 float32 products when ``precision`` is ``"tf32"``."""
    from medmlx_core.runtime import request_tf32

    if precision == "tf32":
        request_tf32(True)


def check_matmul_precision(precision: Precision) -> None:
    """Require the process-wide float32 product mode to match ``precision``.

    Raises:
        InvalidInputError: ``precision="tf32"`` cannot be activated, or a
            non-TF32 precision was requested in a process already locked to TF32.
    """
    from medmlx_core.errors import InvalidInputError
    from medmlx_core.runtime import require_tf32

    if precision == "tf32":
        require_tf32()
        return
    if _reduced_float32_matmul():
        raise InvalidInputError(
            f"precision={precision!r} requires full float32 products, but this process "
            "runs them in TF32 (MLX_ENABLE_TF32=1). Pass precision='tf32', or "
            "start a new process without MLX_ENABLE_TF32=1."
        )


def cast_visual_input(images: mx.array, precision: Precision) -> mx.array:
    """Cast normalized visual input to the backbone compute dtype once at entry."""
    if precision == "fast-bf16" and images.dtype != mx.bfloat16:
        return images.astype(mx.bfloat16)
    return images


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

    implementations: dict[type[nn.Module], type[nn.Module]] = {
        nn.Linear: AutocastLinear,
        nn.Conv2d: AutocastConv2d,
        nn.LayerNorm: Float32LayerNorm,
        nn.GroupNorm: Float32GroupNorm,
    }
    if not bf16:
        implementations = {value: key for key, value in implementations.items()}

    replacements: list[tuple[str, nn.Module]] = []
    focal_blocks: list[FocalBlock] = []
    for name, module in model.named_modules():
        if isinstance(module, FocalBlock):
            focal_blocks.append(module)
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
        replacement = _copy_layer(module, implementation) if implementation else module
        if bf16 and isinstance(replacement, (nn.Linear, nn.Conv2d)):
            replacement.set_dtype(mx.bfloat16)
        if replacement is not module:
            replacements.append((name, replacement))

    if replacements:
        model.update_modules(cast(dict[str, object], unflatten_parameters(replacements)))

    for block in focal_blocks:
        block.recompile()
    model.precision = precision
