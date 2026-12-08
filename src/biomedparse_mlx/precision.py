"""Explicit precision policies and bfloat16/float32 autocast layer boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import mlx.core as mx
import mlx.nn as nn
from medmlx_core.precision_tiers import (
    Precision,
    cast_visual_input,
    check_matmul_precision,
    copy_layer,
    precision_layers,
    request_precision,
)

from biomedparse_mlx.backbone import FocalBlock
from biomedparse_mlx.decoder import BoltzFormer
from biomedparse_mlx.layers import Attention
from biomedparse_mlx.mlx_types import unflatten_parameters
from biomedparse_mlx.pixel_decoder import NormalizedConv, PixelDecoder
from biomedparse_mlx.text import LanguageEncoder

if TYPE_CHECKING:
    from biomedparse_mlx.model import BioMedParse

__all__ = [
    "apply_precision_policy",
    "cast_visual_input",
    "check_matmul_precision",
    "request_precision",
]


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
    compilable: list[FocalBlock | PixelDecoder | LanguageEncoder | BoltzFormer] = []
    for name, module in model.named_modules():
        if isinstance(module, (FocalBlock, PixelDecoder, LanguageEncoder, BoltzFormer)):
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
