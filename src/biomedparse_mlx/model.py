"""Native BioMedParse v2 inference graph; import through the lazy public runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from medmlx_core.typing import MlxRuntime

from biomedparse_mlx.backbone import FocalNet
from biomedparse_mlx.decoder import BoltzFormer
from biomedparse_mlx.mlx_types import evaluate, flatten_parameters
from biomedparse_mlx.ontology import (
    AttentionReplay,
    ModelConfig,
    Precision,
    PromptFeatures,
    SlicePrediction,
    parse_precision,
)
from biomedparse_mlx.pixel_decoder import PixelDecoder


@dataclass(frozen=True)
class EncodedImages:
    """Evaluated image features reusable with this model's unchanged weights.

    Keep one instance per image batch. Releasing it drops its feature references;
    other references can keep those buffers alive. It is bound to its encoder
    instance so features cannot silently cross models.
    """

    owner: BioMedParse
    masks: mx.array
    scales: tuple[mx.array, ...]


class MaskFormerHead(nn.Module):
    """Pixel decoder plus the BoltzFormer predictor."""

    def __init__(self, config: ModelConfig) -> None:
        """Build the pixel decoder and text-conditioned query predictor."""
        super().__init__()
        self.pixel_decoder = PixelDecoder(config)
        self.predictor = BoltzFormer(config)


class BioMedParse(nn.Module):
    """FocalNet backbone, pixel decoder and BoltzFormer for three-channel images."""

    precision: Precision

    def __init__(self, config: ModelConfig, *, precision: Precision = "source-fp32") -> None:
        """Build the image backbone and segmentation head for the configuration."""
        from medmlx_core.runtime import import_mlx

        from biomedparse_mlx.precision import (
            apply_cache_limit,
            apply_precision_policy,
            check_matmul_precision,
            request_precision,
        )

        parsed = parse_precision(precision)
        request_precision(parsed)
        apply_cache_limit(import_mlx())
        check_matmul_precision(parsed)
        super().__init__()
        self.backbone = FocalNet(config)
        self.sem_seg_head = MaskFormerHead(config)
        # The 3D path uses neighboring slices, so RGB statistics are averaged
        # into one shared mean and std; the 2D path uses the same model buffers.
        self.pixel_mean = mx.full((1, 1, 1, 3), sum(config.pixel_mean) / 3)
        self.pixel_std = mx.full((1, 1, 1, 3), sum(config.pixel_std) / 3)
        self._config = config
        self.precision = parsed
        if parsed != "source-fp32":
            apply_precision_policy(self, parsed)

    def __call__(
        self,
        images: mx.array,
        prompts: PromptFeatures,
        *,
        sampling: AttentionReplay | None = None,
        prompt_batch_size: int | None = None,
    ) -> SlicePrediction:
        """Predict masks, existence and edges for each (image, prompt) pair.

        Args:
            images: Float32 ``(B, S, S, 3)`` NHWC batch, ``S = config.image_size``,
                on the 0..255 intensity scale. Volume inference uses channels
                current/previous/next slice; 2D inference uses RGB or repeated
                grayscale. The model normalizes with averages of the configured RGB
                means and standard deviations. Bicubic interpolation can overshoot
                that range. Shape and dtype are checked; finiteness is the caller's
                responsibility at this boundary.
            prompts: Projected language tokens for ``P`` prompts.
            sampling: Upstream's sampled attention masks to replay, for numerical
                comparison; None draws new samples from MLX's global generator.
            prompt_batch_size: Maximum prompts decoded together per group; None
                decodes all prompts at once. Returned logits still cover all
                prompts (see ``decode_prompts``).

        Returns:
            A ``SlicePrediction`` with leading axis ``B * P``, image-major and
            prompt-minor: ``mask_logits`` and ``edge_logits`` ``(B * P, h, w)`` at
            the pixel decoder's finest resolution (``S / 4``) and ``existence_logits``
            ``(B * P,)``. Mask logits average the segmentation queries; edge logits
            average the last ``edge_queries`` (zeros if the model has none).

        Raises:
            ValueError: Images or prompt tokens do not match the model configuration.
        """
        return self.decode_prompts(
            self.encode_images(images),
            prompts,
            sampling=sampling,
            prompt_batch_size=prompt_batch_size,
        )

    def encode_images(self, images: mx.array) -> EncodedImages:
        """Encode one NHWC three-channel batch once for repeated prompt requests."""
        config = self._config
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != mx.float32:
            raise ValueError("BioMedParse expects float32 NHWC neighboring-slice images")
        if images.shape[1:3] != (config.image_size, config.image_size):
            raise ValueError(f"BioMedParse requires {config.image_size} square images")
        from biomedparse_mlx.precision import cast_visual_input

        features = self.backbone(
            cast_visual_input(
                (images - self.pixel_mean) / self.pixel_std,
                self.precision,
                mx=cast(MlxRuntime, mx),
            )
        )
        masks, scales = self.sem_seg_head.pixel_decoder(features)
        evaluate(masks, scales)
        return EncodedImages(self, masks, scales)

    def decode_prompts(
        self,
        images: EncodedImages,
        prompts: PromptFeatures,
        *,
        sampling: AttentionReplay | None = None,
        prompt_batch_size: int | None = None,
    ) -> SlicePrediction:
        """Decode bounded prompt groups layer by layer, retaining output order and RNG draws.

        Image features stay one row per image: each prompt row reads its image's
        mask features and cross-attention keys/values, which are projected once
        per decoder layer and shared by every prompt and group. Query, text and
        classifier states and attention masks remain per image-prompt pair.

        With ``prompt_batch_size`` smaller than the prompt count, every group
        advances through one decoder layer before any group starts the next. For
        each prediction head, the uniform field of the original full batch is
        drawn once, in head order, and each group reads its rows; only that one
        field is retained. The final head's field is drawn (so the generator ends
        in the same state as ungrouped decoding) but never materialized, because
        that head's attention mask is unused. Returned logits still cover all
        prompts. Replay masks bypass random draws entirely. Global NMS/label
        merging belongs after this call, once all prompt results have been
        reunited.
        """
        if images.owner is not self:
            raise ValueError("Encoded images belong to a different BioMedParse model")
        config = self._config
        count, batch = len(prompts.prompts), images.masks.shape[0]
        if prompts.tokens.shape[-1] != config.hidden_dim:
            raise ValueError("Prompt token shape differs from model configuration")
        if prompt_batch_size is not None and (
            type(prompt_batch_size) is not int or prompt_batch_size < 1
        ):
            raise ValueError("prompt_batch_size must be a positive integer or None")
        if sampling is not None and len(sampling.blocked) != config.decoder_layers + 1:
            raise ValueError("Sampling replay must include every decoder prediction head")
        size = count if prompt_batch_size is None else min(count, prompt_batch_size)
        groups = [(start, min(start + size, count)) for start in range(0, count, size)]
        grouped = len(groups) > 1
        # Rows of the image-major, prompt-minor full batch that belong to each group.
        selections = [
            mx.reshape(mx.arange(batch)[:, None] * count + mx.arange(start, stop)[None], (-1,))
            if grouped
            else None
            for start, stop in groups
        ]

        def select(value: mx.array, rows: mx.array | None) -> mx.array:
            """Return one group's rows of a full-batch field."""
            return value if rows is None else value[rows]

        predictor = self.sem_seg_head.predictor
        memory = predictor.image_memory(images.scales, images.masks)
        states = [
            predictor.initial_state(mx.tile(prompts.tokens[start:stop], (batch, 1, 1)))
            for start, stop in groups
        ]
        if grouped:
            evaluate(*(state.queries for state in states), *(state.text for state in states))
        parts: list[SlicePrediction] = []
        cutoff = config.queries - config.edge_queries
        for layer in range(config.decoder_layers + 1):
            final = layer == config.decoder_layers
            field = (
                mx.random.uniform(shape=predictor.attention_shape(batch * count, memory, layer))
                if sampling is None
                else None
            )
            keys_values = None if final else predictor.layer_memory(layer, memory)
            for index, ((start, stop), rows) in enumerate(zip(groups, selections, strict=True)):
                state = states[index]
                masks, mask = predictor.prediction_heads(
                    state.queries,
                    images.masks,
                    memory.sizes[layer % 3],
                    layer - 1,
                    None if sampling is None else select(sampling.blocked[layer], rows),
                    None if field is None else select(field, rows),
                    prompts=stop - start,
                )
                if keys_values is not None:
                    state = predictor.decoder_layer(
                        state, layer, keys_values, mask, prompts=stop - start
                    )
                    states[index] = state
                    if grouped:
                        evaluate(state.queries, state.text, state.cls)
                    continue
                existence = predictor.classifier(state.cls[:, 0])
                edges = (
                    masks[:, cutoff:].mean(axis=1)
                    if config.edge_queries
                    else mx.zeros_like(masks[:, 0])
                )
                part = SlicePrediction(masks[:, :cutoff].mean(axis=1), existence[:, 0], edges)
                if grouped:
                    evaluate(part.mask_logits, part.existence_logits, part.edge_logits)
                parts.append(part)
        if not grouped:
            return parts[0]

        def join(values: list[mx.array]) -> mx.array:
            """Concatenate a group of prediction arrays along the pair axis."""
            shape = values[0].shape[1:]
            return mx.reshape(
                mx.concatenate(
                    [mx.reshape(value, (batch, -1, *shape)) for value in values], axis=1
                ),
                (batch * count, *shape),
            )

        return SlicePrediction(
            join([part.mask_logits for part in parts]),
            join([part.existence_logits for part in parts]),
            join([part.edge_logits for part in parts]),
        )


def build_model(config: ModelConfig, *, precision: Precision = "source-fp32") -> BioMedParse:
    """Initialize a model without loading a checkpoint, after Metal admission."""
    return BioMedParse(config, precision=precision)


def require_finite_prediction(prediction: SlicePrediction) -> None:
    """Reject invalid logits before thresholding can turn them into background."""
    finite = mx.all(mx.stack([
        mx.all(mx.isfinite(prediction.mask_logits)),
        mx.all(mx.isfinite(prediction.existence_logits)),
        mx.all(mx.isfinite(prediction.edge_logits)),
    ]))
    evaluate(finite)
    if not finite.item():
        raise ValueError("BioMedParse returned non-finite predictions")


def load_network(
    weights_path: Path, config: ModelConfig, *, precision: Precision = "source-fp32"
) -> BioMedParse:
    """Build the model and load native safetensors weights.

    The file must hold exactly the model's parameters, each with its shape, as
    float32 and finite (``medmlx_core.weights.load_tensors``). The format is
    explicit so named symlinks to extensionless Hub blobs are supported.

    Raises:
        AssetNotReadyError: The file cannot be read, or its tensor names, shapes,
            dtypes or values differ from the model's.
        InvalidInputError: ``precision`` is invalid or unsupported in this process.
    """
    from medmlx_core.weights import load_tensors

    from biomedparse_mlx.precision import apply_precision_policy

    parsed = parse_precision(precision)
    model = build_model(config, precision="tf32" if parsed == "tf32" else "source-fp32")
    tensors = load_tensors(
        weights_path,
        model_id=config.id,
        label="BioMedParse",
        shapes={
            name: tuple(tensor.shape) for name, tensor in flatten_parameters(model.parameters())
        },
    )
    model.load_weights(list(tensors.items()), strict=True)
    model.eval()
    if parsed != model.precision:
        apply_precision_policy(model, parsed)
    return model
