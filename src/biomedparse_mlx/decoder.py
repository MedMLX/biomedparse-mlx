"""BoltzFormer and instance existence decoder adapted from Microsoft BioMedParse."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from biomedparse_mlx.layers import FFN, CrossAttention, SelfAttention, position_encoding
from biomedparse_mlx.mlx_types import compile_array_function, relu
from biomedparse_mlx.ontology import AttentionReplay, ModelConfig
from biomedparse_mlx.resize import ResizeMode, resize
from biomedparse_mlx.text import LanguageEncoder


@dataclass(frozen=True, slots=True)
class ImageMemory:
    """Prompt-independent decoder inputs for ``B`` encoded images.

    ``sources`` are the three flattened scales ``(B, h*w, hidden)`` plus their
    level embeddings, coarsest first; ``positions`` their sine encodings
    ``(1, h*w, hidden)``; ``sizes`` their ``(h, w)``. ``mask_features`` is the
    finest map ``(B, h, w, hidden)``. Prompt rows share these per-image arrays.
    """

    mask_features: mx.array
    sources: tuple[mx.array, ...]
    positions: tuple[mx.array, ...]
    sizes: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class QueryState:
    """Prompt-specific decoder state between layers, one row per image-prompt pair.

    ``queries`` ``(rows, queries, hidden)``, ``text`` ``(rows, L, hidden)`` and the
    classifier token ``cls`` ``(rows, 1, hidden)`` change per layer;
    ``query_pos`` and ``combined_pos`` (query positions plus the initial text
    tokens) stay fixed.
    """

    queries: mx.array
    text: mx.array
    cls: mx.array
    query_pos: mx.array
    combined_pos: mx.array


class MaskMlp(nn.Module):
    """Three-layer MLP (ReLU between layers) mapping query features to mask embeddings."""

    def __init__(self, width: int) -> None:
        """Create three same-width projections for query mask embeddings."""
        super().__init__()
        self.layers = [nn.Linear(width, width) for _ in range(3)]

    def __call__(self, values: mx.array) -> mx.array:
        """Project queries through two ReLU layers and a final linear layer."""
        for layer in self.layers[:-1]:
            values = relu(layer(values))
        return self.layers[-1](values)


class BoltzFormer(nn.Module):
    """Query decoder with Boltzmann-sampled cross-attention and an existence classifier.

    Queries cross-attend to three feature scales in turn (coarsest first), through
    attention masks sampled from the mask prediction made just before each
    cross-attention. A separate classifier token attends to the queries and text
    and yields one existence logit. The batch axis here is one row per image-prompt
    pair.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Create query, text and classifier layers from the model configuration."""
        super().__init__()
        width, heads, hidden = config.hidden_dim, config.heads, config.ffn_dim
        self.language_encoder = LanguageEncoder(config)
        self.initial_self_attention_layer = SelfAttention(width, heads)
        self.initial_ffn_layer = FFN(width, hidden)
        self.transformer_self_attention_layers = [
            SelfAttention(width, heads) for _ in range(config.decoder_layers)
        ]
        self.transformer_cross_attention_layers = [
            CrossAttention(width, heads) for _ in range(config.decoder_layers)
        ]
        self.transformer_ffn_layers = [FFN(width, hidden) for _ in range(config.decoder_layers)]
        self.classifier_cross_attention_layers = [
            CrossAttention(width, heads) for _ in range(config.decoder_layers)
        ]
        self.classifier_ffn_layers = [FFN(width, hidden) for _ in range(config.decoder_layers)]
        self.classifier = nn.Linear(width, 1)
        self.decoder_norm = nn.LayerNorm(width)
        self.query_feat_ = nn.Embedding(config.queries, width)
        self.query_embed_ = nn.Embedding(config.queries, width)
        self.classifier_query = nn.Embedding(1, width)
        self.level_embed = nn.Embedding(3, width)
        self.mask_embed = MaskMlp(width)
        self.class_embed = mx.zeros((width, width))
        self._config = config
        self._compiled_decoder_layers: dict[
            tuple[int, int],
            Callable[
                [mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array],
                tuple[mx.array, mx.array, mx.array],
            ],
        ] = {}
        self._compiled_heads: dict[
            tuple[tuple[int, int], int],
            Callable[[mx.array, mx.array], tuple[mx.array, mx.array]],
        ] = {}
        self._compiled_samplers: dict[
            tuple[int, int],
            Callable[[mx.array, mx.array], mx.array],
        ] = {}
        self.recompile()

    @staticmethod
    def _open_all_blocked(blocked: mx.array) -> mx.array:
        return blocked & ~mx.all(blocked, axis=-1, keepdims=True)

    def recompile(self) -> None:
        """Rebuild compiled decoder graphs after precision or module updates."""
        self._compiled_initial_state = compile_array_function(
            self._initial_state_arrays, inputs=self.state
        )
        self._compiled_layer_memory = [
            compile_array_function(attn.project_memory, inputs=attn.state)
            for attn in self.transformer_cross_attention_layers
        ]
        self._compiled_blocked = compile_array_function(self._open_all_blocked)
        self._compiled_decoder_layers.clear()
        self._compiled_heads.clear()
        self._compiled_samplers.clear()

    def image_memory(self, scales: tuple[mx.array, ...], mask_features: mx.array) -> ImageMemory:
        """Collect the prompt-independent decoder inputs of ``B`` encoded images."""
        width = self._config.hidden_dim
        batch = mask_features.shape[0]
        return ImageMemory(
            mask_features,
            tuple(
                mx.reshape(x, (batch, -1, width)) + self.level_embed.weight[i]
                for i, x in enumerate(scales)
            ),
            tuple(position_encoding(x.shape[1], x.shape[2], width) for x in scales),
            tuple((x.shape[1], x.shape[2]) for x in scales),
        )

    def attention_shape(self, rows: int, memory: ImageMemory, layer: int) -> tuple[int, ...]:
        """Attention-mask shape of prediction head ``layer`` for ``rows`` image-prompt pairs.

        ``layer`` is ``0..decoder_layers``; the last is the final head, whose mask
        is discarded but whose uniform field is still drawn to keep the RNG stream.
        """
        height, width = memory.sizes[layer % 3]
        return (rows, self._config.heads, self._config.queries, height * width)

    def _initial_state_arrays(
        self, text: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        config = self._config
        rows = text.shape[0]
        queries = mx.broadcast_to(
            self.query_feat_.weight, (rows, config.queries, config.hidden_dim)
        )
        query_pos = mx.broadcast_to(self.query_embed_.weight, queries.shape)
        cls = mx.broadcast_to(self.classifier_query.weight, (rows, 1, config.hidden_dim))
        # Upstream keeps the initial text tokens as the text positions in every layer.
        combined_pos = mx.concatenate([query_pos, text], axis=1)
        combined = self.initial_self_attention_layer(
            mx.concatenate([queries, text], axis=1), combined_pos
        )
        return (
            self.initial_ffn_layer(combined[:, : config.queries]),
            combined[:, config.queries :],
            cls,
            query_pos,
            combined_pos,
        )

    def initial_state(self, text: mx.array) -> QueryState:
        """Initial query/text self-attention for prompt tokens ``(rows, L, hidden)``."""
        return QueryState(*self._compiled_initial_state(text))

    def layer_memory(self, layer: int, memory: ImageMemory) -> tuple[mx.array, mx.array]:
        """Project the per-image keys/values read by cross-attention ``layer``."""
        level = layer % 3
        return self._compiled_layer_memory[layer](memory.sources[level], memory.positions[level])

    def _decoder_layer_fn(
        self, layer: int, prompts: int
    ) -> Callable[
        [mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array],
        tuple[mx.array, mx.array, mx.array],
    ]:
        key = (layer, prompts)
        fn = self._compiled_decoder_layers.get(key)
        if fn is None:
            config = self._config
            cross = self.transformer_cross_attention_layers[layer]
            self_attn = self.transformer_self_attention_layers[layer]
            ffn = self.transformer_ffn_layers[layer]
            cls_cross = self.classifier_cross_attention_layers[layer]
            cls_ffn = self.classifier_ffn_layers[layer]

            def apply(
                queries_in: mx.array,
                text_in: mx.array,
                cls_in: mx.array,
                query_pos: mx.array,
                combined_pos: mx.array,
                keys: mx.array,
                values: mx.array,
                mask: mx.array,
            ) -> tuple[mx.array, mx.array, mx.array]:
                queries = cross.attend(queries_in, (keys, values), query_pos, mask, prompts=prompts)
                combined = self_attn(mx.concatenate([queries, text_in], axis=1), combined_pos)
                cls = cls_cross(cls_in, combined, combined_pos)
                return (
                    ffn(combined[:, : config.queries]),
                    combined[:, config.queries :],
                    cls_ffn(cls),
                )

            fn = compile_array_function(
                apply,
                inputs=[
                    cross.state,
                    self_attn.state,
                    ffn.state,
                    cls_cross.state,
                    cls_ffn.state,
                ],
            )
            self._compiled_decoder_layers[key] = fn
        return fn

    def decoder_layer(
        self,
        state: QueryState,
        layer: int,
        keys_values: tuple[mx.array, mx.array],
        mask: mx.array,
        *,
        prompts: int = 1,
    ) -> QueryState:
        """Apply decoder ``layer`` after its prediction head produced ``mask``.

        ``keys_values`` comes from ``layer_memory`` for ``B`` images; ``state`` has
        ``B * prompts`` image-major rows.
        """
        queries, text, cls = self._decoder_layer_fn(layer, prompts)(
            state.queries,
            state.text,
            state.cls,
            state.query_pos,
            state.combined_pos,
            keys_values[0],
            keys_values[1],
            mask,
        )
        return QueryState(queries, text, cls, state.query_pos, state.combined_pos)

    def _head_fn(
        self, size: tuple[int, int], prompts: int
    ) -> Callable[[mx.array, mx.array], tuple[mx.array, mx.array]]:
        key = (size, prompts)
        fn = self._compiled_heads.get(key)
        if fn is None:
            config = self._config

            def apply(output: mx.array, mask_features: mx.array) -> tuple[mx.array, mx.array]:
                embedding = self.mask_embed(self.decoder_norm(output))
                if embedding.dtype != mx.float32:
                    embedding = embedding.astype(mx.float32)
                batch, height, width, channels = mask_features.shape
                rows = batch * prompts
                flattened = mx.transpose(
                    mx.reshape(mask_features, (batch, height * width, channels)), (0, 2, 1)
                )
                if flattened.dtype != mx.float32:
                    flattened = flattened.astype(mx.float32)
                # Broadcast each image's features over its prompts; the per-row matrix
                # product keeps the (queries, hidden) x (hidden, h*w) shape of one pair.
                masks = mx.reshape(
                    mx.reshape(embedding, (batch, prompts, config.queries, channels))
                    @ flattened[:, None],
                    (rows, config.queries, height, width),
                )
                resized = resize(mx.transpose(masks, (0, 2, 3, 1)), size, ResizeMode.BILINEAR)
                probabilities = mx.reshape(mx.sigmoid(resized), (rows, -1, config.queries))
                probabilities = mx.transpose(probabilities, (0, 2, 1))[:, None]
                probabilities = mx.broadcast_to(
                    probabilities, (rows, config.heads, config.queries, size[0] * size[1])
                )
                return masks, probabilities

            fn = compile_array_function(
                apply, inputs=[self.decoder_norm.state, self.mask_embed.state]
            )
            self._compiled_heads[key] = fn
        return fn

    def _sampler_fn(
        self, layer_id: int, sample_count: int
    ) -> Callable[[mx.array, mx.array], mx.array]:
        key = (layer_id, sample_count)
        fn = self._compiled_samplers.get(key)
        if fn is None:
            mask_threshold = self._config.mask_threshold
            temp = self._config.base_temperature / (2 + layer_id)

            def apply(probabilities: mx.array, uniform: mx.array) -> mx.array:
                eligible = probabilities < mask_threshold
                scaled = probabilities / temp
                masked_scaled = mx.where(eligible, scaled, -float("inf"))
                max_scaled = mx.max(masked_scaled, axis=-1, keepdims=True)
                # When every position is ineligible, max_scaled is -inf; zero it so
                # exp(-inf - 0) = 0 without inf - inf = NaN.
                safe_max = mx.where(mx.isfinite(max_scaled), max_scaled, 0.0)
                weights = mx.exp(masked_scaled - safe_max)
                weight_sum = weights.sum(axis=-1, keepdims=True)
                weights = mx.where(weight_sum > 0, weights / mx.maximum(weight_sum, 1.0), 0.0)
                remaining = (1 - weights) ** sample_count
                disallowed = eligible & (uniform < remaining)
                return disallowed & ~mx.all(disallowed, axis=-1, keepdims=True)

            fn = compile_array_function(apply)
            self._compiled_samplers[key] = fn
        return fn

    def prediction_heads(
        self,
        output: mx.array,
        mask_features: mx.array,
        size: tuple[int, int],
        layer_id: int,
        blocked: mx.array | None = None,
        uniform: mx.array | None = None,
        *,
        prompts: int = 1,
    ) -> tuple[mx.array, mx.array]:
        """Predict mask logits and sample the next cross-attention mask.

        Args:
            output: Query features ``(B * prompts, queries, hidden)``, image-major.
            mask_features: Per-image pixel-decoder features ``(B, h, w, hidden)``;
                each image's prompt rows contract against that image's features
                without repeating them.
            size: ``(height, width)`` of the scale the next cross-attention reads.
            layer_id: Decoder layer index (-1 for the initial head); sets the
                sampling temperature ``base_temperature / (2 + layer_id)``.
            blocked: Upstream's sampled mask to replay instead of drawing one.
            uniform: Optional FP32 uniforms with the attention-mask shape, sliced
                from original full-batch draws to retain RNG behavior in groups.
            prompts: Prompt rows per image in ``output``.

        Returns:
            Mask logits ``(B * prompts, queries, h, w)`` and a boolean attention mask
            ``(B * prompts, heads, queries, size_h * size_w)`` where True means the
            position is disallowed. A query whose positions are all disallowed is
            opened fully, as upstream does.
        """
        masks, probabilities = self._head_fn(size, prompts)(output, mask_features)
        if blocked is not None:
            if blocked.shape != probabilities.shape or blocked.dtype != mx.bool_:
                raise ValueError("Replay requires bool blocked positions with the attention shape")
            return masks, self._compiled_blocked(blocked)
        if uniform is None:
            uniform = mx.random.uniform(shape=probabilities.shape)
        elif uniform.shape != probabilities.shape or uniform.dtype != mx.float32:
            raise ValueError("Sampling uniforms must match the FP32 attention shape")
        sample_count = int(size[0] * size[1] * self._config.sample_ratio)
        return masks, self._sampler_fn(layer_id, sample_count)(probabilities, uniform)

    def __call__(
        self,
        scales: tuple[mx.array, ...],
        mask_features: mx.array,
        text: mx.array,
        *,
        sampling: AttentionReplay | None = None,
        uniforms: tuple[mx.array, ...] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Decode queries against the pixel-decoder scales and prompt tokens.

        Args:
            scales: Three NHWC feature maps for ``B`` images, coarsest first.
            mask_features: Finest pixel-decoder features ``(B, h, w, hidden)``.
            text: Projected prompt tokens ``(B * P, L, hidden)``, image-major: one
                sequence per image-prompt pair. Image features are shared by the
                ``P`` prompt rows of their image rather than repeated.
            sampling: Upstream's sampled attention masks to replay; needs one entry per
                decoder layer plus one for the final head.
            uniforms: Pre-drawn uniform fields, one per prediction head; mutually
                exclusive with ``sampling``.

        Returns:
            Mask logits ``(B * P, queries, h, w)`` and existence logits ``(B * P, 1)``.
        """
        config = self._config
        if sampling is not None and len(sampling.blocked) != config.decoder_layers + 1:
            raise ValueError("Sampling replay must include the initial and final prediction heads")
        if uniforms is not None and (
            sampling is not None or len(uniforms) != config.decoder_layers + 1
        ):
            raise ValueError("Uniform sampling requires one field per head and no blocked replay")
        batch = mask_features.shape[0]
        if text.shape[0] % batch:
            raise ValueError("Prompt rows must be a whole number of prompts per image")
        prompts = text.shape[0] // batch
        memory = self.image_memory(scales, mask_features)
        state = self.initial_state(text)
        for i in range(config.decoder_layers):
            _, mask = self.prediction_heads(
                state.queries,
                mask_features,
                memory.sizes[i % 3],
                i - 1,
                None if sampling is None else sampling.blocked[i],
                None if uniforms is None else uniforms[i],
                prompts=prompts,
            )
            state = self.decoder_layer(
                state, i, self.layer_memory(i, memory), mask, prompts=prompts
            )
        masks, _ = self.prediction_heads(
            state.queries,
            mask_features,
            memory.sizes[config.decoder_layers % 3],
            config.decoder_layers - 1,
            None if sampling is None else sampling.blocked[-1],
            None if uniforms is None else uniforms[-1],
            prompts=prompts,
        )
        return masks, self.classifier(state.cls[:, 0])
