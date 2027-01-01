"""Native numerical boundaries with an independent installed Torch oracle."""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.typing import MlxRuntime

from biomedparse_mlx.ontology import ModelConfig, Precision
from tests.real_images import ct_crop, liver_labels, xray
from tests.torch_types import from_numpy, interpolate, numpy_float

pytestmark = [pytest.mark.metal, pytest.mark.usefixtures("metal_runtime")]


@pytest.mark.parametrize(
    "mode,aa", [("nearest", False), ("bilinear", False), ("bicubic", False), ("bicubic", True)]
)
@pytest.mark.parametrize(
    "shape,size", [((2, 7, 9, 3), (13, 11)), ((1, 9, 7, 1), (4, 3)), ((1, 1, 3, 2), (5, 7))]
)
def test_resize_matches_torch(
    mode: str, aa: bool, shape: tuple[int, ...], size: tuple[int, int]
) -> None:
    """Compare native NHWC resize modes with the installed Torch oracle."""
    pytest.importorskip("torch")
    import mlx.core as mx

    from biomedparse_mlx.resize import ResizeMode, resize

    plane = xray((shape[1], shape[2])).astype(np.float32)
    channels = np.repeat(plane[..., None], shape[3], axis=2)
    values = np.stack([channels if i % 2 == 0 else channels[::-1] for i in range(shape[0])])
    kwargs = {} if mode == "nearest" else {"align_corners": False, "antialias": aa}
    expected = interpolate(from_numpy(values.transpose(0, 3, 1, 2)), size=size, mode=mode, **kwargs)
    actual = resize(mx.array(values), size, ResizeMode(mode), antialias=aa)
    np.testing.assert_allclose(
        np.array(actual, dtype=np.float32),
        numpy_float(expected).transpose(0, 2, 3, 1),
        atol=5e-6,
        rtol=5e-5,
    )


@pytest.mark.parametrize("source,target", [(218, 512), (669, 512), (513, 512), (321, 37)])
def test_uint8_bicubic_resize_matches_torch_uint8_kernel(source: int, target: int) -> None:
    """Upstream resizes uint8 volumes with Torch's uint8 kernel, which clamps per axis."""
    pytest.importorskip("torch")
    from biomedparse_mlx.mlx_types import from_numpy as mlx_from_numpy
    from biomedparse_mlx.resize import resize_uint8_bicubic_array

    base = xray((source, source))
    planes = np.stack([base, base.T, base[::-1]])
    expected = np.asarray(
        interpolate(from_numpy(planes[None]), size=(target, target), mode="bicubic").numpy()
    )[0]
    batch = mlx_from_numpy(planes.transpose(1, 2, 0)[None])
    actual = np.asarray(resize_uint8_bicubic_array(batch, (target, target)))[0]
    np.testing.assert_array_equal(actual.transpose(2, 0, 1), expected)


@pytest.mark.parametrize(
    "plane", [(218, 182), (164, 100), (82, 82), (669, 551), (512, 400), (512, 512)]
)
def test_restored_labels_match_upstream_nearest_resize(plane: tuple[int, int]) -> None:
    """Labels return to the source grid as upstream's process_output resizes them."""
    pytest.importorskip("torch")
    from biomedparse_mlx.ontology import Volume
    from biomedparse_mlx.volume import restore_labels, volume_geometry

    geometry = volume_geometry(Volume(np.broadcast_to(xray(plane), (3, *plane))))
    labels = liver_labels()
    square = geometry.square_size
    resized = np.asarray(
        interpolate(
            from_numpy(labels[None].astype(np.float32)), size=(square, square), mode="nearest"
        ).numpy()
    )[0]
    (top, _), (left, _) = geometry.padding
    expected = resized[:, top : top + plane[0], left : left + plane[1]]
    np.testing.assert_array_equal(restore_labels(labels, geometry), expected)


def test_strict_loader_rejects_other_formats_and_missing_tensors(
    tiny_config: ModelConfig, tmp_path: Path
) -> None:
    """Load saved safetensors strictly; reject NPZ weights and a missing tensor."""
    import mlx.core as mx
    from medmlx_core.errors import AssetNotReadyError

    from biomedparse_mlx.mlx_types import flatten_parameters
    from biomedparse_mlx.model import build_model, load_network

    model = build_model(tiny_config)
    weights = tmp_path / "tiny.safetensors"
    model.save_weights(str(weights))
    load_network(weights, tiny_config)
    legacy = tmp_path / "tiny.npz"
    model.save_weights(str(legacy))
    with pytest.raises(AssetNotReadyError):
        load_network(legacy, tiny_config)
    parameters = dict(flatten_parameters(model.parameters()))
    parameters.pop("pixel_mean")

    cast(MlxRuntime, mx).save_safetensors(str(weights), parameters)
    with pytest.raises(AssetNotReadyError):
        load_network(weights, tiny_config)


@pytest.mark.parametrize(
    "shape,size",
    [
        ((1, 13, 11, 12), 9),
        ((2, 16, 9, 20), 9),
        ((1, 17, 19, 13), 9),
        ((2, 32, 32, 768), 9),
        ((1, 17, 19, 13), 11),
    ],
)
def test_large_depthwise_conv_matches_mlx_bits(
    shape: tuple[int, int, int, int], size: int,
) -> None:
    """Match MLX on the trained grid, partial tiles, odd final rows and nonfinite values."""
    import mlx.core as mx

    from biomedparse_mlx.depthwise import depthwise_conv

    rng = np.random.default_rng(3)
    values = rng.normal(size=shape).astype(np.float32)
    special = np.array([np.nan, np.inf, -np.inf, 1e-40, -0.0, 3e38], np.float32)
    values.reshape(-1)[rng.choice(values.size, special.size, replace=False)] = special
    weight = mx.array(rng.normal(size=(shape[-1], size, size, 1)).astype(np.float32))
    expected = mx.conv2d(mx.array(values), weight, padding=size // 2, groups=shape[-1])
    actual = depthwise_conv(mx.array(values), weight)
    np.testing.assert_array_equal(
        np.array(actual).view(np.uint32), np.array(expected).view(np.uint32)
    )


@pytest.mark.parametrize("precision", ["source-fp32", "fast-bf16"])
def test_network_is_freed_with_its_last_reference(
    tiny_config: ModelConfig, precision: Precision
) -> None:
    """A dropped network returns its arrays at once, without a cyclic collection."""
    import mlx.core as mx

    from biomedparse_mlx.mlx_types import evaluate
    from biomedparse_mlx.model import build_model

    model = build_model(tiny_config, precision=precision)
    evaluate(model.encode_images(mx.zeros((1, 32, 32, 3))).masks)
    blocks = [weakref.ref(block) for stage in model.backbone.layers for block in stage.blocks]
    gc.disable()
    try:
        del model
        assert [block() for block in blocks] == [None] * len(blocks)
    finally:
        gc.enable()


def test_prompt_groups_keep_outputs_and_random_stream(tiny_config: ModelConfig) -> None:
    """Grouped decoding reads the ungrouped run's uniforms and leaves the same RNG state."""
    import mlx.core as mx

    from biomedparse_mlx.mlx_types import evaluate
    from biomedparse_mlx.mlx_types import from_numpy as to_mlx
    from biomedparse_mlx.model import build_model
    from biomedparse_mlx.ontology import AttentionReplay, Prompt, PromptFeatures

    model = build_model(tiny_config)
    rng = np.random.default_rng(5)
    frame = np.repeat(xray((32, 32))[..., None], 3, axis=2).astype(np.float32)
    images = to_mlx(np.stack([frame, frame[::-1]]))
    tokens = to_mlx(rng.normal(size=(5, 3, tiny_config.hidden_dim)).astype(np.float32))
    prompts = PromptFeatures(tuple(Prompt(i + 1, f"p{i}") for i in range(5)), tokens)
    encoded = model.encode_images(images)

    def decode(size: int | None, sampling: AttentionReplay | None = None) -> list[np.ndarray]:
        mx.random.seed(3)
        out = model.decode_prompts(encoded, prompts, sampling=sampling, prompt_batch_size=size)
        after = mx.random.uniform(shape=(4,))
        evaluate(out.mask_logits, out.existence_logits, out.edge_logits, after)
        fields = (out.mask_logits, out.existence_logits, out.edge_logits, after)
        return [np.array(value) for value in fields]

    blocked = tuple(
        to_mlx(rng.random((10, 4, 8, encoded.scales[i % 3].shape[1] ** 2)) < 0.8)
        for i in range(tiny_config.decoder_layers + 1)
    )
    for sampling in (None, AttentionReplay(blocked)):
        full = decode(None, sampling)
        # Two prompts per group leaves a partial last group.
        grouped = decode(2, sampling)
        np.testing.assert_array_equal(grouped[-1], full[-1])
        # Group sizes change FP32 matrix-product shapes, not the sampled positions.
        for actual, expected in zip(grouped[:-1], full[:-1], strict=True):
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("path", "field"),
    [
        ("image", "mask_logits"),
        ("image", "existence_logits"),
        ("volume", "mask_logits"),
        ("volume", "existence_logits"),
        ("volume", "edge_logits"),
    ],
)
def test_inference_rejects_nonfinite_model_outputs(
    monkeypatch: pytest.MonkeyPatch, path: str, field: str
) -> None:
    """Invalid logits must not become background labels or false masks."""
    import mlx.core as mx

    from biomedparse_mlx.image2d import segment_image
    from biomedparse_mlx.ontology import (
        Prompt,
        PromptFeatures,
        SlicePrediction,
        Volume,
        model_config,
    )
    from biomedparse_mlx.pipeline import segment_volume

    prediction = SlicePrediction(
        mx.zeros((1, 2, 2)), mx.zeros((1,)), mx.zeros((1, 2, 2))
    )
    shape = (1,) if field == "existence_logits" else (1, 2, 2)
    prediction = replace(prediction, **{field: mx.full(shape, mx.nan)})

    class FakePredictor:
        language_encoder: object = object()

    class FakeHead:
        predictor = FakePredictor()

    class FakeModel:
        sem_seg_head = FakeHead()

        def __call__(
            self,
            _images: mx.array,
            _prompts: PromptFeatures,
            *,
            prompt_batch_size: int | None = None,
        ) -> SlicePrediction:
            return prediction

    def load_network(
        _weights: Path, _config: ModelConfig, *, precision: str = "source-fp32"
    ) -> FakeModel:
        del precision
        return FakeModel()

    def encode_prompts(
        _encoder: object,
        prompts: tuple[Prompt, ...],
        _tokenizer: Path,
        config: ModelConfig,
    ) -> PromptFeatures:
        return PromptFeatures(prompts, mx.zeros((len(prompts), 1, config.hidden_dim)))

    monkeypatch.setattr("biomedparse_mlx.model.load_network", load_network)
    monkeypatch.setattr("biomedparse_mlx.text.encode_prompts", encode_prompts)
    prompts = (Prompt(1, "liver"),)
    config = replace(model_config(), image_size=8)

    with pytest.raises(ValueError, match="non-finite"):
        if path == "image":
            segment_image(
                xray((4, 4)), prompts, Path("unused"), Path("unused"),
                config=config,
            )
        else:
            segment_volume(
                Volume(ct_crop()), prompts,
                Path("unused"), Path("unused"), config=config, slice_batch_size=1,
            )


def test_depthwise_and_resize_reject_invalid_shapes_and_bounds() -> None:
    """depthwise_conv and resize validate dimensionality, positive sizes, and tile memory."""
    import mlx.core as mx

    from biomedparse_mlx.depthwise import depthwise_conv
    from biomedparse_mlx.resize import ResizeMode, resize, resize_uint8_bicubic_array

    valid = mx.zeros((1, 4, 4, 4), dtype=mx.float32)
    with pytest.raises(ValueError, match="Depthwise convolution"):
        depthwise_conv(mx.zeros((4, 4, 4), dtype=mx.float32), mx.zeros((4, 3, 3, 1)))
    with pytest.raises(ValueError, match="Depthwise convolution"):
        depthwise_conv(mx.zeros((1, 0, 4, 4), dtype=mx.float32), mx.zeros((4, 3, 3, 1)))
    with pytest.raises(ValueError, match="Depthwise convolution"):
        depthwise_conv(valid, mx.zeros((4, 23, 23, 1), dtype=mx.float32))
    with pytest.raises(ValueError, match="Depthwise convolution"):
        depthwise_conv(valid, mx.zeros((4, 3), dtype=mx.float32))
    assert (
        resize(valid, (4, 4), ResizeMode.BILINEAR) is valid
    )  # no-op shape guard before negative test

    with pytest.raises(ValueError, match="positive output dimensions"):
        resize(mx.zeros((1, 0, 4, 3), dtype=mx.float32), (4, 4), ResizeMode.BILINEAR)
    with pytest.raises(ValueError, match="positive size"):
        resize_uint8_bicubic_array(mx.zeros((1, 0, 4, 3), dtype=mx.uint8), (4, 4))


def test_large_antialiased_masks_match_torch() -> None:
    """Check the final partial block as well as the complete blocks of mask logits."""
    pytest.importorskip("torch")
    from biomedparse_mlx.mlx_types import from_numpy as mlx_from_numpy
    from biomedparse_mlx.resize import ResizeMode, resize

    values = np.random.default_rng(17).standard_normal((4, 128, 128, 1), dtype=np.float32)
    size = (931, 913)
    reference = interpolate(
        from_numpy(values.transpose(0, 3, 1, 2)), size=size, mode="bicubic",
        align_corners=False, antialias=True,
    )
    actual = resize(mlx_from_numpy(values), size, ResizeMode.BICUBIC, antialias=True)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float32),
        numpy_float(reference).transpose(0, 2, 3, 1),
        atol=5e-6,
        rtol=5e-5,
    )


def test_tokenizer_warns_when_prompt_overflows(tiny_config: ModelConfig, tmp_path: Path) -> None:
    from tokenizers import Tokenizer, models

    from biomedparse_mlx.ontology import Prompt
    from biomedparse_mlx.text import tokenize

    vocab = {f"t{i}": i for i in range(tiny_config.text_vocabulary - 1)}
    vocab["<|endoftext|>"] = tiny_config.text_vocabulary - 1
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
    tokenizer.add_tokens(["t1"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    prompt = Prompt(1, "t1" * (tiny_config.text_context + 1))
    with pytest.warns(UserWarning, match="truncated"):
        ids, lengths = tokenize((prompt,), path, tiny_config)
    assert lengths == (tiny_config.text_context,)
    np.testing.assert_array_equal(np.asarray(ids, dtype=np.int32), 1)
