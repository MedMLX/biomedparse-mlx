"""Hypothesis property-based tests for numerical stability, boundaries, and invariants."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from biomedparse_mlx.ontology import ModelConfig, Prompt, model_config
from biomedparse_mlx.preprocessing import (
    CT_WINDOWS,
    Modality,
    normalize_intensity_slice,
    normalize_volume_slices,
)
from biomedparse_mlx.resize import nearest_indices, uint8_bicubic_weights

NON_FINITE = st.sampled_from([float("nan"), float("inf"), float("-inf")])


@given(
    batch=st.integers(min_value=1, max_value=3),
    height=st.integers(min_value=2, max_value=8),
    width=st.integers(min_value=2, max_value=8),
    position=st.integers(min_value=0, max_value=191),
    bad_value=NON_FINITE,
)
@pytest.mark.parametrize("field", ["mask_logits", "existence_logits", "edge_logits"])
@settings(max_examples=20, deadline=None)
@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_require_finite_prediction_rejects_nonfinite_logits(
    field: str,
    batch: int,
    height: int,
    width: int,
    position: int,
    bad_value: float,
) -> None:
    """Any NaN/Inf in mask, existence, or edge logits raises ValueError."""
    import mlx.core as mx

    from biomedparse_mlx.model import require_finite_prediction
    from biomedparse_mlx.ontology import SlicePrediction

    mask_np = np.linspace(-1.0, 1.0, batch * height * width, dtype=np.float32).reshape(
        batch, height, width
    )
    exist_np = np.linspace(-0.5, 0.5, batch, dtype=np.float32)
    edge_np = np.linspace(0.5, -0.5, batch * height * width, dtype=np.float32).reshape(
        batch, height, width
    )
    pred = SlicePrediction(mx.array(mask_np), mx.array(exist_np), mx.array(edge_np))
    require_finite_prediction(pred)

    if field == "existence_logits":
        exist_np[position % batch] = np.float32(bad_value)
    elif field == "mask_logits":
        mask_np.reshape(-1)[position % mask_np.size] = np.float32(bad_value)
    else:
        edge_np.reshape(-1)[position % edge_np.size] = np.float32(bad_value)

    bad_pred = SlicePrediction(mx.array(mask_np), mx.array(exist_np), mx.array(edge_np))
    with pytest.raises(ValueError, match="non-finite"):
        require_finite_prediction(bad_pred)


@given(
    source=st.integers(min_value=1, max_value=128),
    target=st.integers(min_value=1, max_value=128),
)
@settings(max_examples=40, deadline=None)
def test_uint8_bicubic_weights_and_nearest_indices_invariants(source: int, target: int) -> None:
    """Fixed-point bicubic weights fit int16 and nearest indices stay in range."""
    index, weight, precision = uint8_bicubic_weights(source, target)
    assert index.shape == (target, 4)
    assert weight.shape == (target, 4)
    assert 0 <= precision <= 22
    assert int(index.min()) >= 0
    assert int(index.max()) < source
    assert int(weight.min()) >= -(1 << 15)
    assert int(weight.max()) < (1 << 15)
    row_sums = weight.sum(axis=1)
    assert int(np.max(np.abs(row_sums - (1 << precision)))) <= 4

    nearest = nearest_indices(source, target)
    assert nearest.shape == (target,)
    assert int(nearest.min()) >= 0
    assert int(nearest.max()) < source
    assert bool(np.all(np.diff(nearest) >= 0))


@given(
    src_h=st.integers(min_value=2, max_value=32),
    src_w=st.integers(min_value=2, max_value=32),
    tgt_h=st.integers(min_value=2, max_value=32),
    tgt_w=st.integers(min_value=2, max_value=32),
    constant=st.integers(min_value=0, max_value=255),
)
@settings(max_examples=25, deadline=None)
@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_resize_uint8_bicubic_preserves_constants_and_range(
    src_h: int,
    src_w: int,
    tgt_h: int,
    tgt_w: int,
    constant: int,
) -> None:
    """Uint8 bicubic resizing preserves constant planes and output bounds."""
    from biomedparse_mlx.mlx_types import evaluate, from_numpy
    from biomedparse_mlx.resize import resize_uint8_bicubic, resize_uint8_bicubic_array

    const_in = np.full((1, src_h, src_w, 3), constant, dtype=np.uint8)
    const_out = resize_uint8_bicubic(const_in, (tgt_h, tgt_w))
    assert const_out.shape == (1, tgt_h, tgt_w, 3)
    assert const_out.dtype == np.uint8
    assert bool(np.all(const_out == constant))

    rand_in = (
        (np.arange(2 * src_h * src_w * 3, dtype=np.int32) * 37 + constant) % 256
    ).astype(np.uint8).reshape(2, src_h, src_w, 3)
    rand_out = resize_uint8_bicubic(rand_in, (tgt_h, tgt_w))
    arr_out = resize_uint8_bicubic_array(from_numpy(rand_in), (tgt_h, tgt_w))
    evaluate(arr_out)
    assert rand_out.shape == (2, tgt_h, tgt_w, 3)
    assert np.array_equal(rand_out, np.array(arr_out, dtype=np.uint8))


@given(
    bad_label=st.one_of(st.integers(max_value=0), st.integers(min_value=65536)),
    bad_text=st.sampled_from(["", "   ", "\n\t", "liver [SEP] spleen", "[SEP]"]),
    bad_volume_val=st.one_of(
        NON_FINITE,
        st.floats(min_value=-1e4, max_value=-0.01),
        st.floats(min_value=255.01, max_value=1e4),
    ),
)
@settings(max_examples=30, deadline=None)
def test_boundary_validation_rejects_invalid_inputs(
    bad_label: int,
    bad_text: str,
    bad_volume_val: float,
) -> None:
    """Prompt and Volume reject out-of-range labels, blank/separator text, and invalid voxels."""
    from biomedparse_mlx.ontology import Volume

    with pytest.raises(ValueError):
        Prompt(bad_label, "liver")
    with pytest.raises(ValueError):
        Prompt(1, bad_text)

    bad_arr = np.full((2, 2, 2), bad_volume_val, dtype=np.float32)
    with pytest.raises(ValueError):
        Volume(bad_arr)


@given(
    existence_logit=st.floats(
        min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    mask_logit=st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=1e-4, max_value=0.4, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_postprocess_threshold_continuity_and_branch_consistency(
    existence_logit: float,
    mask_logit: float,
    delta: float,
) -> None:
    """Property: count == 1 uses > threshold, count > 1 uses >= threshold, agreeing off-boundary."""
    import mlx.core as mx
    from numpy.typing import NDArray

    from biomedparse_mlx.mlx_types import evaluate
    from biomedparse_mlx.pipeline import postprocess

    score_arr: NDArray[np.float32] = np.asarray(
        mx.sigmoid(mx.array(existence_logit, dtype=mx.float32)), dtype=np.float32
    )
    mask_arr: NDArray[np.float32] = np.asarray(
        mx.sigmoid(mx.array(mask_logit, dtype=mx.float32)), dtype=np.float32
    )
    score = float(score_arr[()])
    mask_prob = float(mask_arr[()])

    single_masks = mx.full((1, 1, 4, 4), mask_logit, dtype=mx.float32)
    single_exist = mx.array([[existence_logit]], dtype=mx.float32)

    # Inactive second prompt (below 0.5 mask probability).
    multi_masks = mx.concatenate(
        [single_masks, mx.full((1, 1, 4, 4), -10.0, dtype=mx.float32)], axis=0
    )
    multi_exist = mx.array([[existence_logit], [-10.0]], dtype=mx.float32)

    at_boundary_1 = postprocess(single_masks, single_exist, (7,), score)
    at_boundary_2 = postprocess(multi_masks, multi_exist, (7, 9), score)
    evaluate(at_boundary_1, at_boundary_2)

    out_1: NDArray[np.uint16] = np.asarray(at_boundary_1, dtype=np.uint16)
    out_2: NDArray[np.uint16] = np.asarray(at_boundary_2, dtype=np.uint16)
    expected_label = 7 if mask_prob > 0.5 else 0
    assert int(out_1.max()) == 0
    assert int(out_2.max()) == expected_label

    if score - delta >= 0.0:
        below_1 = postprocess(single_masks, single_exist, (7,), score - delta)
        below_2 = postprocess(multi_masks, multi_exist, (7, 9), score - delta)
        evaluate(below_1, below_2)
        out_below_1: NDArray[np.uint16] = np.asarray(below_1, dtype=np.uint16)
        out_below_2: NDArray[np.uint16] = np.asarray(below_2, dtype=np.uint16)
        assert int(out_below_1.max()) == expected_label
        np.testing.assert_array_equal(out_below_1, out_below_2)

    # Raising threshold strictly above score rejects foreground in both branches.
    if score + delta <= 1.0:
        above_1 = postprocess(single_masks, single_exist, (7,), score + delta)
        above_2 = postprocess(multi_masks, multi_exist, (7, 9), score + delta)
        evaluate(above_1, above_2)
        assert int(np.asarray(above_1, dtype=np.uint16).max()) == 0
        assert int(np.asarray(above_2, dtype=np.uint16).max()) == 0


@given(
    base_temp=st.floats(min_value=1e-5, max_value=0.5, allow_nan=False, allow_infinity=False),
    mask_threshold=st.floats(min_value=-0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    layer_id=st.integers(min_value=-1, max_value=8),
)
@settings(max_examples=25, deadline=None)
@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_decoder_softmax_max_shift_and_ineligible_guard(
    base_temp: float,
    mask_threshold: float,
    layer_id: int,
) -> None:
    """Property: BoltzFormer.prediction_heads stays finite when 1/temp > 88.7 or all ineligible."""
    import mlx.core as mx

    from biomedparse_mlx.decoder import BoltzFormer
    from biomedparse_mlx.mlx_types import evaluate

    cfg: ModelConfig = replace(
        model_config(),
        image_size=32,
        embed_dim=8,
        depths=(1, 1, 1, 1),
        hidden_dim=32,
        heads=4,
        ffn_dim=64,
        encoder_layers=1,
        decoder_layers=3,
        queries=4,
        edge_queries=1,
        text_layers=1,
        text_context=8,
        text_vocabulary=32,
        base_temperature=base_temp,
        mask_threshold=mask_threshold,
    )
    decoder = BoltzFormer(cfg)
    output = mx.array(
        np.sin(np.arange(2 * cfg.queries * cfg.hidden_dim, dtype=np.float32)).reshape(
            2, cfg.queries, cfg.hidden_dim
        )
    )
    mask_features = mx.array(
        np.cos(np.arange(8 * 8 * cfg.hidden_dim, dtype=np.float32)).reshape(
            1, 8, 8, cfg.hidden_dim
        )
    )
    mx.random.seed(0)
    masks, disallowed = decoder.prediction_heads(
        output, mask_features, (4, 4), layer_id, prompts=2
    )
    evaluate(masks, disallowed)
    assert bool(mx.all(mx.isfinite(masks)).item())
    assert disallowed.dtype == mx.bool_
    assert not bool(mx.any(mx.all(disallowed, axis=-1)).item())


@given(
    low=st.floats(min_value=1.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    span=st.floats(min_value=1.0, max_value=150.0, allow_nan=False, allow_infinity=False),
    axis=st.integers(min_value=0, max_value=2),
)
@pytest.mark.parametrize(
    ("modality", "ct_site"),
    [(Modality.CT, site) for site in sorted(CT_WINDOWS)] + [(Modality.OTHER, None)],
)
@settings(max_examples=15, deadline=None)
def test_preprocessing_nan_constant_guards_and_volume_parity(
    modality: Modality,
    ct_site: str | None,
    low: float,
    span: float,
    axis: int,
) -> None:
    """Property: NaN/constant slices raise ValueError; 3D volume norm matches 2D slices."""
    vol = np.linspace(low, low + span, 3 * 6 * 7, dtype=np.float32).reshape(3, 6, 7)

    const = np.full((6, 7), low, dtype=np.float32)
    with pytest.raises(ValueError, match="no intensity range"):
        normalize_intensity_slice(const, modality=modality, ct_site=ct_site)

    nan_slice = vol[0].copy()
    nan_slice[0, 0] = np.nan
    with pytest.raises(ValueError, match="no intensity range"):
        normalize_intensity_slice(nan_slice, modality=modality, ct_site=ct_site)

    actual = normalize_volume_slices(vol, axis, modality=modality, ct_site=ct_site)
    assert actual.dtype == np.float32
    assert actual.shape == vol.shape
    assert bool(np.all(np.isfinite(actual)))
    assert float(actual.min()) >= 0.0
    assert float(actual.max()) <= 255.0 + 1e-4

    moved_in = np.moveaxis(vol, axis, 0)
    moved_out = np.moveaxis(actual, axis, 0)
    for i in range(moved_in.shape[0]):
        expected_slice = normalize_intensity_slice(moved_in[i], modality=modality, ct_site=ct_site)
        np.testing.assert_allclose(moved_out[i], expected_slice, atol=1e-6, rtol=1e-6)
