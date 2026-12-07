"""Precision policy validation, dtype boundaries, and TF32 process checks."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError

from biomedparse_mlx.medmlx import run
from biomedparse_mlx.ontology import ModelConfig, Precision, Prompt, PromptFeatures, parse_precision


def test_parse_precision_accepts_supported_tiers_and_rejects_others() -> None:
    """Validate only the three supported precision names."""
    assert parse_precision("source-fp32") == "source-fp32"
    assert parse_precision("tf32") == "tf32"
    assert parse_precision("fast-bf16") == "fast-bf16"
    for invalid in ("fp32", "fp16", "bf16", "", None, 0, True):
        with pytest.raises(InvalidInputError, match="precision must be"):
            parse_precision(invalid)


def test_run_rejects_invalid_precision_before_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse an invalid precision before downloading weights or importing MLX."""

    def download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id} before checking precision")

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", download)
    image = tmp_path / "image.png"
    image.write_bytes(b"unread")
    with pytest.raises(InvalidInputError, match="precision must be"):
        run(
            image_path=str(image),
            prompt="liver",
            output_dir=str(tmp_path / "out"),
            precision=cast(Precision, "bf16"),
        )


def test_cli_exposes_precision_choices() -> None:
    """Both CLI subcommands accept --precision with the three policy choices."""
    for subcommand in ("segment", "segment-2d"):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from biomedparse_mlx.cli import main; main()",
                subcommand,
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert "--precision {source-fp32,tf32,fast-bf16}" in completed.stdout


@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_fast_bf16_casts_compute_and_keeps_norms_and_logits_fp32(tiny_config: ModelConfig) -> None:
    """fast-bf16 uses bfloat16 linear/conv layers while keeping norms and logits FP32."""
    import mlx.core as mx

    from biomedparse_mlx.mlx_types import evaluate
    from biomedparse_mlx.model import build_model, require_finite_prediction
    from biomedparse_mlx.precision import (
        AutocastConv2d,
        AutocastLinear,
        Float32GroupNorm,
        Float32LayerNorm,
        apply_precision_policy,
    )

    model = build_model(tiny_config, precision="fast-bf16")
    assert model.precision == "fast-bf16"
    assert isinstance(model.backbone.patch_embed.proj, AutocastConv2d)
    assert model.backbone.patch_embed.proj.weight.dtype == mx.bfloat16
    assert isinstance(model.backbone.patch_embed.norm, Float32LayerNorm)
    focal_layers = model.backbone.layers[0].blocks[0].modulation.focal_layers
    assert focal_layers[0][0].weight.dtype == mx.bfloat16
    assert focal_layers[3][0].weight.dtype == mx.float32
    layer_4 = model.sem_seg_head.pixel_decoder.layer_4
    assert layer_4.weight.dtype == mx.bfloat16
    assert isinstance(layer_4.norm, Float32GroupNorm)
    predictor = model.sem_seg_head.predictor
    assert isinstance(predictor.transformer_ffn_layers[0].linear1, AutocastLinear)
    assert predictor.transformer_ffn_layers[0].linear1.weight.dtype == mx.bfloat16
    assert predictor.classifier.weight.dtype == mx.float32
    assert predictor.mask_embed.layers[-1].weight.dtype == mx.float32
    assert predictor.language_encoder.lang_proj.dtype == mx.float32

    rng = np.random.default_rng(11)
    images = mx.array(
        rng.uniform(0.0, 255.0, size=(2, tiny_config.image_size, tiny_config.image_size, 3)).astype(
            np.float32
        )
    )
    tokens = mx.array(rng.normal(size=(2, 3, tiny_config.hidden_dim)).astype(np.float32))
    prompts = PromptFeatures((Prompt(1, "liver"), Prompt(2, "spleen")), tokens)
    mx.random.seed(0)
    prediction = model(images, prompts)
    evaluate(prediction.mask_logits, prediction.existence_logits, prediction.edge_logits)
    require_finite_prediction(prediction)
    assert prediction.mask_logits.dtype == mx.float32
    assert prediction.existence_logits.dtype == mx.float32
    assert prediction.edge_logits.dtype == mx.float32

    apply_precision_policy(model, "source-fp32")
    assert model.precision == "source-fp32"
    assert model.backbone.patch_embed.proj.weight.dtype == mx.float32
    assert layer_4.weight.dtype == mx.float32


@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_load_network_supports_fast_bf16_and_restores_strict_fp32(
    tiny_config: ModelConfig, tmp_path: Path
) -> None:
    """load_network loads FP32 safetensors strictly and applies fast-bf16 after loading."""
    import mlx.core as mx

    from biomedparse_mlx.model import build_model, load_network

    weights = tmp_path / "tiny.safetensors"
    build_model(tiny_config).save_weights(str(weights))
    loaded = load_network(weights, tiny_config, precision="fast-bf16")
    assert loaded.precision == "fast-bf16"
    assert loaded.backbone.patch_embed.proj.weight.dtype == mx.bfloat16


def test_tf32_precision_runs_and_rejects_mismatched_process_state() -> None:
    """tf32 opts in before the first matmul and errors when the process disagrees."""
    tf32_code = """
import mlx.core as mx
from biomedparse_mlx.model import build_model
from biomedparse_mlx.ontology import model_config
from dataclasses import replace

cfg = replace(
    model_config(),
    image_size=32, embed_dim=8, depths=(1, 1, 1, 1), hidden_dim=32,
    heads=4, ffn_dim=64, encoder_layers=1, decoder_layers=3,
    queries=8, edge_queries=2, text_layers=2, text_context=8, text_vocabulary=32,
)
try:
    model = build_model(cfg, precision="tf32")
except ValueError as exc:
    assert "not active" in str(exc), exc
else:
    assert model.precision == "tf32"
    x = mx.full((2, 2), 1.0 + 2.0**-15, dtype=mx.float32)
    assert mx.matmul(x, mx.ones((2, 2), dtype=mx.float32))[0, 0].item() == 2.0
"""
    env = os.environ.copy()
    env.pop("MLX_ENABLE_TF32", None)
    completed = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", tf32_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    mismatch_code = """
import sys
import mlx.core as mx
x = mx.full((2, 2), 1.0 + 2.0**-15, dtype=mx.float32)
if mx.matmul(x, mx.ones((2, 2), dtype=mx.float32))[0, 0].item() != 2.0:
    sys.exit(77)
from biomedparse_mlx.model import build_model
from biomedparse_mlx.ontology import model_config
from dataclasses import replace

cfg = replace(
    model_config(),
    image_size=32, embed_dim=8, depths=(1, 1, 1, 1), hidden_dim=32,
    heads=4, ffn_dim=64, encoder_layers=1, decoder_layers=3,
    queries=8, edge_queries=2, text_layers=2, text_context=8, text_vocabulary=32,
)
for tier in ("source-fp32", "fast-bf16"):
    try:
        build_model(cfg, precision=tier)
    except ValueError as exc:
        assert "precision='tf32'" in str(exc), exc
    else:
        raise AssertionError(f"{tier} accepted a TF32 process")
"""
    env_tf32 = os.environ.copy()
    env_tf32["MLX_ENABLE_TF32"] = "1"
    mismatch = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", mismatch_code],
        env=env_tf32,
        capture_output=True,
        text=True,
        check=False,
    )
    if mismatch.returncode != 77:
        assert mismatch.returncode == 0, mismatch.stderr

    locked_fp32_code = """
import mlx.core as mx
mx.matmul(mx.ones((2, 2), dtype=mx.float32), mx.ones((2, 2), dtype=mx.float32))[0, 0].item()
from biomedparse_mlx.model import build_model
from biomedparse_mlx.ontology import model_config
from dataclasses import replace

cfg = replace(
    model_config(),
    image_size=32, embed_dim=8, depths=(1, 1, 1, 1), hidden_dim=32,
    heads=4, ffn_dim=64, encoder_layers=1, decoder_layers=3,
    queries=8, edge_queries=2, text_layers=2, text_context=8, text_vocabulary=32,
)
try:
    build_model(cfg, precision="tf32")
except ValueError as exc:
    assert "not active" in str(exc), exc
else:
    raise AssertionError("tf32 accepted a process locked to full FP32")
"""
    env_fp32 = os.environ.copy()
    env_fp32["MLX_ENABLE_TF32"] = "0"
    locked = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", locked_fp32_code],
        env=env_fp32,
        capture_output=True,
        text=True,
        check=False,
    )
    assert locked.returncode == 0, locked.stderr


@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_run_records_precision_in_details_and_receipt(
    tiny_config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """medmlx.run passes precision through segment_image and records it in details/run.json."""
    import json
    from collections.abc import Callable

    from PIL import Image
    from tokenizers import Tokenizer, models

    from biomedparse_mlx.dependency_types import callable_member
    from biomedparse_mlx.model import build_model

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    build_model(tiny_config).save_weights(str(model_dir / "biomedparse-v2.safetensors"))
    vocab = {f"t{i}": i for i in range(tiny_config.text_vocabulary - 1)}
    vocab["<|endoftext|>"] = tiny_config.text_vocabulary - 1
    vocab["liver"] = 1
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
    cast(Callable[[str], None], callable_member(tokenizer, "save"))(
        str(model_dir / "tokenizer.json")
    )
    image_path = tmp_path / "slice.png"
    Image.fromarray(np.full((16, 16), 128, dtype=np.uint8), mode="L").save(image_path)
    monkeypatch.setattr("biomedparse_mlx.image2d.model_config", lambda: tiny_config)
    monkeypatch.setattr("biomedparse_mlx.medmlx.model_config", lambda: tiny_config)

    output_dir = tmp_path / "out"
    payload = run(
        image_path=str(image_path),
        prompt="liver",
        weights_path=str(model_dir),
        output_dir=str(output_dir),
        precision="fast-bf16",
    )
    details = cast(dict[str, object], payload["details"])
    assert details["precision"] == "fast-bf16"
    receipt = json.loads((output_dir / "run.json").read_text())
    assert receipt["precision"] == "fast-bf16"

