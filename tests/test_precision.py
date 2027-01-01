"""Precision policy validation, dtype boundaries, and TF32 process checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from biomedparse_mlx.medmlx import run
from biomedparse_mlx.ontology import ModelConfig, Prompt, PromptFeatures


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
    from medmlx_core.precision_tiers import precision_layers

    from biomedparse_mlx.mlx_types import evaluate
    from biomedparse_mlx.model import build_model, require_finite_prediction
    from biomedparse_mlx.precision import apply_precision_policy

    layers = precision_layers()
    model = build_model(tiny_config, precision="fast-bf16")
    assert model.precision == "fast-bf16"
    assert isinstance(model.backbone.patch_embed.proj, layers.conv2d)
    assert model.backbone.patch_embed.proj.weight.dtype == mx.bfloat16
    assert isinstance(model.backbone.patch_embed.norm, layers.layer_norm)
    focal_layers = model.backbone.layers[0].blocks[0].modulation.focal_layers
    assert focal_layers[0][0].weight.dtype == mx.bfloat16
    assert focal_layers[3][0].weight.dtype == mx.float32
    layer_4 = model.sem_seg_head.pixel_decoder.layer_4
    assert layer_4.weight.dtype == mx.bfloat16
    assert isinstance(layer_4.norm, layers.group_norm)
    predictor = model.sem_seg_head.predictor
    assert isinstance(predictor.transformer_ffn_layers[0].linear1, layers.linear)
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
def test_load_network_applies_fast_bf16(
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


@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_run_records_precision_in_details_and_receipt(
    tiny_config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """medmlx.run passes precision through segment_image and records it in details/run.json."""
    import json

    from PIL import Image
    from tokenizers import Tokenizer, models

    from biomedparse_mlx.model import build_model

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    build_model(tiny_config).save_weights(str(model_dir / "biomedparse-v2.safetensors"))
    vocab = {f"t{i}": i for i in range(tiny_config.text_vocabulary - 1)}
    vocab["<|endoftext|>"] = tiny_config.text_vocabulary - 1
    vocab["liver"] = 1
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
    tokenizer.save(str(model_dir / "tokenizer.json"))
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
    assert receipt["weights_revision"] == details["weights_revision"]

