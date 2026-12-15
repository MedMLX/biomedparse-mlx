<div align="center">

# BiomedParse

Segment 3D medical images with text prompts using Microsoft BiomedParse v2.

[![PyPI](https://img.shields.io/pypi/v/biomedparse-mlx)](https://pypi.org/project/biomedparse-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/biomedparse-mlx)](https://pypi.org/project/biomedparse-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/biomedparse-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/biomedparse-mlx/blob/v0.3.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/biomedparse-v2-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/biomedparse-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/biomedparse-mlx/main/docs/example-abdomen.png" alt="Abdominal CT segmented from four text prompts: liver, spleen and both kidneys" width="100%"></a>

<sub>Four text prompts label the liver, spleen and both kidneys on [AMOS22](https://doi.org/10.5281/zenodo.7262581) CT (Ji et al., 2022). Image shared under CC BY-SA 4.0.</sub>

[Model guide](https://medmlx.org/models/biomedparse-mlx/) · [Weights](https://huggingface.co/MedMLX/biomedparse-v2-mlx) · [Original model](https://github.com/microsoft/BiomedParse)

</div>

| Input | Output |
| :--- | :--- |
| Medical image + text prompts | Labeled segmentation |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `biomedparse-v2` | 1.5 GB | 3.9 GB | Four organ prompts on a 768×768×101 abdominal CT |

## Install

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "biomedparse-mlx>=0.3.1"
```

The `precision` argument and the `slice_axis` field in `run.json` require the [development version](https://github.com/MedMLX/biomedparse-mlx/tree/dev).

## Run

```python
from biomedparse_mlx import run

result = run(
    image_path="scan.nii.gz",
    modality="ct",
    ct_site="abdomen",
    prompt="Visualization of the liver in abdominal CT imaging",
    labels=[6],
    output_dir="outputs/liver",
)
print(result["outputs"]["mask"])
```

Weights download from `MedMLX/biomedparse-v2-mlx` on first use; `medmlx setup biomedparse-v2`
downloads them ahead of time. To use your own copy, pass a folder containing
`biomedparse-v2.safetensors` and `tokenizer.json` as `weights_path`.

To segment several images with one loaded model, use `load_model`. It takes
`weights_path` and `precision`; each `model.run` call takes the other arguments of `run`:

```python
from biomedparse_mlx import load_model

with load_model() as model:
    for case in ["case1", "case2"]:
        model.run(
            image_path=f"{case}.nii.gz",
            modality="ct",
            ct_site="abdomen",
            prompt="Visualization of the liver in abdominal CT imaging",
            output_dir=f"outputs/{case}",
        )
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | A volume (`.npy`, upstream `.npz` with `imgs`, `.nii` or `.nii.gz`) or a 2D image (PNG, JPEG, BMP, TIFF or DICOM) |
| `prompt` | One text prompt or a list of them |
| `output_dir` | Directory for the outputs; created if missing |
| `labels` | Distinct label per prompt, 1 to 65535; defaults to 1, 2, … in prompt order |
| `modality`, `ct_site` | Required for raw NIfTI and DICOM: `"ct"` with a site (abdomen, lung, pelvis, liver, colon or pancreas), or `"other"` |
| `weights_path` | Optional model folder |
| `slice_batch_size`, `prompt_batch_size` | Slices per model call (default 2) and maximum prompts per decoder group (default all) |
| `existence_threshold`, `seed` | Existence-probability cutoff (default 0.5) and attention-sampling seed (default 0) |
| `instance_segmentation` | Also split touching same-class structures into instances (volumes only) |
| `precision` | `"source-fp32"` (default), `"tf32"` or `"fast-bf16"` execution tier |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |

| Input | Preprocessing |
| :--- | :--- |
| `.npy`, `.npz` | Must already hold upstream's modality-specific preprocessing in the 0–255 range |
| Raw NIfTI, DICOM | Windowed per slice with upstream's formulas: six fixed CT Hounsfield windows by site, or a 0.5–99.5 percentile window for other modalities |

| Input | Outputs |
| :--- | :--- |
| Volume | `segmentation.npz` (`segs`: uint16 labels on the input grid; `existence`: prompt-by-slice probabilities) and `run.json` (role `metadata`) with the source revision, prompts, settings and `slice_axis`. NIfTI input also gets `segmentation.nii.gz` on the source affine. `instance_segmentation=True` adds an `instances` array (and `instances.nii.gz`) |
| 2D image | `segmentation.npz` with per-prompt `masks`, `probabilities` and `existence`, following upstream's `inference_2d.py` |

- **Several prompts** on a volume are merged with per-slice mask NMS and an argmax
  against a 0.5 background. On a 2D image, masks of different prompts can overlap.
- **Instances** use upstream's edge-refined connected-component split.

### Limits

| Topic | Behavior |
| :--- | :--- |
| Slicing axis | Upstream's shape rule picks it from the array shape alone: axis 0 when axes 1 and 2 differ by less than 50% of their mean, otherwise the shortest axis. A 512×512×N NIfTI with N of 308 or more is cut along axis 0, not axially. `slice_axis` in `run.json` names it, and `existence` indexes it |
| Blank slices | A slice that is constant after the CT window, or has no positive intensities for another modality, becomes zeros. A volume or 2D image with no intensity range at all is rejected |
| 2D images | The released checkpoint is trained for 3D modalities, so 2D accuracy is not established |
| Reproducibility | Keep the seed, backend, prompt order, image shape and batch settings fixed. MLX and Torch use different random streams |

### Command line

```bash
biomedparse-mlx segment \
  --image-path scan.npy --weights-path weights \
  --prompt 'Visualization of the liver in abdominal CT imaging' --labels 6 \
  --output-dir outputs/liver
```

`segment-2d` does the same for a 2D image and takes no `--slice-batch-size` or
`--instance-segmentation`. Give several values after `--prompt` and `--labels` for several
structures; the other options are the `run` arguments with hyphens, and boolean options
take `--overwrite` or `--no-overwrite`.

### Python API

- `biomedparse_mlx.pipeline.segment_volume` and `biomedparse_mlx.image2d.segment_image`
  run the same pipeline on preprocessed arrays; `segment_volume` also takes progress and
  cancellation callbacks.
- For interactive prompt changes, `model.encode_images(images)` returns image features
  that `model.decode_prompts(encoded, prompt_features, prompt_batch_size=2)` reuses
  without recomputing the backbone. Features from another model instance are rejected.
- Prompt batching bounds prompt-specific decoder activations and random-sampling
  fields, not total memory. Image features are shared by all prompts.

## Use with MedMLX

Use the [MedMLX MCP server](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `biomedparse-v2` from an MCP client. Weights download on first use.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]"
MEDMLX="$(uv tool dir --bin --color never)/medmlx"
mkdir -p "$HOME/medmlx-work"
claude mcp add --scope user medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"
```

For Codex, use `codex mcp add medmlx -- "$MEDMLX" serve --root "$HOME/medmlx-work"`. Other MCP clients take the same command and arguments. The same install provides the `medmlx` CLI, for example `medmlx describe biomedparse-v2`.

> **For AI agents:** prefer the MedMLX MCP tools (`list_models`, `describe_model`, `model_readiness`, `run_model`, `get_job`) over writing Python against this package.

## License

[Apache-2.0](https://github.com/MedMLX/biomedparse-mlx/blob/v0.3.1/LICENSE). See [third-party notices](https://github.com/MedMLX/biomedparse-mlx/blob/v0.3.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms. BiomedParse weights are CC-BY-NC-SA-4.0.
