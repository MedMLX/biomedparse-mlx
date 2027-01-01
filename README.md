<div align="center">

# BiomedParse

Segment 3D medical images with text prompts using Microsoft BiomedParse v2.

[![PyPI](https://img.shields.io/pypi/v/biomedparse-mlx)](https://pypi.org/project/biomedparse-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/biomedparse-mlx)](https://pypi.org/project/biomedparse-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/biomedparse-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/biomedparse-mlx/blob/v0.4.1/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/biomedparse-v2-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/biomedparse-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/biomedparse-mlx/main/docs/example-abdomen.png" alt="Abdominal CT segmented from four text prompts: liver, spleen and both kidneys" width="100%"></a>

<sub>Four text prompts label the liver, spleen and both kidneys on [AMOS22](https://doi.org/10.5281/zenodo.7262581) CT (Ji et al., 2022). Image shared under CC BY-SA 4.0.</sub>

[Model guide](https://medmlx.org/models/biomedparse-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/biomedparse-v2-mlx) · [Original model](https://github.com/microsoft/BiomedParse)

</div>

| Input | Output |
| :--- | :--- |
| Medical image + text prompts | Labeled segmentation |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `biomedparse-v2` | 1.5 GB | 3.9 GB | Four organ prompts on a 768×768×101 abdominal CT |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "biomedparse-mlx>=0.4.1"
```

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

Weights download from `MedMLX/biomedparse-v2-mlx` on first use; `medmlx setup biomedparse-v2`,
from the [MedMLX](https://github.com/MedMLX/biomedparse-mlx#use-with-medmlx)
install, downloads them ahead of time. To use your own copy, pass a folder containing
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
| `image_path` | A volume (`.npy`, upstream `.npz` with `imgs`, `.nii` or `.nii.gz`) or a 2D image (8-bit PNG, JPEG, BMP or TIFF, or a DICOM slice). The unreleased development version also rejects multi-frame and 16-bit files and applies EXIF orientation. 0.4.1 reads the first frame, ignores EXIF and requires DICOM rescale tags |
| `prompt` | One text prompt or a list. Prompts longer than 77 tokens, including the start and end tokens, are truncated; the unreleased development version also warns |
| `output_dir` | Directory for the outputs; created if missing |
| `labels` | Distinct label per prompt, 1 to 65535; defaults to 1, 2, … in prompt order |
| `modality`, `ct_site` | Required for raw NIfTI and DICOM: `"ct"` with a site (abdomen, lung, pelvis, liver, colon or pancreas), or `"other"` |
| `weights_path` | Optional model folder |
| `slice_batch_size`, `prompt_batch_size` | Slices per model call (default 2) and maximum prompts per decoder group (default all) |
| `existence_threshold`, `seed` | Existence-probability cutoff (default 0.5) and attention-sampling seed (0 to 2⁶⁴ − 1, default 0) |
| `instance_segmentation` | Also split touching same-class structures into instances (volumes only) |
| `precision` | `"source-fp32"` (default), `"tf32"` or `"fast-bf16"` execution tier |
| `overwrite` | `False` by default; existing outputs are replaced only when `True` |

| Input | Preprocessing |
| :--- | :--- |
| `.npy`, `.npz` | Must already hold upstream's modality-specific preprocessing in the 0–255 range |
| Raw NIfTI, DICOM | Windowed per slice with upstream's formulas: six fixed CT Hounsfield windows by site, or a 0.5–99.5 percentile window for other modalities |

| Input | Outputs |
| :--- | :--- |
| Volume | `outputs["mask"]` points to `segmentation.npz` (`segs`: uint16 labels on the input grid; `existence`: prompt-by-slice probabilities) and `run.json` (role `metadata`) with the source revision, prompts, settings and `slice_axis`. For NIfTI input, `outputs["mask_nifti"]` points to `segmentation.nii.gz` on the source affine. `instance_segmentation=True` adds an `instances` array and, for NIfTI input, `outputs["instances_nifti"]` |
| 2D image | `segmentation.npz` with per-prompt `masks`, `probabilities` and `existence`, following upstream's `inference_2d.py` |

- **Several prompts** on a volume are merged with per-slice mask NMS and an argmax
  against a 0.5 background. On a 2D image, masks of different prompts can overlap.
- **Instances** use upstream's edge-refined connected-component split.

### Limits

| Topic | Behavior |
| :--- | :--- |
| Slicing axis | The model slices along the first axis when the last two sizes differ by less than half their mean, otherwise along the shortest axis. `slice_axis` in `run.json` names the input axis, and `existence` indexes it. The unreleased development version orients NIfTI volumes to Z, Y, X first; 0.4.1 keeps the file's axis order, so a 512×512×N volume with N of 308 or more is not cut axially. NumPy arrays always keep their order |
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
- For interactive prompt changes, use the network, not the `load_model` object:
  `biomedparse_mlx.model.load_network(weights_file, model_config())`, with `model_config`
  from `biomedparse_mlx.ontology`. `network.encode_images(images)` returns image features
  that `network.decode_prompts(encoded, prompt_features, prompt_batch_size=2)` reuses
  without recomputing the backbone; `biomedparse_mlx.text.encode_prompts` makes
  `prompt_features`. Features from another network instance are rejected.
- Prompt batching bounds prompt-specific decoder activations and random-sampling
  fields, not total memory. Image features are shared by all prompts.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `biomedparse-v2` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.17.0"
medmlx doctor biomedparse-v2
medmlx describe biomedparse-v2
```

Read the label map from the `segs` array in `outputs/cli-liver/segmentation.npz`.

```sh
medmlx run biomedparse-v2 image_path=scan.nii.gz modality=ct ct_site=abdomen \
  'prompt=Visualization of the liver in abdominal CT imaging' 'labels:=[6]' \
  output_dir=outputs/cli-liver
```

## License

[Apache-2.0](https://github.com/MedMLX/biomedparse-mlx/blob/v0.4.1/LICENSE). See [third-party notices](https://github.com/MedMLX/biomedparse-mlx/blob/v0.4.1/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms. BiomedParse weights are CC-BY-NC-SA-4.0.
