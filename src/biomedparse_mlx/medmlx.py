"""Host-safe MedMLX declaration; the CLI, Python API and MedMLX call the same inference action."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, cast

# MedMLX resolves path annotations at runtime when parsing CLI arguments.
from medmlx_core.declarations import EstimateImage, ModelDeclaration
from medmlx_core.files import PathLike

from biomedparse_mlx.ontology import (
    DICOM_SUFFIXES,
    IMAGE_SUFFIXES,
    NIFTI_SUFFIXES,
    Precision,
    Prompt,
    RunReceipt,
    model_config,
    parse_precision,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from medmlx_core.outputs import Artifact, OutputLabel
    from medmlx_core.typing import MlxRuntime
    from numpy.typing import NDArray

    from biomedparse_mlx.model import BioMedParse
    from biomedparse_mlx.preprocessing import Modality

type ModalityName = Literal["ct", "other"]
type CtSite = Literal["abdomen", "lung", "pelvis", "liver", "colon", "pancreas"]

_MODALITIES: tuple[ModalityName, ...] = ("ct", "other")
_CT_SITES: tuple[CtSite, ...] = ("abdomen", "colon", "liver", "lung", "pancreas", "pelvis")
_REF_VOXELS = 768 * 768 * 101
_REF_PROMPTS = 4


MODEL: ModelDeclaration = {
    "id": model_config().id,
    "label": "BioMedParse v2",
    "task": "segmentation",
    "run": "biomedparse_mlx.medmlx:run",
    "validate_arguments": "biomedparse_mlx.medmlx:validate_arguments",
    "estimate_peak_bytes": "biomedparse_mlx.medmlx:estimate_peak_bytes",
    "cohort": "biomedparse_mlx.medmlx:load_model",
    # Measured MLX peak for four prompts on a 768x768x101 abdominal CT; larger inputs need more.
    "peak_memory_gb": 3.9,
    "summary": "Text-guided 3D segmentation with native MLX and slice existence classification.",
    "example_arguments": {
        "image_path": "abdomen_ct.nii.gz",
        "modality": "ct",
        "ct_site": "abdomen",
        "prompt": "Visualization of the liver in abdominal CT imaging",
        "output_dir": "biomedparse_out",
    },
}


def estimate_peak_bytes(
    *,
    arguments: Mapping[str, object],
    images: Sequence[EstimateImage],
    device: Mapping[str, object] | None = None,
    reference_peak_bytes: int | None = None,
) -> int | None:
    """Estimate 3D volume MLX peak bytes from the measured reference working set."""
    if (
        type(reference_peak_bytes) is not int
        or reference_peak_bytes <= 0
        or len(images) != 1
        or arguments.get("weights_path") is not None
    ):
        return None
    image_path = arguments.get("image_path")
    if image_path is not None:
        if not isinstance(image_path, str | Path):
            return None
        source = Path(image_path)
        name = source.name.lower()
        suffix = source.suffix.lower()
        if not name.endswith(NIFTI_SUFFIXES) and suffix not in (".npy", ".npz"):
            return None
    shape = images[0]["shape"]
    if len(shape) != 3 or not all(type(n) is int and 0 < n < 2**31 for n in shape):
        return None
    slice_batch = arguments.get("slice_batch_size", 2)
    if type(slice_batch) is not int or slice_batch < 1:
        return None
    prompt_count = 1
    if "prompt" in arguments:
        raw_prompt = arguments["prompt"]
        if isinstance(raw_prompt, str):
            prompt_count = 1
        elif isinstance(raw_prompt, list):
            items = cast(list[object], raw_prompt)
            if not items or not all(isinstance(item, str) for item in items):
                return None
            prompt_count = len(items)
        else:
            return None
    prompt_batch = arguments.get("prompt_batch_size")
    if prompt_batch is None:
        active_prompts = prompt_count
    elif type(prompt_batch) is int and prompt_batch >= 1:
        active_prompts = min(prompt_count, prompt_batch)
    else:
        return None
    voxels = math.prod(shape)
    # Keep the measured 4-prompt 768x768x101 peak as a floor; add float32 volume and
    # active-prompt probability buffers above that reference working set.
    extra_volume = 2 * max(0, voxels - _REF_VOXELS)
    extra_prompts = max(0, active_prompts * voxels - _REF_PROMPTS * _REF_VOXELS)
    return reference_peak_bytes + 4 * (extra_volume + extra_prompts)


def validate_arguments(
    *,
    image_path: PathLike,
    prompt: str | list[str],
    labels: list[int] | None = None,
    slice_batch_size: int = 2,
    prompt_batch_size: int | None = None,
    existence_threshold: float = 0.5,
    seed: int = 0,
    modality: ModalityName | None = None,
    ct_site: CtSite | None = None,
    overwrite: bool = False,
    instance_segmentation: bool = False,
    precision: Precision = "source-fp32",
    **_: object,
) -> None:
    """Validate BioMedParse options without reading files or loading MLX."""
    from medmlx_core.errors import InvalidInputError

    parse_precision(precision)
    _check_options(
        prompt=prompt,
        labels=labels,
        slice_batch_size=slice_batch_size,
        prompt_batch_size=prompt_batch_size,
        existence_threshold=existence_threshold,
        seed=seed,
        overwrite=overwrite,
        instance_segmentation=instance_segmentation,
    )
    try:
        source = Path(image_path)
    except TypeError as error:
        raise InvalidInputError("image_path must be a file path") from error
    # A DICOM series directory is converted to NIfTI by the hub after preflight.
    # Leave unknown suffixes to the worker, which can inspect the actual file.
    if not source.name.lower().endswith(NIFTI_SUFFIXES) and source.suffix.lower() not in (
        *IMAGE_SUFFIXES, *DICOM_SUFFIXES, ".npy", ".npz",
    ):
        _check_modality(modality, ct_site)
        return
    is_nifti, is_dicom, _is_raster = _classify_input(
        source,
        modality=modality,
        ct_site=ct_site,
        instance_segmentation=instance_segmentation,
    )
    if is_nifti or is_dicom:
        _check_modality(modality, ct_site)


def _prompt_texts(value: object) -> list[str]:
    """Accept one prompt string or a nonempty list containing only prompt strings."""
    from medmlx_core.errors import InvalidInputError

    if isinstance(value, str):
        return [value]
    if not isinstance(value, list) or not value:
        raise InvalidInputError("prompt must be a string or a nonempty list of strings")
    items = cast(list[object], value)
    if not all(isinstance(item, str) for item in items):
        raise InvalidInputError("prompt must be a string or a nonempty list of strings")
    return cast(list[str], value)


def _check_modality(modality: ModalityName | None, ct_site: CtSite | None) -> ModalityName:
    """Validate raw-input windowing options without importing preprocessing."""
    from medmlx_core.errors import InvalidInputError

    if modality is None:
        raise InvalidInputError(
            'modality is required for raw NIfTI or DICOM input; pass modality="ct" or "other"'
        )
    if modality not in _MODALITIES:
        raise InvalidInputError('modality must be "ct" or "other"')
    if modality != "ct" and ct_site is not None:
        raise InvalidInputError('ct_site only applies when modality is "ct"')
    if modality == "ct" and ct_site not in _CT_SITES:
        raise InvalidInputError(f'ct_site must be one of {list(_CT_SITES)} for modality="ct"')
    return modality


def _parse_modality(
    modality: ModalityName | None, ct_site: CtSite | None
) -> tuple[Modality, str | None]:
    """Validate the raw-input windowing options; ``modality`` is required here."""
    from medmlx_core.errors import InvalidInputError

    from biomedparse_mlx.preprocessing import CT_WINDOWS, Modality

    checked = _check_modality(modality, ct_site)
    try:
        parsed = Modality(checked)
    except ValueError as error:
        raise InvalidInputError('modality must be "ct" or "other"') from error
    if parsed is Modality.CT and ct_site not in CT_WINDOWS:
        raise InvalidInputError(f'ct_site must be one of {sorted(CT_WINDOWS)} for modality="ct"')
    return parsed, ct_site


WEIGHTS_NAME = "biomedparse-v2.safetensors"
TOKENIZER_NAME = "tokenizer.json"


def _assets(weights_path: PathLike | None) -> tuple[Path, Path]:
    """Return the weights and tokenizer files of a model folder, which must hold both."""
    from medmlx_core.errors import AssetNotReadyError
    from medmlx_core.weights import weights_file

    weights = weights_file(model_config().id, weights_path, WEIGHTS_NAME)
    tokenizer = weights.parent / TOKENIZER_NAME
    if not tokenizer.is_file():
        raise AssetNotReadyError(
            f"BioMedParse model folder lacks {TOKENIZER_NAME}: {weights.parent}",
            hint="Omit weights_path to download it, or run medmlx setup biomedparse-v2.",
        )
    return weights, tokenizer


def output_artifacts(
    outputs: dict[str, str], prompts: tuple[Prompt, ...], *, is_nifti: bool, is_2d: bool
) -> dict[str, Artifact]:
    """Describe each written file; ``outputs`` holds the roles that were written.

    ``segmentation.npz`` is an array archive without an affine, so it is in
    ``pixel`` space and shares ``image_path``'s grid only when that input is not a
    NIfTI volume. The NIfTI files carry the source affine in mm. Mask labels are the
    run's prompt labels named by their prompt text; the 2D archive stores one
    boolean mask per prompt, in prompt order, rather than label values. Instance
    IDs are unnamed.
    """
    from medmlx_core.outputs import artifact

    named: list[OutputLabel] = [{"value": item.label, "name": item.text} for item in prompts]
    result: dict[str, Artifact] = {
        "mask": artifact(
            kind="binary_mask" if is_2d else "label_map",
            coordinate_space="pixel",
            grid_of=None if is_nifti else "image_path",
            labels=named,
        ),
        "metadata": artifact(kind="report", coordinate_space="not_applicable"),
    }
    if "mask_nifti" in outputs:
        result["mask_nifti"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=named,
        )
    if "instances_nifti" in outputs:
        result["instances_nifti"] = artifact(
            kind="label_map",
            coordinate_space="image_physical",
            grid_of="image_path",
            labels=[],
        )
    return result


def _build_prompts(prompt: str | list[str], labels: list[int] | None) -> tuple[Prompt, ...]:
    """Validate prompt texts and optional label IDs before inference."""
    from medmlx_core.errors import InvalidInputError

    texts = _prompt_texts(prompt)
    if labels is not None and (
        not isinstance(cast(object, labels), list) or len(labels) != len(texts)
    ):
        raise InvalidInputError("labels must be a list with one label per prompt")
    ids = list(range(1, len(texts) + 1)) if labels is None else labels
    try:
        prompts = tuple(Prompt(label, text) for label, text in zip(ids, texts, strict=True))
    except ValueError as error:
        raise InvalidInputError(str(error)) from error
    if len({item.label for item in prompts}) != len(prompts):
        raise InvalidInputError("labels must be distinct")
    return prompts


def _run_2d(
    source: Path,
    prompts: tuple[Prompt, ...],
    weights: Path,
    tokenizer: Path,
    *,
    existence_threshold: float,
    slice_batch_size: int,
    seed: int,
    prompt_batch_size: int | None,
    precision: Precision,
    windowing: tuple[Modality, str | None] | None,
    started: float,
    network: BioMedParse | None = None,
) -> tuple[dict[str, NDArray[np.generic]], RunReceipt, dict[str, Callable[[Path], None]]]:
    """Execute the 2D image/DICOM inference branch and prepare outputs."""
    import numpy as np

    from biomedparse_mlx.image2d import load_2d_image, load_dicom_slice, segment_image

    if windowing is not None:
        image = load_dicom_slice(source, modality=windowing[0], ct_site=windowing[1])
    else:
        image = load_2d_image(source)
    image_result = segment_image(
        image,
        prompts,
        weights,
        tokenizer,
        existence_threshold=existence_threshold,
        seed=seed,
        prompt_batch_size=prompt_batch_size,
        precision=precision,
        network=network,
    )
    arrays: dict[str, NDArray[np.generic]] = {
        "masks": image_result.masks,
        "probabilities": image_result.probabilities,
        "existence": image_result.existence_probabilities,
        "prompts": np.array([p.text for p in prompts]),
    }
    cfg = model_config()
    receipt = RunReceipt(
        cfg.id,
        cfg.source_revision,
        prompts,
        image_result.backend,
        precision,
        image_result.masks.shape,
        slice_batch_size,
        seed,
        existence_threshold,
        perf_counter() - started,
        prompt_batch_size=prompt_batch_size,
    )
    return arrays, receipt, {}


def _run_3d(
    source: Path,
    prompts: tuple[Prompt, ...],
    weights: Path,
    tokenizer: Path,
    *,
    slice_batch_size: int,
    prompt_batch_size: int | None,
    existence_threshold: float,
    seed: int,
    instance_segmentation: bool,
    write_instances: bool,
    precision: Precision,
    windowing: tuple[Modality, str | None] | None,
    started: float,
    network: BioMedParse | None = None,
) -> tuple[dict[str, NDArray[np.generic]], RunReceipt, dict[str, Callable[[Path], None]]]:
    """Execute the 3D NIfTI/NPZ/NPY inference branch and prepare outputs."""
    import numpy as np
    from medmlx_core.volumes import write_volume

    from biomedparse_mlx.pipeline import segment_volume
    from biomedparse_mlx.volume import load_nifti_volume, load_volume, volume_geometry

    if windowing is not None:
        volume, affine = load_nifti_volume(source, modality=windowing[0], ct_site=windowing[1])
    else:
        volume, affine = load_volume(source), None
    result = segment_volume(
        volume,
        prompts,
        weights,
        tokenizer,
        slice_batch_size=slice_batch_size,
        prompt_batch_size=prompt_batch_size,
        existence_threshold=existence_threshold,
        seed=seed,
        instance_segmentation=instance_segmentation,
        precision=precision,
        network=network,
    )
    arrays: dict[str, NDArray[np.generic]] = {
        "segs": result.labels,
        "existence": result.existence_probabilities,
    }
    if result.instances is not None:
        arrays["instances"] = result.instances
    cfg = model_config()
    receipt = RunReceipt(
        cfg.id,
        cfg.source_revision,
        prompts,
        result.backend,
        precision,
        result.labels.shape,
        slice_batch_size,
        seed,
        existence_threshold,
        perf_counter() - started,
        instance_segmentation,
        prompt_batch_size=prompt_batch_size,
        slice_axis=volume_geometry(volume).axis,
    )
    nifti: dict[str, Callable[[Path], None]] = {}
    if affine is not None:
        grid = affine
        labels_map = result.labels
        nifti["mask_nifti"] = lambda path: write_volume(path, labels_map, grid, dtype=np.uint16)
        if write_instances and result.instances is not None:
            instances = result.instances
            nifti["instances_nifti"] = lambda path: write_volume(
                path, instances, grid, dtype=np.uint16
            )
    return arrays, receipt, nifti


def run(
    *,
    image_path: PathLike,
    prompt: str | list[str],
    weights_path: PathLike | None = None,
    output_dir: PathLike,
    labels: list[int] | None = None,
    slice_batch_size: int = 2,
    prompt_batch_size: int | None = None,
    existence_threshold: float = 0.5,
    seed: int = 0,
    modality: ModalityName | None = None,
    ct_site: CtSite | None = None,
    overwrite: bool = False,
    instance_segmentation: bool = False,
    precision: Precision = "source-fp32",
) -> dict[str, object]:
    """Segment a volume or a single 2D image; write a versioned receipt alongside it.

    ``image_path`` dispatches on extension: ``.npy``/``.npz`` are already
    upstream-preprocessed numeric volumes (unchanged contract); ``.nii``/``.nii.gz``
    are raw-intensity volumes windowed with upstream's own CT/other normalization,
    selected by ``modality``/``ct_site``, and also written back as NIfTI with the
    source affine. ``.png``/``.jpg``/``.jpeg``/``.bmp``/``.tif``/``.tiff``/``.dcm``
    run upstream's separate 2D inference path (per-prompt overlapping masks, no
    cross-prompt merge); ``.dcm`` additionally requires ``modality``/``ct_site``.
    ``instance_segmentation`` opts into upstream's example-notebook edge-refined
    instance split for volume (non-2D) input only. To segment several inputs with one
    loaded model, use :func:`load_model`.

    Args:
        image_path: Input volume or image (see above).
        prompt: One text prompt, or a list of them; each is tokenized on its own.
        weights_path: Model folder containing ``biomedparse-v2.safetensors`` and
            ``tokenizer.json``. Omit to download the cached MedMLX model automatically.
        output_dir: Directory for the outputs; created if missing.
        labels: Positive integer label per prompt (1..65535, distinct), written into
            the volume output label array. Defaults to 1, 2, ... in prompt order.
        slice_batch_size: Slices per model call for volumes; ignored for 2D input.
        prompt_batch_size: Maximum prompts per decoder group, a positive integer;
            None decodes all prompts together. Image features are shared by all
            prompts; grouping bounds prompt-specific decoder activations and keeps
            one prediction head's random-sampling field at a time, not the full
            output.
        existence_threshold: Cutoff in [0, 1] on the per-slice (or per-image)
            existence probability of a prompt.
        seed: Non-negative seed for MLX's generator, which drives the attention
            sampling; the same seed reproduces a run only on the same backend,
            prompt order, input shape and batch settings. Grouped and ungrouped
            decoding can differ numerically even when random draws are preserved.
        modality: ``"ct"`` or ``"other"``; required for raw NIfTI or DICOM input and
            rejected otherwise.
        ct_site: CT window name (abdomen, lung, pelvis, liver, colon or pancreas);
            required for ``modality="ct"``, rejected otherwise.
        overwrite: Replace existing outputs instead of raising. The outputs of one
            run replace the earlier set together; a rerun removes the NIfTI files it
            does not write.
        instance_segmentation: Also write an ``instances`` array (and, for NIfTI,
            ``instances.nii.gz``).
        precision: Execution precision tier (``"source-fp32"``, ``"tf32"``, or
            ``"fast-bf16"``). ``"source-fp32"`` keeps full float32 products;
            ``"tf32"`` opts into MLX TF32 float32 products before the first
            matmul; ``"fast-bf16"`` casts backbone and decoder linear/conv2d
            weights and compute to bfloat16 while keeping norms, softmax, and
            final logits in float32.

    Returns:
        ``{"outputs": ..., "artifacts": ..., "details": ...}``. ``outputs`` maps
        ``mask`` to ``segmentation.npz`` and ``metadata`` to ``run.json``, plus
        ``mask_nifti`` (``segmentation.nii.gz``) and ``instances_nifti`` when
        written. ``artifacts`` has one entry per output: ``mask`` is a ``label_map``
        (a ``binary_mask`` for 2D input) in ``pixel`` space, ``mask_nifti`` and
        ``instances_nifti`` are label maps in ``image_physical`` space on the
        ``image_path`` grid, and ``metadata`` is a report. Mask labels are the
        prompt labels named by prompt text. The volume
        ``segmentation.npz`` holds ``segs`` (uint16 labels on the input grid, 0
        for background), ``existence`` (prompts by slices) and optionally
        ``instances``; the 2D one holds ``masks``, ``probabilities`` and
        ``existence`` per prompt, plus the prompt texts. ``details`` is the run receipt.

    Every argument, the input file and the output targets are checked before the
    automatic weights download. Paths are not locked against concurrent filesystem
    changes after that check.

    Raises:
        InvalidInputError: ``image_path`` is missing, an output exists without
            ``overwrite`` or aliases an input or another output, the input suffix or
            modality/ct_site/instance options do not fit, or an argument is invalid.
        AssetNotReadyError: The model folder is missing or lacks a file.
    """
    from medmlx_core.files import output_targets
    from medmlx_core.weights import weights_revision

    # Check every argument before downloading weights or loading MLX.
    parsed_precision = parse_precision(precision)
    case = _check_case(
        image_path=image_path,
        prompt=prompt,
        labels=labels,
        slice_batch_size=slice_batch_size,
        prompt_batch_size=prompt_batch_size,
        existence_threshold=existence_threshold,
        seed=seed,
        modality=modality,
        ct_site=ct_site,
        overwrite=overwrite,
        instance_segmentation=instance_segmentation,
    )
    # Every possible file is reserved, so a rerun cannot leave stale NIfTI outputs.
    assets = () if weights_path is None else _assets(weights_path)
    targets = output_targets(
        output_dir, _OUTPUT_FILES, overwrite=overwrite, inputs=[case.source, *assets]
    )
    if weights_path is None:
        from medmlx_core.runtime import import_mlx

        from biomedparse_mlx.precision import request_precision

        request_precision(parsed_precision)
        import_mlx()
    weights, tokenizer = assets or _assets(None)
    return _segment(
        case,
        targets,
        weights,
        tokenizer,
        slice_batch_size=slice_batch_size,
        prompt_batch_size=prompt_batch_size,
        existence_threshold=existence_threshold,
        seed=seed,
        instance_segmentation=instance_segmentation,
        precision=parsed_precision,
        revision=weights_revision(weights.parent),
    )


class BiomedParseModel:
    """One loaded BiomedParse network reused for serial inputs until :meth:`close`.

    The image encoder, text encoder and decoder load once, for one ``precision``;
    the tokenizer file is read per call, as in :func:`run`. Each :meth:`run` call
    then has the one-shot :func:`run` contract for one input. The model owns only the
    network: images, features and masks belong to each call, and MLX's buffer cache
    is cleared after each call. ``weights_revision`` is read at loading.
    """

    def __init__(
        self, *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
    ) -> None:
        """Admit and load the model folder, raising like :func:`run`."""
        from medmlx_core.runtime import import_mlx
        from medmlx_core.weights import weights_revision

        from biomedparse_mlx.model import load_network
        from biomedparse_mlx.precision import (
            check_matmul_precision,
            request_precision,
        )

        parsed = parse_precision(precision)
        request_precision(parsed)
        mx = import_mlx()
        check_matmul_precision(parsed)
        weights, tokenizer = _assets(weights_path)
        self._mx: MlxRuntime = mx
        self._precision: Precision = precision
        self._weights = weights
        self._tokenizer = tokenizer
        self._revision = weights_revision(weights.parent)
        self._network: BioMedParse | None = load_network(
            weights, model_config(), precision=parsed
        )

    def run(
        self,
        *,
        image_path: PathLike,
        prompt: str | list[str],
        output_dir: PathLike,
        labels: list[int] | None = None,
        slice_batch_size: int = 2,
        prompt_batch_size: int | None = None,
        existence_threshold: float = 0.5,
        seed: int = 0,
        modality: ModalityName | None = None,
        ct_site: CtSite | None = None,
        overwrite: bool = False,
        instance_segmentation: bool = False,
    ) -> dict[str, object]:
        """Segment one input with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        from medmlx_core.files import output_targets

        network = self._network
        if network is None:
            raise RuntimeError("BiomedParse model is closed")
        case = _check_case(
            image_path=image_path,
            prompt=prompt,
            labels=labels,
            slice_batch_size=slice_batch_size,
            prompt_batch_size=prompt_batch_size,
            existence_threshold=existence_threshold,
            seed=seed,
            modality=modality,
            ct_site=ct_site,
            overwrite=overwrite,
            instance_segmentation=instance_segmentation,
        )
        targets = output_targets(
            output_dir,
            _OUTPUT_FILES,
            overwrite=overwrite,
            inputs=[case.source, self._weights, self._tokenizer],
        )
        try:
            return _segment(
                case,
                targets,
                self._weights,
                self._tokenizer,
                slice_batch_size=slice_batch_size,
                prompt_batch_size=prompt_batch_size,
                existence_threshold=existence_threshold,
                seed=seed,
                instance_segmentation=instance_segmentation,
                precision=self._precision,
                revision=self._revision,
                network=network,
            )
        finally:
            # Return this case's freed buffers so the next case starts from the
            # resident weights alone, as a one-shot run in a new process would.
            self._mx.clear_cache()

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None
        self._mx.clear_cache()

    def __enter__(self) -> BiomedParseModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(
    *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
) -> BiomedParseModel:
    """Load BiomedParse once to segment several inputs, or for a MedMLX cohort.

    ``weights_path`` and ``precision`` have their meaning in :func:`run`. Close the
    returned model, or use it as a context manager, to release it.
    """
    return BiomedParseModel(weights_path=weights_path, precision=precision)


_OUTPUT_FILES = {
    "mask": "segmentation.npz",
    "metadata": "run.json",
    "mask_nifti": "segmentation.nii.gz",
    "instances_nifti": "instances.nii.gz",
}


@dataclass(frozen=True)
class _Case:
    """One input after argument checks: its path, kind, prompts and windowing."""

    source: Path
    prompts: tuple[Prompt, ...]
    is_nifti: bool
    is_2d: bool
    windowing: tuple[Modality, str | None] | None


def _check_options(
    *,
    prompt: str | list[str],
    labels: list[int] | None,
    slice_batch_size: int,
    prompt_batch_size: int | None,
    existence_threshold: float,
    seed: int,
    overwrite: bool,
    instance_segmentation: bool,
) -> tuple[Prompt, ...]:
    """Validate path-independent run arguments and return normalized prompts."""
    from medmlx_core.errors import InvalidInputError

    for name, flag in (("overwrite", overwrite), ("instance_segmentation", instance_segmentation)):
        if not isinstance(cast(object, flag), bool):  # JSON callers can send "false"
            raise InvalidInputError(f"{name} must be true or false")
    if prompt_batch_size is not None and (
        type(prompt_batch_size) is not int or prompt_batch_size < 1
    ):
        raise InvalidInputError("prompt_batch_size must be a positive integer or null")
    if type(slice_batch_size) is not int or slice_batch_size < 1:
        raise InvalidInputError("slice_batch_size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise InvalidInputError("seed must be a non-negative integer")
    if type(existence_threshold) not in (int, float) or not 0 <= existence_threshold <= 1:
        raise InvalidInputError("existence_threshold must be a number in [0, 1]")
    return _build_prompts(prompt, labels)


def _classify_input(
    source: Path,
    *,
    modality: ModalityName | None,
    ct_site: CtSite | None,
    instance_segmentation: bool,
) -> tuple[bool, bool, bool]:
    """Check suffix-dependent options and return ``(is_nifti, is_dicom, is_2d)``."""
    from medmlx_core.errors import InvalidInputError

    name = source.name.lower()
    is_nifti = name.endswith(NIFTI_SUFFIXES)
    suffix = source.suffix.lower()
    is_dicom = suffix in DICOM_SUFFIXES
    is_2d = suffix in IMAGE_SUFFIXES or is_dicom
    if (modality is not None or ct_site is not None) and not (is_nifti or is_dicom):
        raise InvalidInputError("modality/ct_site only apply to raw NIfTI or DICOM input")
    if not (is_nifti or is_2d) and suffix not in (".npy", ".npz"):
        raise InvalidInputError("Input must be .npy, .npz, .nii[.gz], or a 2D image/DICOM file")
    if instance_segmentation and is_2d:
        raise InvalidInputError("instance_segmentation only applies to volume (non-2D) input")
    return is_nifti, is_dicom, is_2d


def _check_case(
    *,
    image_path: PathLike,
    prompt: str | list[str],
    labels: list[int] | None,
    slice_batch_size: int,
    prompt_batch_size: int | None,
    existence_threshold: float,
    seed: int,
    modality: ModalityName | None,
    ct_site: CtSite | None,
    overwrite: bool,
    instance_segmentation: bool,
) -> _Case:
    """Validate the per-input arguments and classify the input file."""
    from medmlx_core.files import input_file

    prompts = _check_options(
        prompt=prompt,
        labels=labels,
        slice_batch_size=slice_batch_size,
        prompt_batch_size=prompt_batch_size,
        existence_threshold=existence_threshold,
        seed=seed,
        overwrite=overwrite,
        instance_segmentation=instance_segmentation,
    )
    source = input_file("image_path", image_path).resolve()
    is_nifti, is_dicom, is_2d = _classify_input(
        source,
        modality=modality,
        ct_site=ct_site,
        instance_segmentation=instance_segmentation,
    )
    windowing = _parse_modality(modality, ct_site) if is_nifti or is_dicom else None
    return _Case(source, prompts, is_nifti, is_2d, windowing)


def _segment(
    case: _Case,
    targets: dict[str, Path],
    weights: Path,
    tokenizer: Path,
    *,
    slice_batch_size: int,
    prompt_batch_size: int | None,
    existence_threshold: float,
    seed: int,
    instance_segmentation: bool,
    precision: Precision,
    revision: str | None,
    network: BioMedParse | None = None,
) -> dict[str, object]:
    """Infer one checked input, publish its outputs and describe them."""
    import numpy as np
    from medmlx_core.files import publish

    started = perf_counter()
    if case.is_2d:
        arrays, receipt, nifti = _run_2d(
            case.source,
            case.prompts,
            weights,
            tokenizer,
            existence_threshold=existence_threshold,
            slice_batch_size=slice_batch_size,
            seed=seed,
            prompt_batch_size=prompt_batch_size,
            precision=precision,
            windowing=case.windowing,
            started=started,
            network=network,
        )
    else:
        arrays, receipt, nifti = _run_3d(
            case.source,
            case.prompts,
            weights,
            tokenizer,
            slice_batch_size=slice_batch_size,
            prompt_batch_size=prompt_batch_size,
            existence_threshold=existence_threshold,
            seed=seed,
            instance_segmentation=instance_segmentation,
            write_instances=case.is_nifti and instance_segmentation,
            precision=precision,
            windowing=case.windowing,
            started=started,
            network=network,
        )
    details = asdict(receipt)
    details["weights_revision"] = revision
    writes: dict[Path, Callable[[Path], object]] = {
        targets["mask"]: lambda path: np.savez_compressed(path, allow_pickle=False, **arrays),
        targets["metadata"]: lambda path: path.write_text(
            json.dumps(details, indent=2, allow_nan=False) + "\n"
        ),
    }
    writes.update({targets[role]: write for role, write in nifti.items()})
    written = {"mask", "metadata", *nifti}
    publish(writes, remove=[path for role, path in targets.items() if role not in written])
    outputs = {"mask": str(targets["mask"]), "metadata": str(targets["metadata"])}
    outputs.update({role: str(targets[role]) for role in nifti})
    artifacts = output_artifacts(
        outputs, case.prompts, is_nifti=case.is_nifti, is_2d=case.is_2d
    )
    return {"outputs": outputs, "artifacts": artifacts, "details": details}
