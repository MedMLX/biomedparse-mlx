"""Canonical BioMedParse model definition and typed inference objects."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING, Literal

from medmlx_core.precision_tiers import (
    PRECISIONS as PRECISIONS,
)
from medmlx_core.precision_tiers import (
    Precision as Precision,
)
from medmlx_core.precision_tiers import (
    parse_precision as parse_precision,
)

if TYPE_CHECKING:
    import numpy as np
    from mlx.core import array
    from numpy.typing import NDArray


NIFTI_SUFFIXES = (".nii", ".nii.gz")
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
DICOM_SUFFIXES = frozenset({".dcm"})


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Architecture, source pins and sampling constants from ``data/model.json``.

    ``pixel_mean`` and ``pixel_std`` are on the 0..255 intensity scale.
    ``queries`` counts all decoder queries, of which the last ``edge_queries`` feed
    the edge channel and the rest the segmentation masks. ``mask_threshold``,
    ``sample_ratio`` and ``base_temperature`` parameterize the Boltzmann attention
    sampling (see ``BoltzFormer``).
    """

    id: str
    source_repo: str
    source_revision: str
    image_size: int
    embed_dim: int
    depths: tuple[int, ...]
    focal_levels: int
    focal_window: int
    hidden_dim: int
    heads: int
    ffn_dim: int
    encoder_layers: int
    decoder_layers: int
    queries: int
    edge_queries: int
    text_layers: int
    text_context: int
    text_vocabulary: int
    pixel_mean: tuple[float, ...]
    pixel_std: tuple[float, ...]
    mask_threshold: float
    sample_ratio: float
    base_temperature: float

    @property
    def channels(self) -> tuple[int, ...]:
        """Backbone stage widths: ``embed_dim`` doubled at each of the four stages."""
        return tuple(self.embed_dim * 2**i for i in range(4))


@cache
def model_config() -> ModelConfig:
    """Parse the single packaged model definition; fail on unknown/missing fields."""
    raw = json.loads(files("biomedparse_mlx.data").joinpath("model.json").read_text())
    for key in ("depths", "pixel_mean", "pixel_std"):
        raw[key] = tuple(raw[key])
    return ModelConfig(**raw)


def is_seed(value: object) -> bool:
    """Return whether MLX's generator accepts ``value`` as a seed: an integer in [0, 2**64)."""
    return type(value) is int and 0 <= value < 2**64


@dataclass(frozen=True, slots=True)
class Prompt:
    """One text prompt and the integer label it writes into the output volume.

    ``label`` is in 1..65535 (0 is background) and must be unique within a run.
    ``text`` is a nonempty string; ``[SEP]`` is rejected so one prompt always
    means one text. Sentence count is not checked.
    """

    label: int
    text: str

    def __post_init__(self) -> None:
        """Require one nonempty prompt and a nonzero uint16 label."""
        if type(self.label) is not int or not 1 <= self.label <= 65535:
            raise ValueError("Prompt label must be an integer in 1..65535")
        if type(self.text) is not str or not self.text.strip() or "[SEP]" in self.text:
            raise ValueError("Each Prompt requires one nonempty text without [SEP]")


@dataclass(frozen=True, slots=True)
class PromptFeatures:
    """Projected language tokens; relationship to labels survives the decoder.

    ``tokens`` is ``(len(prompts), length, hidden_dim)``, one sequence per prompt in
    the same order as ``prompts``.
    """

    prompts: tuple[Prompt, ...]
    tokens: array

    def __post_init__(self) -> None:
        """Check unique prompt labels and one token sequence per prompt."""
        if not self.prompts or len({p.label for p in self.prompts}) != len(self.prompts):
            raise ValueError("PromptFeatures requires distinct, nonempty prompt bindings")
        if self.tokens.ndim != 3 or self.tokens.shape[0] != len(self.prompts):
            raise ValueError("Each prompt must bind one projected token sequence")


@dataclass(frozen=True, slots=True)
class SlicePrediction:
    """Raw per-(image, prompt) model outputs, image-major and prompt-minor.

    ``mask_logits`` and ``edge_logits`` are ``(images * prompts, h, w)`` logits at the
    pixel decoder's finest resolution; ``existence_logits`` is ``(images * prompts,)``.
    """

    mask_logits: array
    existence_logits: array
    edge_logits: array


@dataclass(frozen=True, slots=True)
class AttentionReplay:
    """Upstream sampled blocked positions for controlled numerical comparisons.

    One bool array per decoder layer plus one for the final head, each shaped like
    the decoder's attention mask; True means the position is disallowed.
    """

    blocked: tuple[array, ...]


@dataclass(frozen=True, slots=True)
class Volume:
    """Already modality-preprocessed intensities on the caller's original array grid.

    A finite, nonempty 3D array of real numbers in 0..255. Axis order is the
    caller's; the slicing axis is derived from the shape (``axis_from_shape``).
    """

    data: NDArray[
        np.int8
        | np.int16
        | np.int32
        | np.int64
        | np.uint8
        | np.uint16
        | np.uint32
        | np.uint64
        | np.float16
        | np.float32
        | np.float64
        | np.longdouble
    ]

    def __post_init__(self) -> None:
        """Require finite, nonempty 3D intensities on the 0 to 255 scale."""
        import numpy as np

        if self.data.ndim != 3 or min(self.data.shape) < 1:
            raise ValueError("Input must be one nonempty three-dimensional volume")
        if self.data.dtype.kind not in "uif":
            raise ValueError("Input volume must contain finite real intensities")
        # Both extrema propagate NaN and expose infinities without a volume-sized mask.
        low, high = self.data.min(), self.data.max()
        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError("Input volume must contain finite real intensities")
        if low < 0 or high > 255:
            raise ValueError("Provide upstream modality-preprocessed intensities in 0..255")


@dataclass(frozen=True, slots=True)
class VolumeGeometry:
    """How a volume maps to square model slices and back.

    ``axis`` is the slicing axis, ``plane_shape`` the in-plane ``(height, width)``,
    ``padding`` the zero padding ``((top, bottom), (left, right))`` that makes the
    plane a square of side ``square_size``.
    """

    axis: int
    original_shape: tuple[int, int, int]
    plane_shape: tuple[int, int]
    padding: tuple[tuple[int, int], tuple[int, int]]
    square_size: int


@dataclass(frozen=True, slots=True)
class Segmentation:
    """Volume result: ``labels`` has the input shape, with 0 as background.

    ``existence_probabilities`` is float32 ``(prompts, slices)`` along the slicing axis.
    """

    labels: NDArray[np.uint16]
    existence_probabilities: NDArray[np.float32]
    prompts: tuple[Prompt, ...]
    backend: Literal["mlx"]
    # Edge-refined 3D instance split (upstream's example notebook); opt-in only.
    instances: NDArray[np.uint16] | None = None


@dataclass(frozen=True, slots=True)
class ImageSegmentation:
    """Per-prompt overlapping masks, as upstream's 2D ``inference_2d.py`` reports them.

    ``masks`` (bool) and ``probabilities`` (float32) are ``(prompts, H, W)`` on the
    input image grid; ``existence_probabilities`` is ``(prompts,)``.
    """

    masks: NDArray[np.bool_]
    probabilities: NDArray[np.float32]
    existence_probabilities: NDArray[np.float32]
    prompts: tuple[Prompt, ...]
    backend: Literal["mlx"]


@dataclass(frozen=True, slots=True)
class RunReceipt:
    """Provenance and settings of one run, serialized to ``run.json``.

    ``shape`` is the output label array shape (the mask array shape for 2D input).
    ``slice_axis`` is the volume axis the model sliced along, which the ``existence``
    array indexes; it is None for 2D input.
    ``elapsed_seconds`` is wall-clock time from reading the input to the finished
    segmentation: it includes input loading, model loading, inference and
    postprocessing, but not the automatic weights download before it or the
    output writes after it.
    """

    model: str
    source_revision: str
    prompts: tuple[Prompt, ...]
    backend: str
    precision: str
    shape: tuple[int, ...]
    slice_batch_size: int
    seed: int
    existence_threshold: float
    elapsed_seconds: float
    instance_segmentation: bool = False
    prompt_batch_size: int | None = None
    slice_axis: int | None = None
