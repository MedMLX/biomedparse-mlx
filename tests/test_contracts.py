"""Runner argument rejection before the automatic weights download."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.outputs import validate_outputs

from biomedparse_mlx.dependency_types import callable_member
from biomedparse_mlx.medmlx import MODEL, output_artifacts, run
from biomedparse_mlx.ontology import Prompt
from biomedparse_mlx.pipeline import instance_labels


def test_describe_example_accepts_raw_ct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the published example through input and CT window selection."""
    example = cast(dict[str, object], MODEL["example_arguments"])
    monkeypatch.chdir(tmp_path)
    Path(str(example["image_path"])).touch()

    def download(model_id: str) -> Path:
        raise FileNotFoundError(model_id)

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", download)
    with pytest.raises(FileNotFoundError, match="biomedparse-v2"):
        cast(Callable[..., object], run)(**example)


@pytest.mark.parametrize(
    ("image", "threshold", "overwrite", "existing", "error"),
    [
        ("image.txt", 0.5, False, False, InvalidInputError),
        ("image.png", 1.5, False, False, InvalidInputError),
        ("image.png", 0.5, "false", False, InvalidInputError),
        ("image.png", 0.5, False, True, InvalidInputError),
    ],
    ids=["suffix", "range", "boolean", "existing output"],
)
def test_run_checks_arguments_before_downloading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    image: str,
    threshold: float,
    overwrite: object,
    existing: bool,
    error: type[Exception],
) -> None:
    """Refuse a bad argument without starting the automatic weights download."""

    def download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id} before checking arguments")

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", download)
    for name in ("image.txt", "image.png"):
        (tmp_path / name).write_bytes(b"unread")
    output_dir = tmp_path / "out"
    if existing:
        output_dir.mkdir()
        (output_dir / "segmentation.npz").write_bytes(b"intact")
    with pytest.raises(error):
        run(
            image_path=str(tmp_path / image),
            prompt="liver",
            output_dir=str(output_dir),
            existence_threshold=threshold,
            # JSON callers can send a string; the runner must reject it.
            overwrite=cast(bool, overwrite),
        )


def test_output_artifacts_name_each_written_file() -> None:
    """Each output role is described: prompt labels on masks, source grid on NIfTI."""
    prompts = (Prompt(3, "liver"), Prompt(5, "spleen"))
    outputs = {
        "mask": "segmentation.npz",
        "metadata": "run.json",
        "mask_nifti": "segmentation.nii.gz",
        "instances_nifti": "instances.nii.gz",
    }
    artifacts = output_artifacts(outputs, prompts, is_nifti=True, is_2d=False)
    _, checked = validate_outputs({"outputs": outputs, "artifacts": artifacts})
    labels = [{"value": 3, "name": "liver"}, {"value": 5, "name": "spleen"}]
    assert checked["mask_nifti"]["kind"] == "label_map"
    assert checked["mask_nifti"].get("labels") == labels
    assert checked["mask_nifti"].get("grid_of") == "image_path"
    assert checked["mask_nifti"]["coordinate_space"] == "image_physical"
    assert checked["mask"].get("grid_of") is None
    assert checked["instances_nifti"].get("labels") == []
    two_d = output_artifacts({"mask": "m", "metadata": "r"}, prompts, is_nifti=False, is_2d=True)
    assert two_d["mask"]["kind"] == "binary_mask"
    assert two_d["mask"].get("grid_of") == "image_path"


def test_instance_labels_match_all_face_neighbor_ties() -> None:
    """Exhaust every subset of the six neighbors competing for an edge voxel."""
    import skimage.measure
    import skimage.segmentation
    from numpy.typing import NDArray

    labels = np.zeros((4 * 64, 3, 3), dtype=np.uint16)
    edges = np.zeros_like(labels)
    for subset in range(64):
        z = 4 * subset + 1
        labels[z, 1, 1] = edges[z, 1, 1] = 1
        neighbors = ((z - 1, 1, 1), (z + 1, 1, 1), (z, 0, 1), (z, 2, 1), (z, 1, 0), (z, 1, 2))
        for index, position in enumerate(neighbors):
            if subset & (1 << index):
                labels[position] = index + 2
    label = cast(Callable[..., NDArray[np.int64]], callable_member(skimage.measure, "label"))
    expand = cast(
        Callable[..., NDArray[np.int64]], callable_member(skimage.segmentation, "expand_labels")
    )
    components = label(labels * (edges == 0), connectivity=1)
    expected = (expand(components, distance=1) * (labels > 0)).astype(np.uint16)
    np.testing.assert_array_equal(instance_labels(labels, edges), expected, strict=True)


def test_instance_ids_fit_before_narrowing() -> None:
    """The 65535th isolated component fits and one more must be rejected."""
    labels = np.zeros((1, 512, 512), dtype=np.uint16)
    labels[:, ::2, ::2] = 1
    edges = np.zeros_like(labels)
    with pytest.raises(ValueError, match="65535"):
        instance_labels(labels, edges)
    labels[0, 0, 0] = 0
    assert instance_labels(labels, edges).max() == np.iinfo(np.uint16).max


def test_instance_labels_crop_matches_full_array() -> None:
    """Cropping to the foreground bounding box leaves the split unchanged, borders included."""
    import skimage.measure
    import skimage.segmentation
    from numpy.typing import NDArray

    labels = np.zeros((9, 10, 11), dtype=np.uint16)
    labels[0:2, 0:3, 0:3] = 1
    labels[4:6, 4:7, 5:8] = 2
    labels[0, 6, 7] = 1
    edges = np.zeros_like(labels)
    edges[1, 1, 1] = 1
    edges[5, 5, 6] = 1
    label = cast(Callable[..., NDArray[np.int64]], callable_member(skimage.measure, "label"))
    expand = cast(
        Callable[..., NDArray[np.int64]], callable_member(skimage.segmentation, "expand_labels")
    )
    expected = (
        expand(label(labels * (edges == 0), connectivity=1), distance=1) * (labels > 0)
    ).astype(np.uint16)
    np.testing.assert_array_equal(instance_labels(labels, edges), expected)
    assert not instance_labels(np.zeros_like(labels), edges).any()
