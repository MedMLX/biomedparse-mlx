"""Upstream modality-specific intensity windowing/normalization parity."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pytest
from medmlx_core.volumes import read_volume
from numpy.typing import NDArray
from PIL import Image

from biomedparse_mlx.image2d import load_2d_image
from biomedparse_mlx.preprocessing import (
    CT_WINDOWS,
    Modality,
    normalize_intensity_slice,
    normalize_volume_slices,
)


class ProcessingUtils(Protocol):
    """The subset of upstream's ``inference_utils/processing_utils.py`` used here.

    Only reachable via ``sys.path`` once the pinned checkout is located, so this
    is imported dynamically (``importlib.import_module``) rather than with a
    static ``from inference_utils.processing_utils import ...`` pyright cannot
    resolve.
    """

    CT_WINDOWS: dict[str, list[float]]

    def process_intensity_image(
        self, image_data: NDArray[np.float64], is_CT: bool, site: str | None = None
    ) -> NDArray[np.uint8]:
        """Run the upstream modality-specific intensity preprocessing."""
        ...

    def read_dicom(
        self, image_path: str, is_CT: bool, site: str | None = None
    ) -> NDArray[np.uint8]:
        """Read and preprocess a DICOM image with the upstream helper."""
        ...


def _processing_utils(upstream: Path) -> ProcessingUtils:
    """Import preprocessing helpers from the selected upstream checkout."""
    import importlib

    sys.path.insert(0, str(upstream))
    return cast(ProcessingUtils, importlib.import_module("inference_utils.processing_utils"))


UPSTREAM = Path(
    os.environ.get(
        "BIOMEDPARSE_UPSTREAM",
        str(Path(__file__).resolve().parent.parent.parent / "upstream" / "BiomedParse"),
    )
)


@pytest.mark.oracle
def test_ct_windows_match_upstream() -> None:
    """Compare the supported CT window bounds with the pinned upstream checkout."""
    if not UPSTREAM.is_dir():
        pytest.skip("Pinned upstream checkout is required")
    upstream_windows = _processing_utils(UPSTREAM).CT_WINDOWS

    assert set(CT_WINDOWS) == set(upstream_windows)
    for site, bounds in CT_WINDOWS.items():
        assert list(bounds) == upstream_windows[site]


@pytest.mark.oracle
@pytest.mark.parametrize(
    "modality,ct_site",
    [(Modality.CT, "lung"), (Modality.CT, "liver"), (Modality.OTHER, None)],
)
def test_normalize_intensity_slice_matches_upstream_process_intensity_image(
    modality: Modality, ct_site: str | None
) -> None:
    """Upstream's ``process_intensity_image`` pads to square and resizes to 1024
    before stacking channels; this package stops at the windowed 0..255 array and
    resizes to the v2 model's own 512 elsewhere. A square real-image crop and
    upstream's own resize isolate the windowing math."""
    if not UPSTREAM.is_dir():
        pytest.skip("Pinned upstream checkout is required")
    skimage = pytest.importorskip("skimage")
    pytest.importorskip("SimpleITK")
    process_intensity_image = _processing_utils(UPSTREAM).process_intensity_image

    from tests.real_images import test_data_path

    if modality is Modality.CT:
        ct = read_volume(test_data_path("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz"), dtype=np.float64)
        data = ct.data[128:384, 128:384, 64]
    else:
        with Image.open(test_data_path("MEDMLX_TEST_XRAY", "chest_xray.jpg")) as image:
            xray = np.asarray(image.convert("L"), dtype=np.float64)
        data = xray[:256, :256]
    expected = process_intensity_image(data.copy(), modality is Modality.CT, ct_site)
    native = normalize_intensity_slice(data, modality=modality, ct_site=ct_site)
    # At native resolution (no resize) this package's float32 output already matches
    # upstream's float64 windowing formula to float32 precision.
    if modality is Modality.CT:
        assert ct_site is not None
        lower_bound, upper_bound = CT_WINDOWS[ct_site]
    else:
        lower_bound, upper_bound = (
            np.percentile(data[data > 0], 0.5),
            np.percentile(data[data > 0], 99.5),
        )
    clipped = np.clip(data, lower_bound, upper_bound)
    pre_resize = (clipped - clipped.min()) / (clipped.max() - clipped.min()) * 255.0
    np.testing.assert_allclose(native, pre_resize.astype(np.float32), atol=1e-3, rtol=1e-5)
    # Feeding that same float32 array through upstream's own resize then isolates any
    # residual float32-vs-float64 rounding at the final uint8 cast, which this package
    # never performs in its own pipeline (it resizes to the v2 model's 512 in MLX,
    # oracle-tested separately in test_metal.py): allow the resulting handful of
    # exactly-1-off pixels at interpolated half-integer boundaries.
    resized = np.asarray(
        skimage.transform.resize(
            native, (1024, 1024), order=3, mode="constant", preserve_range=True, anti_aliasing=True
        ),
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(expected[..., 0], expected[..., 1])
    difference = np.abs(resized.astype(np.int16) - expected[..., 0].astype(np.int16))
    assert difference.max() <= 1
    assert float(np.mean(difference == 0, dtype=np.float64)) > 0.999


@pytest.mark.oracle
def test_load_dicom_slice_matches_upstream_read_dicom() -> None:
    """Real-world fixture: upstream's ``read_dicom`` on the shipped CT example."""
    dicom_path = UPSTREAM / "examples" / "CT_lung_nodule.dcm"
    if not dicom_path.is_file():
        pytest.skip("Pinned upstream example DICOM is required")
    skimage = pytest.importorskip("skimage")
    pytest.importorskip("SimpleITK")
    read_dicom = _processing_utils(UPSTREAM).read_dicom
    import pydicom

    dataset = pydicom.dcmread(dicom_path.as_posix())
    intensities = dataset.pixel_array * dataset.RescaleSlope + dataset.RescaleIntercept
    assert intensities.shape[0] == intensities.shape[1]  # square; padding is a no-op

    expected = read_dicom(dicom_path.as_posix(), True, "lung")
    native = normalize_intensity_slice(
        np.asarray(intensities), modality=Modality.CT, ct_site="lung"
    )
    lower_bound, upper_bound = CT_WINDOWS["lung"]
    clipped = np.clip(intensities, lower_bound, upper_bound)
    pre_resize = (clipped - clipped.min()) / (clipped.max() - clipped.min()) * 255.0
    np.testing.assert_allclose(native, pre_resize.astype(np.float32), atol=1e-3, rtol=1e-5)
    resized = np.asarray(
        skimage.transform.resize(
            native, (1024, 1024), order=3, mode="constant", preserve_range=True, anti_aliasing=True
        ),
        dtype=np.uint8,
    )
    difference = np.abs(resized.astype(np.int16) - expected[..., 0].astype(np.int16))
    assert difference.max() <= 1
    assert float(np.mean(difference == 0, dtype=np.float64)) > 0.999


@pytest.mark.parametrize(("modality", "site"), [(Modality.CT, "abdomen"), (Modality.OTHER, None)])
def test_blank_slice_normalizes_to_zeros(modality: Modality, site: str | None) -> None:
    """A blank slice inside a volume is zeros; the others match the single-slice result."""
    rng = np.random.default_rng(0)
    volume = rng.integers(-300, 400, (4, 6, 7)).astype(np.int16)
    volume[2] = -1000 if modality is Modality.CT else 0
    result = normalize_volume_slices(volume, 0, modality=modality, ct_site=site)
    assert not result[2].any()
    for index in (0, 1, 3):
        expected = normalize_intensity_slice(volume[index], modality=modality, ct_site=site)
        np.testing.assert_array_equal(result[index], expected)
    with pytest.raises(ValueError, match="no intensity range"):
        normalize_volume_slices(np.zeros_like(volume), 0, modality=modality, ct_site=site)
    with pytest.raises(ValueError, match="no intensity range"):
        normalize_intensity_slice(volume[2], modality=modality, ct_site=site)


def test_load_2d_image_refuses_16_bit_color(tmp_path: Path) -> None:
    """Pillow opens 16-bit color as RGB and keeps only the high byte."""
    path = tmp_path / "color16.png"
    path.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000011002000000c0e78f9d"
        "0000000f49444154789c63103209ab98b507000627026b0eded57a0000000049454e44ae426082"
    ))
    with pytest.raises(ValueError, match="8-bit"):
        load_2d_image(path)


@pytest.mark.parametrize(("photometric", "output"), [
    ("MONOCHROME1", [[255, 170], [85, 0]]),
    ("MONOCHROME2", [[0, 85], [170, 255]]),
])
def test_dicom_without_rescale_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photometric: str, output: list[list[int]]
) -> None:
    from types import SimpleNamespace

    from biomedparse_mlx.image2d import load_dicom_slice

    path = tmp_path / "slice.dcm"
    path.touch()
    dataset = SimpleNamespace(
        pixel_array=np.array([[0, 1], [2, 3]], dtype=np.uint16),
        PhotometricInterpretation=photometric,
    )

    def read_dataset(path: str) -> SimpleNamespace:
        return dataset

    monkeypatch.setattr("pydicom.dcmread", read_dataset)
    actual = load_dicom_slice(path, modality=Modality.CT, ct_site="abdomen")
    np.testing.assert_array_equal(actual, output)
