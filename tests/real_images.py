"""External HCC-TACE and chest radiograph inputs for imaging tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from medmlx_core.volumes import read_volume
from numpy.typing import NDArray
from PIL import Image

_DEFAULT_DATA_DIR = Path.home() / ".cache/medmlx/test-data"


def test_data_path(env_var: str, filename: str) -> Path:
    """Return the configured external fixture path, or skip under pytest when absent."""
    override = os.environ.get(env_var)
    if override:
        path = Path(override).expanduser()
    elif data_dir := os.environ.get("MEDMLX_TEST_DATA"):
        path = Path(data_dir).expanduser() / filename
    else:
        path = _DEFAULT_DATA_DIR / filename
    if not path.is_file() and "pytest" in sys.modules:
        import pytest

        pytest.skip(f"External test fixture missing ({env_var} / {path})")
    return path


def xray(size: tuple[int, int]) -> NDArray[np.uint8]:
    """Resize the sourced chest radiograph to a height, width test grid."""
    with Image.open(test_data_path("MEDMLX_TEST_XRAY", "chest_xray.jpg")) as image:
        return np.asarray(image.convert("L").resize((size[1], size[0])), dtype=np.uint8)


def ct_crop() -> NDArray[np.float32]:
    """Read and window an HCC-TACE CT crop to the model's 0..255 range."""
    ct_path = test_data_path("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz")
    ct = read_volume(ct_path).data[100:104, 210:214, 55:59]
    return (np.clip(ct, -150.0, 250.0) + 150.0) * np.float32(255.0 / 400.0)


def liver_labels() -> NDArray[np.uint16]:
    """Resize three source-aligned liver and tumor slices onto the model grid."""
    ct = read_volume(test_data_path("MEDMLX_TEST_CT", "hcc_063_ct.nii.gz"))
    liver = read_volume(test_data_path("MEDMLX_TEST_LIVER", "hcc_063_liver.nii.gz"), dtype=None)
    tumor = read_volume(test_data_path("MEDMLX_TEST_TUMOR", "hcc_063_tumor.nii.gz"), dtype=None)
    if not np.allclose(liver.affine, ct.affine) or not np.allclose(tumor.affine, ct.affine):
        raise ValueError("HCC-TACE image and mask affines differ")
    liver_data = liver.data.astype(np.uint8)
    tumor_data = tumor.data.astype(np.uint8)
    if liver_data.shape != tumor_data.shape or liver_data.shape != ct.data.shape:
        raise ValueError("HCC-TACE image and mask shapes differ")
    result: list[NDArray[np.uint16]] = []
    for z in (55, 60, 65):
        labels = liver_data[80:208, 160:288, z].copy()
        labels[tumor_data[80:208, 160:288, z] > 0] = 2
        image = Image.fromarray(labels).resize((512, 512), Image.Resampling.NEAREST)
        result.append(np.asarray(image, dtype=np.uint16))
    return np.stack(result)
