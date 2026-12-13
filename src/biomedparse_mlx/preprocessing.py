"""Upstream modality-specific intensity preprocessing.

Ports the windowing/normalization math from upstream's
``inference_utils/processing_utils.py::process_intensity_image``: CT applies a
site-specific Hounsfield window, other modalities use a 0.5-99.5 percentile
window over the positive intensities. Both branches then clip and rescale to
0..255 using the clipped slice's own min/max, following upstream's formula.

Upstream's ``process_intensity_image`` also pads to square and resizes to a
fixed 1024x1024 before stacking into 3 channels; that sizing is specific to
that (unused-by-v2) legacy utility, not to the v2 model, which upstream's own
``inference.py``/``inference_2d.py`` always resize to 512. This module stops
at the 0..255 intensity array so callers can continue through this package's
own v2-consistent padding and resize (``volume.py``, ``image2d.py``).
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

CT_WINDOWS: dict[str, tuple[float, float]] = {
    "abdomen": (-150, 250),
    "lung": (-1000, 1000),
    "pelvis": (-55, 200),
    "liver": (-25, 230),
    "colon": (-68, 187),
    "pancreas": (-100, 200),
}


class Modality(StrEnum):
    """Upstream's binary ``is_CT`` switch; every other modality shares one branch."""

    CT = "ct"
    OTHER = "other"


def _validate_modality(modality: Modality, ct_site: str | None) -> tuple[float, float] | None:
    """Validate modality/site options and return fixed CT bounds, or None for ``OTHER``."""
    if modality is Modality.CT:
        if ct_site is None:
            raise ValueError(f"Choose a CT site from {sorted(CT_WINDOWS)}")
        if ct_site not in CT_WINDOWS:
            raise ValueError(f"Unknown CT site {ct_site!r}; choose from {sorted(CT_WINDOWS)}")
        return CT_WINDOWS[ct_site]
    if ct_site is not None:
        raise ValueError("ct_site only applies to CT modality")
    return None


def _rescale_clipped_slices(
    clipped: NDArray[np.float64], out: NDArray[np.float32] | None
) -> NDArray[np.float32] | None:
    """Rescale clipped values directly into the destination slice."""
    cmin = clipped.min(axis=(-2, -1), keepdims=True)
    cmax = clipped.max(axis=(-2, -1), keepdims=True)
    span = cmax - cmin
    if not np.all(np.isfinite(span)):
        raise ValueError("Slice has no intensity range after windowing")
    if np.any(span <= 0):
        return None
    clipped -= cmin
    clipped /= span
    # Keep the multiplication in float64 and round once, directly into the volume.
    if out is None:
        out = np.empty_like(clipped, dtype=np.float32)
    np.multiply(clipped, 255.0, out=out)
    return out


def _normalize_slice(
    data: NDArray[np.floating | np.integer],
    ct_window: tuple[float, float] | None,
    out: NDArray[np.float32] | None = None,
) -> NDArray[np.float32] | None:
    """Window and rescale one 2D slice in float64 precision, returning float32.

    Returns None for a blank slice: constant after the CT window, or without
    positive intensities for another modality.
    """
    if ct_window is not None:
        lower, upper = ct_window
        # Cast during clipping so a raw int16 CT needs only one float64 work slice.
        values = np.clip(data, lower, upper, dtype=np.float64)
    else:
        values = data.astype(np.float64)
        positive = values[values > 0]
        if positive.size == 0:
            return None
        lo, hi = np.percentile(positive, (0.5, 99.5), overwrite_input=True)
        np.clip(values, float(lo), float(hi), out=values)
    return _rescale_clipped_slices(values, out)


def normalize_intensity_slice(
    data: NDArray[np.floating | np.integer],
    *,
    modality: Modality,
    ct_site: str | None,
) -> NDArray[np.float32]:
    """Clip and rescale one 2D intensity slice to 0..255, following upstream's formula.

    Args:
        data: One 2D slice of raw intensities (HU for CT).
        modality: ``CT`` windows to the Hounsfield range of ``ct_site``; ``OTHER``
            windows to the 0.5th..99.5th percentiles of the positive intensities.
        ct_site: Key of ``CT_WINDOWS``; required for CT and rejected otherwise.

    Returns:
        Float32 array of the slice's shape. Finite, nonconstant clipped data is
        rescaled using its own minimum and maximum to span 0..255.

    Raises:
        ValueError: ``data`` is not 2D, the CT site is missing or unknown,
            ``ct_site`` is given for a non-CT modality, the slice is non-finite,
            or the whole image has no intensity range (constant after the CT
            window, or no positive intensities for another modality).
    """
    if data.ndim != 2:
        raise ValueError("normalize_intensity_slice requires a single 2D slice")
    normalized = _normalize_slice(data, _validate_modality(modality, ct_site))
    if normalized is None:
        raise ValueError("Image has no intensity range after windowing")
    return normalized


def normalize_volume_slices(
    data: NDArray[np.floating | np.integer],
    axis: int,
    *,
    modality: Modality,
    ct_site: str | None,
) -> NDArray[np.float32]:
    """Apply upstream's per-slice windowing along ``axis``, preserving the volume shape.

    Each slice along ``axis`` is windowed independently (see
    :func:`normalize_intensity_slice`), so percentiles and min/max are per slice.
    A blank slice (constant after the CT window, or without positive intensities
    for another modality) becomes zeros.
    Converts one slice at a time to float64 and stores results directly into a
    preallocated float32 array so peak host memory stays bounded to one volume.
    Returns float32 with ``data``'s shape.

    Raises:
        ValueError: ``data`` is not a nonempty 3D volume, the modality options are
            invalid, a slice is non-finite, or no slice has an intensity range.
    """
    if data.ndim != 3 or min(data.shape) < 1:
        raise ValueError("normalize_volume_slices requires one nonempty 3D volume")
    ct_window = _validate_modality(modality, ct_site)
    moved = np.moveaxis(data, axis, 0)
    depth, height, width = moved.shape
    # Preserve per-slice Fortran memory order (e.g. NIfTI volumes along axis 2).
    if moved[0].flags.f_contiguous and not moved[0].flags.c_contiguous:
        normalized = np.empty((depth, width, height), dtype=np.float32).transpose(0, 2, 1)
    else:
        normalized = np.empty((depth, height, width), dtype=np.float32)
    blank = 0
    for index in range(depth):
        if _normalize_slice(moved[index], ct_window, normalized[index]) is None:
            normalized[index] = 0
            blank += 1
    if blank == depth:
        raise ValueError("Volume has no intensity range after windowing")
    return np.moveaxis(normalized, 0, axis)
