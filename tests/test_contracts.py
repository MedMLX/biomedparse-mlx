"""Runner argument rejection before the automatic weights download."""

from __future__ import annotations

import io
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from medmlx_core.errors import InvalidInputError
from medmlx_core.outputs import validate_outputs
from medmlx_core.volumes import read_volume, write_volume
from numpy.typing import NDArray

from biomedparse_mlx.medmlx import MODEL, load_model, output_artifacts, run
from biomedparse_mlx.ontology import ModelConfig, Prompt
from biomedparse_mlx.pipeline import instance_labels


def test_describe_example_accepts_raw_ct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the published example through input and CT window selection."""
    example = MODEL.get("example_arguments")
    assert example is not None
    monkeypatch.chdir(tmp_path)
    write_volume(
        Path(str(example["image_path"])),
        np.arange(24).reshape(2, 3, 4),
        np.eye(4),
        dtype=np.float32,
    )

    def download(model_id: str) -> Path:
        raise FileNotFoundError(model_id)

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", download)
    with pytest.raises(FileNotFoundError, match="biomedparse-v2"):
        cast(Callable[..., object], run)(**example)


@pytest.mark.parametrize("corrupt", [True, False], ids=["header", "nonfinite"])
def test_bad_nifti_fails_before_weights_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool,
) -> None:
    """Reject invalid NIfTI headers and voxels before resolving weights."""
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "empty"))
    if corrupt:
        image = tmp_path / "SCAN.NII.GZ"
        image.write_bytes(b"not-a-png")
    else:
        nib = import_module("nibabel")
        image = tmp_path / "scan.nii.gz"
        nib.save(nib.Nifti1Image(np.full((2, 3, 4), np.nan), np.eye(4)), image)

    def download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id} for a corrupt file")

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", download)
    with pytest.raises(InvalidInputError):
        run(
            image_path=str(image),
            prompt="liver",
            modality="ct",
            ct_site="abdomen",
            output_dir=str(tmp_path / "out"),
        )


def _dicom_bytes(
    *, syntax: str = "1.2.840.10008.1.2.1", tags: Mapping[str, str | None] | None = None
) -> bytes:
    """Return a 2x2 CT slice as DICOM bytes, with ``tags`` set or (as None) left empty."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.encaps import encapsulate
    from pydicom.uid import UID

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.2")
    meta.MediaStorageSOPInstanceUID = UID("1.2.826.0.1.3680043.8.498.17")
    meta.TransferSyntaxUID = UID(syntax)
    dataset = Dataset()
    dataset.file_meta = meta
    dataset.SOPClassUID = meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.Rows = dataset.Columns = 2
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    pixels = np.array([[0, 1], [2, 3]], dtype=np.uint16).tobytes()
    if meta.TransferSyntaxUID.is_compressed:
        dataset.add_new(0x7FE00010, "OB", encapsulate([pixels]))
        dataset["PixelData"].is_undefined_length = True
    else:
        dataset.add_new(0x7FE00010, "OW", pixels)
    for name, value in (tags or {}).items():
        setattr(dataset, name, value)
    stream = io.BytesIO()
    dataset.save_as(stream, enforce_file_format=True)
    return stream.getvalue()


def _npz_bytes(*, flip: int | None = None, keep: float = 1.0) -> bytes:
    """Return a compressed upstream volume, optionally with one flipped byte or cut short."""
    stream = io.BytesIO()
    values = np.random.default_rng(0).integers(0, 256, (4, 16, 16), dtype=np.uint8)
    np.savez_compressed(stream, allow_pickle=False, imgs=values)
    data = bytearray(stream.getvalue())
    if flip is not None:
        data[flip] ^= 0xFF
    return bytes(data[: int(len(data) * keep)])


def _npy_bytes() -> bytes:
    """Return a readable volume in the plain ``.npy`` layout."""
    stream = io.BytesIO()
    np.save(stream, np.ones((2, 3, 4), dtype=np.uint8))
    return stream.getvalue()


def _png_bytes(size: int) -> bytes:
    """Return a square grayscale PNG."""
    from PIL import Image

    stream = io.BytesIO()
    Image.new("L", (size, size), 7).save(stream, "PNG")
    return stream.getvalue()


@pytest.mark.parametrize(
    ("name", "content"),
    [
        pytest.param("image.png", lambda: b"not an image", id="png-text"),
        pytest.param("image.png", lambda: _png_bytes(64), id="png-oversized"),
        pytest.param("slice.dcm", lambda: b"not DICOM", id="dicom-text"),
        # pydicom has no decoder for JPIP Referenced pixel data.
        pytest.param(
            "slice.dcm",
            lambda: _dicom_bytes(syntax="1.2.840.10008.1.2.4.94"),
            id="dicom-compression",
        ),
        pytest.param("volume.npy", lambda: b"", id="npy-empty"),
        pytest.param("volume.npz", lambda: b"", id="npz-empty"),
        pytest.param("volume.npz", _npy_bytes, id="npz-holds-npy"),
        pytest.param("volume.npz", lambda: _npz_bytes(keep=0.5), id="npz-truncated"),
        pytest.param("volume.npz", lambda: _npz_bytes(flip=60), id="npz-bad-stream"),
        pytest.param("volume.npz", lambda: _npz_bytes(flip=200), id="npz-bad-values"),
    ],
)
def test_unreadable_input_fails_before_weights_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, content: Callable[[], bytes]
) -> None:
    """Report undecodable images, slices and arrays as input errors, not after a download."""
    monkeypatch.setenv("MEDMLX_ASSET_CACHE", str(tmp_path / "empty"))
    monkeypatch.setattr("PIL.Image.MAX_IMAGE_PIXELS", 1000)
    path = tmp_path / name
    path.write_bytes(content())

    def download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id} for an unreadable file")

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", download)
    is_dicom = name.endswith(".dcm")
    with pytest.raises(InvalidInputError):
        run(
            image_path=path,
            prompt="liver",
            modality="ct" if is_dicom else None,
            ct_site="abdomen" if is_dicom else None,
            output_dir=tmp_path / "out",
        )


def test_dicom_empty_rescale_tags_mean_no_rescale(tmp_path: Path) -> None:
    """Empty tags read like absent ones; one empty tag stays an error."""
    from biomedparse_mlx.image2d import load_dicom_slice
    from biomedparse_mlx.preprocessing import Modality

    path = tmp_path / "slice.dcm"
    path.write_bytes(_dicom_bytes())
    expected = load_dicom_slice(path, modality=Modality.CT, ct_site="abdomen")
    path.write_bytes(_dicom_bytes(tags={"RescaleSlope": None, "RescaleIntercept": None}))
    actual = load_dicom_slice(path, modality=Modality.CT, ct_site="abdomen")
    np.testing.assert_array_equal(actual, expected)
    path.write_bytes(_dicom_bytes(tags={"RescaleSlope": "2", "RescaleIntercept": None}))
    with pytest.raises(ValueError, match="both slope and intercept"):
        load_dicom_slice(path, modality=Modality.CT, ct_site="abdomen")


@pytest.mark.parametrize("seed", [-1, 2**64, True])
def test_seed_outside_the_generator_range_is_an_input_error(tmp_path: Path, seed: int) -> None:
    """MLX seeds are uint64; refuse others before reading the input or the weights."""
    with pytest.raises(InvalidInputError, match="seed must be"):
        run(image_path=tmp_path / "missing.png", prompt="liver", output_dir=tmp_path, seed=seed)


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

    labels = np.zeros((4 * 64, 3, 3), dtype=np.uint16)
    edges = np.zeros_like(labels)
    for subset in range(64):
        z = 4 * subset + 1
        labels[z, 1, 1] = edges[z, 1, 1] = 1
        neighbors = ((z - 1, 1, 1), (z + 1, 1, 1), (z, 0, 1), (z, 2, 1), (z, 1, 0), (z, 1, 2))
        for index, position in enumerate(neighbors):
            if subset & (1 << index):
                labels[position] = index + 2
    components = skimage.measure.label(labels * (edges == 0), connectivity=1)
    expected = (skimage.segmentation.expand_labels(components, distance=1) * (labels > 0)).astype(
        np.uint16
    )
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

    labels = np.zeros((9, 10, 11), dtype=np.uint16)
    labels[0:2, 0:3, 0:3] = 1
    labels[4:6, 4:7, 5:8] = 2
    labels[0, 6, 7] = 1
    edges = np.zeros_like(labels)
    edges[1, 1, 1] = 1
    edges[5, 5, 6] = 1
    components = skimage.measure.label(labels * (edges == 0), connectivity=1)
    expected = (skimage.segmentation.expand_labels(components, distance=1) * (labels > 0)).astype(
        np.uint16
    )
    np.testing.assert_array_equal(instance_labels(labels, edges), expected)
    assert not instance_labels(np.zeros_like(labels), edges).any()


def test_uppercase_volume_suffixes_and_cached_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """load_volume, medmlx.run, and cached model_config handle uppercase suffixes cleanly."""
    from biomedparse_mlx.ontology import model_config
    from biomedparse_mlx.volume import load_volume

    assert model_config() is model_config()
    arr = np.zeros((3, 4, 4), dtype=np.float32)
    npy = tmp_path / "SCAN.NPY"
    npz = tmp_path / "SCAN.NPZ"
    with npy.open("wb") as handle:
        np.save(handle, arr, allow_pickle=False)
    with npz.open("wb") as handle:
        np.savez(handle, imgs=arr)
    assert load_volume(npy).data.shape == (3, 4, 4)
    assert load_volume(npz).data.shape == (3, 4, 4)

    def fail_download(model_id: str) -> Path:
        raise FileNotFoundError(model_id)

    monkeypatch.setattr(import_module("medmlx_core.weights"), "weights_dir", fail_download)
    with pytest.raises(FileNotFoundError, match="biomedparse-v2"):
        run(image_path=str(npy), prompt="liver", output_dir=str(tmp_path / "out"))


def test_run_rejects_nan_receipt_serialization(
    tiny_config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run.json refuses NaN floats rather than emitting invalid JSON."""
    from PIL import Image
    from tokenizers import Tokenizer, models

    from biomedparse_mlx.model import build_model
    from biomedparse_mlx.ontology import ImageSegmentation

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    build_model(tiny_config).save_weights(str(model_dir / "biomedparse-v2.safetensors"))
    vocab = {f"t{i}": i for i in range(tiny_config.text_vocabulary - 1)}
    vocab["<|endoftext|>"] = tiny_config.text_vocabulary - 1
    vocab["liver"] = 1
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
    tokenizer.save(str(model_dir / "tokenizer.json"))
    image_path = tmp_path / "slice.png"
    Image.fromarray(np.full((8, 8), 128, dtype=np.uint8), mode="L").save(image_path)

    def fake_load_image(_path: Path) -> NDArray[np.uint8]:
        return np.zeros((8, 8), dtype=np.uint8)

    def bad_segment_image(
        image: object,
        prompts: tuple[Prompt, ...],
        weights: Path,
        tokenizer_path: Path,
        **_kwargs: object,
    ) -> ImageSegmentation:
        del image, weights, tokenizer_path
        return ImageSegmentation(
            np.zeros((1, 8, 8), dtype=np.bool_),
            np.zeros((1, 8, 8), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            prompts,
            "mlx",
        )

    monkeypatch.setattr("biomedparse_mlx.image2d.model_config", lambda: tiny_config)
    monkeypatch.setattr("biomedparse_mlx.medmlx.model_config", lambda: tiny_config)
    monkeypatch.setattr("biomedparse_mlx.image2d.load_2d_image", fake_load_image)
    monkeypatch.setattr("biomedparse_mlx.image2d.segment_image", bad_segment_image)
    ticks = iter((0.0, float("nan")))
    monkeypatch.setattr("biomedparse_mlx.medmlx.perf_counter", lambda: next(ticks))
    with pytest.raises(ValueError, match="Out of range float"):
        run(
            image_path=str(image_path),
            prompt="liver",
            weights_path=str(model_dir),
            output_dir=str(tmp_path / "out"),
        )


@pytest.mark.metal
@pytest.mark.usefixtures("metal_runtime")
def test_loaded_model_matches_one_shot_runs(
    tiny_config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loaded model reproduces one-shot outputs for a 2D image and a volume; closed, it raises."""
    from PIL import Image
    from tokenizers import Tokenizer, models

    from biomedparse_mlx.model import build_model

    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    build_model(tiny_config).save_weights(str(model_dir / "biomedparse-v2.safetensors"))
    vocab = {f"t{i}": i for i in range(tiny_config.text_vocabulary - 1)}
    vocab["<|endoftext|>"] = tiny_config.text_vocabulary - 1
    vocab["liver"] = 1
    Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>")).save(
        str(model_dir / "tokenizer.json")
    )
    for module in ("image2d", "pipeline", "medmlx"):
        monkeypatch.setattr(f"biomedparse_mlx.{module}.model_config", lambda: tiny_config)
    image = tmp_path / "slice.png"
    Image.fromarray(np.full((16, 16), 128, dtype=np.uint8), mode="L").save(image)
    volume = tmp_path / "volume.npy"
    np.save(volume, np.random.default_rng(0).integers(0, 256, (3, 16, 16), dtype=np.uint8))
    inputs = (image, volume)

    with load_model(weights_path=model_dir) as model:
        loaded = [
            model.run(image_path=path, prompt="liver", output_dir=tmp_path / f"loaded{index}")
            for index, path in enumerate(inputs)
        ]
    with pytest.raises(RuntimeError, match="closed"):
        model.run(image_path=image, prompt="liver", output_dir=tmp_path / "closed")
    for index, (path, result) in enumerate(zip(inputs, loaded, strict=True)):
        single = run(
            image_path=path,
            prompt="liver",
            weights_path=model_dir,
            output_dir=tmp_path / f"single{index}",
        )
        with (
            np.load(cast(dict[str, dict[str, str]], result)["outputs"]["mask"]) as got,
            np.load(cast(dict[str, dict[str, str]], single)["outputs"]["mask"]) as want,
        ):
            assert got.files == want.files
            for name in want.files:
                np.testing.assert_array_equal(got[name], want[name])


def test_nifti_axis_and_outputs_follow_the_source_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A permuted, reversed stack must reach the model in superior, anterior, right order."""
    import json

    from biomedparse_mlx.ontology import Segmentation, Volume

    image = tmp_path / "scan.nii.gz"
    affine = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, -2, 0, 6], [0, 0, 0, 1]], float)
    raw = np.arange(5 * 4 * 6, dtype=np.int16).reshape(5, 4, 6)
    write_volume(image, raw, affine, dtype=np.int16)
    labels = np.zeros((4, 5, 6), dtype=np.uint16)
    labels[0, 1, 2] = 1
    scores = np.array([[0.25, 0.5, 0.75, 1]], dtype=np.float32)

    def segment(
        volume: Volume, prompts: tuple[Prompt, ...], *args: object, **kwargs: object
    ) -> Segmentation:
        expected = raw[:, ::-1, :].swapaxes(0, 1).astype(float)
        expected -= expected[:, :1, :1].copy()
        np.testing.assert_allclose(volume.data, expected / 101 * 255, rtol=1e-7)
        return Segmentation(labels, scores, prompts, "mlx", labels * 2)

    monkeypatch.setattr("biomedparse_mlx.pipeline.segment_volume", segment)
    for name in ("biomedparse-v2.safetensors", "tokenizer.json"):
        (tmp_path / name).write_bytes(b"unused")
    out = tmp_path / "out"
    run(
        image_path=image, prompt="liver", modality="ct", ct_site="abdomen",
        instance_segmentation=True, weights_path=tmp_path, output_dir=out,
    )
    receipt = json.loads((out / "run.json").read_text())
    assert receipt["slice_axis"] == 1
    source = np.zeros_like(raw, dtype=np.uint16)
    source[1, 3, 2] = 1
    with np.load(out / "segmentation.npz") as arrays:
        np.testing.assert_array_equal(arrays["existence"], scores[:, ::-1])
        np.testing.assert_array_equal(arrays["segs"], source)
        np.testing.assert_array_equal(arrays["instances"], source * 2)
    for stem, factor in (("segmentation", 1), ("instances", 2)):
        result = read_volume(out / f"{stem}.nii.gz")
        np.testing.assert_array_equal(result.affine, affine)
        np.testing.assert_array_equal(result.data, source * factor)


def test_single_image_rejects_stacks_and_uses_display_orientation(tmp_path: Path) -> None:
    from PIL import Image

    from biomedparse_mlx.image2d import load_2d_image

    image = Image.fromarray(np.arange(12, dtype=np.uint8).reshape(3, 4))
    stack = tmp_path / "stack.tif"
    image.save(stack, save_all=True, append_images=[image])
    with pytest.raises(ValueError, match="single"):
        load_2d_image(stack)
    path = tmp_path / "rotated.png"
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    np.testing.assert_array_equal(load_2d_image(path), np.rot90(np.asarray(image), -1))
