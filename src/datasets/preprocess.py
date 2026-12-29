"""Convert chest CT volumes to RGB videos and an SCC-LoRA manifest.

Run from the project root with `python -m src.datasets.preprocess`.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from itertools import islice
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
from PIL import Image

from scc_lora.labels import LEGACY_CT_RATE_LABELS, MOSAIC


TARGET_SPACING_XYZ = (0.75, 0.75, 1.5)
# Default source grid for RAD-ChestCT archives without spacing metadata.
RAD_CHEST_SPACING_XYZ = (0.8, 0.8, 0.8)
HU_MIN, HU_MAX = -1000.0, 200.0
FRAME_SIZE = (224, 224)


def resample_zyx(volume, source_spacing_zyx):
    from scipy.ndimage import affine_transform

    source = np.asarray(source_spacing_zyx, dtype=float)
    if source.shape != (3,) or not np.isfinite(source).all() or np.any(source <= 0):
        raise ValueError("Voxel spacing must contain three positive, finite values.")
    target = np.asarray(TARGET_SPACING_XYZ[::-1])
    if np.allclose(source, target, rtol=0, atol=1e-6):
        return volume
    shape = np.asarray(volume.shape)
    output_shape = np.maximum(1, np.rint(shape * source / target).astype(int))
    step = target / source
    # Align the centers of the two grids while preserving the physical field of view.
    offset = ((shape - 1) - step * (output_shape - 1)) / 2
    return affine_transform(
        volume, np.diag(step), offset, output_shape=tuple(output_shape),
        output=np.float32, order=1, mode="nearest", prefilter=False,
    )


def load_and_resample(path, dataset, rad_source_spacing):
    if dataset == "rad-chest":
        with np.load(path, allow_pickle=False) as data:
            volume = data["ct"]  # RAD-ChestCT stores the array as Z, Y, X.
        if volume.ndim != 3 or not all(volume.shape):
            raise ValueError(f"Expected a non-empty 3D CT, got {volume.shape}.")
        return resample_zyx(volume, rad_source_spacing[::-1])

    import nibabel as nib
    from nibabel.processing import resample_to_output

    image = nib.load(path)
    if image.ndim != 3 or not all(image.shape):
        raise ValueError(f"Expected a non-empty 3D CT, got {image.shape}.")
    image = nib.as_closest_canonical(image)
    volume = image.get_fdata(dtype=np.float32, caching="unchanged")
    units = image.header.get_xyzt_units()[0]
    scale_to_mm = {"meter": 1000, "mm": 1, "micron": 0.001, "unknown": 1}[units]
    affine = image.affine.copy()
    affine[:3] *= scale_to_mm
    spatial = affine[:3, :3]
    if np.allclose(spatial, np.diag(np.diag(spatial)), rtol=0, atol=1e-6):
        volume = resample_zyx(volume.transpose(2, 1, 0), np.diag(spatial)[::-1])
    else:
        # For oblique NIfTI, resample onto physical axial planes in RAS.
        axial = resample_to_output(
            nib.Nifti1Image(volume, affine), TARGET_SPACING_XYZ, order=1, cval=HU_MIN,
        )
        volume = axial.get_fdata(dtype=np.float32, caching="unchanged").transpose(2, 1, 0)

    # Match the slice ordering and in-plane rotation in get_rgb_data.py.
    return np.rot90(volume[::-1], k=2, axes=(1, 2))


def rgb_frames(volume, dataset, horizontal_flip):
    if horizontal_flip:
        volume = volume[:, :, ::-1]
    if volume.shape[0] < 3:
        volume = np.pad(volume, ((0, 3 - volume.shape[0]), (0, 0), (0, 0)), mode="edge")
    resize = Image.Resampling.LANCZOS if dataset == "ct-rate" else Image.Resampling.BILINEAR
    for start in range(0, volume.shape[0] - 2, 3):
        triplet = volume[start:start + 3].astype(np.float32, copy=False)
        pixels = np.clip(triplet, HU_MIN, HU_MAX)
        np.nan_to_num(pixels, copy=False, nan=HU_MIN)
        pixels = ((pixels - HU_MIN) / (HU_MAX - HU_MIN) * 255).astype(np.uint8)
        rgb = np.moveaxis(pixels, 0, -1)
        frame = Image.fromarray(rgb).resize(FRAME_SIZE, resize)
        yield frame.tobytes()


def write_video(destination, frames):
    width, height = FRAME_SIZE
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-framerate", "5", "-i", "-", "-c:v", "libx264", "-threads", "1",
        "-crf", "18", "-pix_fmt", "yuv420p", "-preset", "fast", "-movflags", "+faststart",
        str(destination),
    ]
    with TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
            try:
                with process.stdin as pipe:
                    for frame in frames:
                        pipe.write(frame)
            except BrokenPipeError:
                if process.wait() == 0:
                    raise
        if process.returncode != 0 or not destination.is_file() or not destination.stat().st_size:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors="replace").strip() or "FFmpeg produced no video.")


def scan_name(path):
    return path.name.removesuffix(".nii.gz") if path.name.endswith(".nii.gz") else path.stem


def resolve_sources(values, root, dataset):
    suffixes = (".nii.gz", ".nii") if dataset == "ct-rate" else (".npz",)
    paths = []
    unresolved = {}
    for index, value in enumerate(values):
        path = Path(value)
        names = (path,) if path.name.endswith(suffixes) else tuple(
            path.with_name(path.name + suffix) for suffix in suffixes
        )
        directories = (root, root / "ctnet83") if dataset == "rad-chest" else (root,)
        candidates = (directory / name for directory in directories for name in names)
        match = next((candidate for candidate in candidates if candidate.is_file()), None)
        paths.append(match)
        if match is None and path.parent == Path("."):
            unresolved.setdefault(scan_name(path) if path.name.endswith(suffixes) else path.name, []).append(index)

    if unresolved:
        matches = {}
        for path in root.rglob("*"):
            if path.name.endswith(suffixes) and scan_name(path) in unresolved and path.is_file():
                matches.setdefault(scan_name(path), []).append(path)
        for name, indices in unresolved.items():
            found = matches.get(name, [])
            if len(found) > 1:
                raise ValueError(f"Multiple scans match {name!r}. Use an explicit path in the CSV.")
            if found:
                for index in indices:
                    paths[index] = found[0]
    missing = [value for value, path in zip(values, paths) if path is None]
    if missing:
        raise FileNotFoundError(f"{len(missing)} input scans were not found under {root}. First missing: {missing[0]}")
    return paths


def normalize_column(name):
    return "".join(name.casefold().split())


def binary_label(value):
    if value is not None:
        value = value.strip().casefold()
        if value in {"yes", "true", "y"}:
            return 1
        if value in {"no", "false", "n"}:
            return 0
        if value and float(value) in (0, 1):
            return int(float(value))
    raise ValueError(f"Expected a binary label, got {value!r}.")


def read_manifest(path, dataset, path_column, limit):
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames:
            raise ValueError("The input CSV has no header.")
        columns = {normalize_column(name): name for name in reader.fieldnames}
        source_column = columns.get(normalize_column(path_column)) if path_column else reader.fieldnames[0]
        if source_column is None:
            raise ValueError(f"Column {path_column!r} is missing from the input CSV.")
        label_columns = {label: columns.get(normalize_column(label)) for label in LEGACY_CT_RATE_LABELS}
        missing = [label for label, column in label_columns.items()
                   if column is None and (dataset != "rad-chest" or label != MOSAIC)]
        if missing:
            raise ValueError(f"Missing label columns: {', '.join(missing)}")

        values, labels = [], []
        for row in islice(reader, limit):
            try:
                value = (row[source_column] or "").strip()
                if not value:
                    raise ValueError("The input path or scan ID is empty.")
                targets = [binary_label(row[column]) if column is not None else 0
                           for column in label_columns.values()]
            except ValueError as exc:
                raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
            values.append(value)
            labels.append(targets)
    if not values:
        raise ValueError("The input CSV contains no scans.")
    return values, labels


def convert(job, dataset, rad_source_spacing, horizontal_flip):
    source, destination = job
    try:
        volume = load_and_resample(source, dataset, rad_source_spacing)
        write_video(destination, rgb_frames(volume, dataset, horizontal_flip))
    except Exception as exc:
        raise RuntimeError(f"{source}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Both datasets are resampled to 0.75 x 0.75 x 1.5 mm (X, Y, Z) before frame construction.",
    )
    parser.add_argument("--dataset", choices=("ct-rate", "rad-chest"), required=True)
    parser.add_argument("--csv", type=Path, required=True, help="CSV of input scans and binary labels.")
    parser.add_argument("--input-root", type=Path, help="Base for relative input paths and scan IDs.")
    parser.add_argument("--path-column", help="Input path or ID column. Defaults to the first column.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for videos/ and dataset.csv.")
    parser.add_argument("--horizontal-flip", action=argparse.BooleanOptionalAction, default=None,
                        help="Mirror slices horizontally. Enabled by default only for Rad-ChestCT.")
    parser.add_argument("--rad-source-spacing", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Source spacing in mm for RAD-ChestCT NPZs. Defaults to 0.8 0.8 0.8.")
    parser.add_argument("--workers", type=int, default=1, help="Number of scans to process in parallel.")
    parser.add_argument("--limit", type=int, help="Convert only the first N scans for a quick check.")
    parser.add_argument("--overwrite", action="store_true", help="Replace matching videos and dataset.csv.")
    args = parser.parse_args()

    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive.")
    if args.rad_source_spacing is not None and (
        args.dataset != "rad-chest" or any(not np.isfinite(s) or s <= 0 for s in args.rad_source_spacing)
    ):
        parser.error("--rad-source-spacing requires RAD-ChestCT and three positive, finite values.")
    if shutil.which("ffmpeg") is None:
        parser.error("FFmpeg with libx264 is required.")

    root = args.input_root or args.csv.parent
    output_manifest = args.output_dir / "dataset.csv"
    video_dir = args.output_dir / "videos"
    horizontal_flip = args.horizontal_flip if args.horizontal_flip is not None else args.dataset == "rad-chest"
    try:
        if args.csv.resolve() == output_manifest.resolve():
            raise ValueError("Choose an output directory separate from the input CSV.")
        values, labels = read_manifest(args.csv, args.dataset, args.path_column, args.limit)
        sources = resolve_sources(values, root, args.dataset)
        destinations = [video_dir / f"{scan_name(source)}.mp4" for source in sources]
        duplicate = next((path.name for path, count in Counter(destinations).items() if count > 1), None)
        if duplicate:
            raise ValueError(f"Multiple CSV rows would write {duplicate}. Use unique scan names.")
        existing = next((path for path in [output_manifest, *destinations] if path.exists()), None)
        if not args.overwrite and existing:
            raise FileExistsError(f"{existing} already exists. Choose another output directory or use --overwrite.")
        video_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    process = partial(convert, dataset=args.dataset, horizontal_flip=horizontal_flip,
                      rad_source_spacing=args.rad_source_spacing or RAD_CHEST_SPACING_XYZ)
    print(f"{args.dataset}: {len(sources)} scans, XYZ spacing {TARGET_SPACING_XYZ} mm, horizontal flip={horizontal_flip}.",
          flush=True)
    try:
        with TemporaryDirectory(dir=args.output_dir) as temp:
            staging = Path(temp)
            manifest_path = staging / "dataset.csv"
            staged_videos = [staging / destination.name for destination in destinations]
            with ThreadPoolExecutor(max_workers=args.workers) as executor, manifest_path.open(
                "w", newline="", encoding="utf-8",
            ) as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(("video_path", *LEGACY_CT_RATE_LABELS))
                for index, _ in enumerate(executor.map(process, zip(sources, staged_videos)), start=1):
                    if index % 100 == 0:
                        print(f"Converted {index}/{len(sources)} scans.", flush=True)
                for destination, targets in zip(destinations, labels):
                    writer.writerow((destination.relative_to(args.output_dir).as_posix(), *targets))
            for staged, destination in zip(staged_videos, destinations):
                staged.replace(destination)
            manifest_path.replace(output_manifest)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"Preprocessing failed: {exc}\n")
    print(f"Converted {len(sources)} scans. Manifest: {output_manifest}")


if __name__ == "__main__":
    main()
