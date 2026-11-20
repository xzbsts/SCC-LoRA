# Segment sampling adapted from the V-JEPA code in src/datasets/video_dataset.py.
# Copyright (c) Meta Platforms, Inc. and affiliates. See LICENSE.

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from decord import VideoReader, cpu
from torch.utils.data import Dataset

from .transforms import VideoTransform


MOSAIC = "Mosaic attenuation pattern"

# Output order used by the original 18-class CT-RATE checkpoints.
LEGACY_CT_RATE_LABELS = (
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    MOSAIC,
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
)


def video_path_column(columns, manifest):
    for name in ("video_path", "path", "video", "filepath", "file_path", "video_file"):
        if name in columns:
            return name
    raise ValueError(f"{manifest} needs a video_path column.")


def read_training_labels(manifest):
    columns = pd.read_csv(manifest, nrows=0).columns
    path_column = video_path_column(columns, manifest)
    return [name for name in columns if name != path_column]


def sample_indices(length, segments, frames, stride, rng):
    """Sample one clip per axial segment and allow overlap on short scans."""
    if length < 1:
        raise ValueError("Cannot sample an empty video.")
    clip_length = frames * stride
    partition = length // segments
    if partition > clip_length:
        clips = []
        for segment in range(segments):
            end = rng.integers(clip_length, partition)
            start = end - clip_length
            indices = np.linspace(start, end, num=frames).clip(start, end - 1)
            clips.append(indices.astype(np.int64) + segment * partition)
        return np.stack(clips)
    sample_length = min(clip_length, length) - 1
    count = sample_length // stride
    indices = np.concatenate((np.linspace(0, sample_length, num=count),
                              np.full(frames - count, sample_length)))
    indices = indices.clip(0, max(0, sample_length - 1)).astype(np.int64)
    step = (length - clip_length) // (segments - 1) if length > clip_length and segments > 1 else 0
    return indices[None, :] + (np.arange(segments) * step)[:, None]


class CTVideoDataset(Dataset):
    def __init__(self, manifest, config, *, training, excluded=()):
        self.manifest = Path(manifest)
        options = config["data"]
        self.segments = options["num_segments"]
        self.frames = options["frames_per_clip"]
        self.stride = options["frame_step"]
        self.training = training
        self.seed = config.get("seed", 0)
        self.labels = config["labels"]
        if min(self.segments, self.frames, self.stride) < 1:
            raise ValueError("Segment count, frames per clip and frame step must be positive.")
        table = pd.read_csv(self.manifest)
        path_column = video_path_column(table.columns, manifest)
        if table.empty or table[path_column].isna().any():
            raise ValueError(f"{manifest} must contain video paths and at least one row.")
        self.paths = table[path_column].astype(str).tolist()
        missing = set(self.labels) - set(table)
        if missing - set(excluded):
            raise ValueError(f"{manifest} is missing label columns: {sorted(missing - set(excluded))}")
        for name in missing:
            table[name] = 0
        try:
            targets = table[self.labels].to_numpy(dtype=np.float32)
        except ValueError as error:
            raise ValueError(f"{manifest} contains non-numeric labels. "
                             "Set labels explicitly if the training CSV includes metadata.") from error
        if not np.isin(targets, (0, 1)).all():
            raise ValueError(f"{manifest} contains labels other than 0 or 1.")
        self.targets = torch.from_numpy(targets)
        self.transform = VideoTransform(
            training=training, random_horizontal_flip=False,
            random_resize_aspect_ratio=(0.75, 4 / 3), random_resize_scale=(0.08, 1.0),
            reprob=0.25, auto_augment=True, crop_size=options["resolution"],
            input_channel_order=options.get("input_channel_order"),
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.manifest.parent / self.paths[index]
        if self.training:
            rng = np.random.default_rng(np.random.randint(0, 2**32, dtype=np.uint32))
        else:
            rng = np.random.default_rng([self.seed, index])
        try:
            video = VideoReader(str(path), num_threads=1, ctx=cpu(0))
            indices = sample_indices(len(video), self.segments, self.frames, self.stride, rng)
            frames = video.get_batch(indices.ravel()).asnumpy()
        except Exception as exc:
            raise RuntimeError(f"Failed to decode video at row {index + 2} of {self.manifest}: {path}") from exc
        clips = np.split(frames, self.segments)
        return torch.stack([self.transform(clip) for clip in clips]), self.targets[index]
