import math
import random
from typing import Callable, Dict, Iterable, List, Optional

import tensorflow as tf
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from waymo_open_dataset import dataset_pb2 as open_dataset

WAYMO_GCS_ROOT = "gs://waymo_open_dataset_v_1_4_3/individual_files"
SPLIT_DIRS = {"train": "training", "val": "validation", "test": "testing"}


def _normalize_split(split: str) -> str:
    normalized = split.lower()
    if normalized not in SPLIT_DIRS:
        raise ValueError(
            f"Unknown split '{split}'. Expected one of {sorted(SPLIT_DIRS)}."
        )
    return normalized


def _default_collate(batch: List[open_dataset.Frame]) -> List[open_dataset.Frame]:
    return batch


class WaymoPerceptionIterableDataset(IterableDataset):
    """Streams Waymo perception frames directly from GCS via TFRecord."""

    def __init__(
        self,
        split: str,
        gcs_root: str = WAYMO_GCS_ROOT,
        file_glob: str = "*",
        num_shards: Optional[int] = None,
        shuffle_files: bool = False,
        shuffle_seed: int = 0,
        shuffle_records: bool = False,
        shuffle_buffer: int = 1024,
        transform: Optional[Callable[[open_dataset.Frame], object]] = None,
    ) -> None:
        super().__init__()
        self.split = _normalize_split(split)
        self.gcs_root = gcs_root
        self.file_glob = file_glob
        self.num_shards = num_shards
        self.shuffle_files = shuffle_files
        self.shuffle_seed = shuffle_seed
        self.shuffle_records = shuffle_records
        self.shuffle_buffer = shuffle_buffer
        self.transform = transform

    def _resolve_files(self) -> List[str]:
        split_dir = SPLIT_DIRS[self.split]
        pattern = f"{self.gcs_root}/{split_dir}/{self.file_glob}"
        files = tf.io.gfile.glob(pattern)
        if not files:
            raise FileNotFoundError(
                "No Waymo TFRecord files found. "
                f"Checked pattern: {pattern}"
            )
        files = sorted(files)
        if self.num_shards is not None:
            files = files[: self.num_shards]
        if self.shuffle_files:
            rng = random.Random(self.shuffle_seed)
            rng.shuffle(files)
        return files

    def _files_for_worker(self, files: List[str]) -> List[str]:
        worker_info = get_worker_info()
        if worker_info is None:
            return files
        per_worker = int(math.ceil(len(files) / worker_info.num_workers))
        start = worker_info.id * per_worker
        end = min(start + per_worker, len(files))
        return files[start:end]

    def __iter__(self) -> Iterable[open_dataset.Frame]:
        files = self._files_for_worker(self._resolve_files())
        dataset = tf.data.TFRecordDataset(files)
        if self.shuffle_records:
            dataset = dataset.shuffle(self.shuffle_buffer)
        for record in dataset:
            frame = open_dataset.Frame()
            frame.ParseFromString(record.numpy())
            if self.transform is not None:
                yield self.transform(frame)
            else:
                yield frame


def create_waymo_dataloader(
    split: str,
    batch_size: int = 1,
    num_workers: int = 0,
    **dataset_kwargs: object,
) -> DataLoader:
    dataset = WaymoPerceptionIterableDataset(split=split, **dataset_kwargs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_default_collate,
    )


def create_waymo_dataloaders(
    batch_size: int = 1,
    num_workers: int = 0,
    **dataset_kwargs: object,
) -> Dict[str, DataLoader]:
    return {
        split: create_waymo_dataloader(
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            **dataset_kwargs,
        )
        for split in ("train", "val", "test")
    }
