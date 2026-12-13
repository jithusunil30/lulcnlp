"""70/20/10 stratified splitting and paired RGB + 13-band Sentinel-2 datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import tifffile
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF
from tqdm import tqdm

from src.dataset import (
    EUROSAT_CLASSES,
    _seed_worker,
    _verify_no_data_leakage,
    find_image_root,
    inspect_dataset,
)


def create_or_load_70_20_10_splits(
    rgb_image_root: Path,
    split_csv_path: Path,
    classes: Sequence[str] = EUROSAT_CLASSES,
    seed: int = 42,
) -> pd.DataFrame:
    """Create or load the fixed 70/20/10 stratified split (18,900 / 5,400 / 2,700)."""
    split_csv_path = Path(split_csv_path)
    if split_csv_path.exists():
        df = pd.read_csv(split_csv_path)
        _verify_no_data_leakage(df)
        return df

    df, _ = inspect_dataset(image_root=rgb_image_root, classes=classes, report_path=None)
    df = df.sort_values("rel_path").reset_index(drop=True)

    # 70% train, 30% temp -> split temp 2:1 into 20% val and 10% test
    train_idx, temp_idx = train_test_split(
        df.index.to_numpy(),
        test_size=0.30,
        stratify=df["label"].to_numpy(),
        random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 / 3.0),
        stratify=df.loc[temp_idx, "label"].to_numpy(),
        random_state=seed,
    )

    df["split"] = ""
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    _verify_no_data_leakage(df)

    split_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(split_csv_path, index=False)
    return df


def find_ms_image_root(ms_dataset_dir: Path, classes: Sequence[str] = EUROSAT_CLASSES) -> Path:
    """Locate the extracted EuroSAT_MS tif class root directory."""
    root = find_image_root(Path(ms_dataset_dir), expected_classes=classes)
    if root is None:
        raise FileNotFoundError(
            f"Could not find 13-band EuroSAT class folders under {ms_dataset_dir}."
        )
    return root


def _rgb_rel_to_ms_rel(rel_path: str) -> str:
    p = Path(rel_path)
    return (p.parent / f"{p.stem}.tif").as_posix()


def verify_ms_alignment(splits_df: pd.DataFrame, ms_root: Path) -> None:
    """Verify every RGB split entry has a matching 13-band .tif file."""
    missing: List[str] = []
    for rel in splits_df["rel_path"]:
        ms_path = Path(ms_root) / _rgb_rel_to_ms_rel(str(rel))
        if not ms_path.exists():
            missing.append(str(ms_path))
            if len(missing) >= 5:
                break
    if missing:
        raise FileNotFoundError(f"Missing matching .tif files for RGB splits, e.g.: {missing}")


def _read_tif_13band(tif_path: Path) -> np.ndarray:
    """Read a Sentinel-2 .tif into float32 array of shape (13, H, W)."""
    arr = tifffile.imread(tif_path)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array in {tif_path}, got shape {arr.shape}")
    if arr.shape[2] == 13 and arr.shape[0] != 13:
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.shape[0] != 13:
        raise ValueError(f"Expected 13 channels in {tif_path}, got shape {arr.shape}")
    return arr.astype(np.float32)


def compute_or_load_ms_train_stats(
    ms_root: Path,
    splits_df: pd.DataFrame,
    stats_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-band mean and std exclusively from the 70% training split."""
    stats_path = Path(stats_path)
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return np.array(data["mean"], dtype=np.float32), np.array(data["std"], dtype=np.float32)

    train_df = splits_df[splits_df["split"] == "train"]
    channel_sum = np.zeros(13, dtype=np.float64)
    channel_sq_sum = np.zeros(13, dtype=np.float64)
    pixel_count = 0

    for rel in tqdm(train_df["rel_path"], desc="Computing 13-band train stats", leave=False):
        arr = _read_tif_13band(Path(ms_root) / _rgb_rel_to_ms_rel(str(rel)))
        flat = arr.reshape(13, -1).astype(np.float64)
        channel_sum += flat.sum(axis=1)
        channel_sq_sum += (flat**2).sum(axis=1)
        pixel_count += flat.shape[1]

    mean = (channel_sum / pixel_count).astype(np.float32)
    var = (channel_sq_sum / pixel_count) - (mean.astype(np.float64) ** 2)
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(), "train_images": len(train_df)}, f, indent=2)

    return mean, std


class EuroSATMSDataset(Dataset):
    """13-band Sentinel-2 EuroSAT dataset aligned with the 70/20/10 split manifest."""

    def __init__(
        self,
        ms_root: Path,
        df: pd.DataFrame,
        mean: np.ndarray,
        std: np.ndarray,
        image_size: int = 224,
        augment: bool = False,
        rotation_degrees: float = 15.0,
    ) -> None:
        self.ms_root = Path(ms_root)
        self.df = df.reset_index(drop=True)
        self.mean = torch.from_numpy(mean).view(13, 1, 1)
        self.std = torch.from_numpy(std).view(13, 1, 1)
        self.image_size = image_size
        self.augment = augment
        self.rotation_degrees = rotation_degrees

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        tif_path = self.ms_root / _rgb_rel_to_ms_rel(str(row["rel_path"]))
        arr = _read_tif_13band(tif_path)
        tensor = torch.from_numpy(arr)  # (13, 64, 64)

        # Resize to 224x224
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # Normalize using training-split per-band statistics before geometric transforms
        tensor = (tensor - self.mean) / self.std

        if self.augment:
            if torch.rand(1).item() < 0.5:
                tensor = torch.flip(tensor, dims=[2])
            if torch.rand(1).item() < 0.5:
                tensor = torch.flip(tensor, dims=[1])
            angle = float((torch.rand(1).item() * 2.0 - 1.0) * self.rotation_degrees)
            tensor = TF.rotate(tensor, angle=angle, interpolation=InterpolationMode.BILINEAR)

        return tensor, int(row["label"])


def create_ext_dataloaders(
    modality: str,
    splits_df: pd.DataFrame,
    rgb_root: Path,
    ms_root: Optional[Path],
    ms_stats: Optional[Tuple[np.ndarray, np.ndarray]],
    train_tf: Callable[[Image.Image], torch.Tensor],
    eval_tf: Callable[[Image.Image], torch.Tensor],
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    rotation_degrees: float = 15.0,
) -> Dict[str, DataLoader]:
    """Create train, val, test DataLoaders for either 'rgb' or 'all13' modality."""
    from src.dataset import EuroSATSplitDataset

    train_df = splits_df[splits_df["split"] == "train"]
    val_df = splits_df[splits_df["split"] == "val"]
    test_df = splits_df[splits_df["split"] == "test"]

    if modality == "rgb":
        datasets = {
            "train": EuroSATSplitDataset(rgb_root, train_df, transform=train_tf),
            "val": EuroSATSplitDataset(rgb_root, val_df, transform=eval_tf),
            "test": EuroSATSplitDataset(rgb_root, test_df, transform=eval_tf),
        }
    elif modality == "all13":
        if ms_root is None or ms_stats is None:
            raise ValueError("ms_root and ms_stats are required for 'all13' modality.")
        mean, std = ms_stats
        datasets = {
            "train": EuroSATMSDataset(
                ms_root, train_df, mean, std, image_size=image_size, augment=True, rotation_degrees=rotation_degrees
            ),
            "val": EuroSATMSDataset(
                ms_root, val_df, mean, std, image_size=image_size, augment=False
            ),
            "test": EuroSATMSDataset(
                ms_root, test_df, mean, std, image_size=image_size, augment=False
            ),
        }
    else:
        raise ValueError(f"Unsupported modality '{modality}'. Expected 'rgb' or 'all13'.")

    pin_memory = torch.cuda.is_available() and num_workers > 0
    generator = torch.Generator()
    generator.manual_seed(seed)

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=_seed_worker,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
