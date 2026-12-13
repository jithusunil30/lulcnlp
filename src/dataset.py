"""Dataset downloading, integrity inspection, stratified splitting, and PyTorch Dataset."""

from __future__ import annotations

import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EUROSAT_CLASSES: List[str] = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


class _DownloadProgressBar(tqdm):
    """tqdm wrapper for urllib.request.urlretrieve reporthook."""

    def update_to(self, blocks: int = 1, block_size: int = 1, total_size: Optional[int] = None) -> None:
        if total_size is not None and total_size > 0:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def find_image_root(dataset_dir: Path, expected_classes: Sequence[str] = EUROSAT_CLASSES) -> Optional[Path]:
    """Locate the folder inside dataset_dir that directly contains the 10 class directories."""
    expected_set = set(expected_classes)
    if dataset_dir.exists():
        direct_subdirs = {p.name for p in dataset_dir.iterdir() if p.is_dir()}
        if expected_set.issubset(direct_subdirs):
            return dataset_dir

        for candidate in dataset_dir.rglob("*"):
            if candidate.is_dir():
                subdirs = {p.name for p in candidate.iterdir() if p.is_dir()}
                if expected_set.issubset(subdirs):
                    return candidate
    return None


def download_eurosat_rgb(
    dataset_dir: Path,
    urls: Sequence[str],
    expected_classes: Sequence[str] = EUROSAT_CLASSES,
) -> Path:
    """Ensure the EuroSAT RGB dataset is downloaded and extracted inside dataset_dir."""
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    existing_root = find_image_root(dataset_dir, expected_classes)
    if existing_root is not None:
        return existing_root

    zip_path = dataset_dir / "EuroSAT_RGB.zip"
    if not zip_path.exists():
        last_error: Optional[Exception] = None
        for url in urls:
            try:
                print(f"Downloading EuroSAT RGB from {url} ...")
                with _DownloadProgressBar(
                    unit="B", unit_scale=True, miniters=1, desc="EuroSAT_RGB.zip"
                ) as pbar:
                    urllib.request.urlretrieve(url, zip_path, reporthook=pbar.update_to)
                if zipfile.is_zipfile(zip_path):
                    break
                else:
                    zip_path.unlink(missing_ok=True)
                    raise ValueError(f"Downloaded file from {url} is not a valid zip archive.")
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"Download failed from {url}: {exc}")
                zip_path.unlink(missing_ok=True)
        if not zip_path.exists():
            raise RuntimeError(
                f"Failed to download EuroSAT RGB dataset from all candidate URLs. Last error: {last_error}"
            )

    print(f"Extracting {zip_path} into {dataset_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dataset_dir)

    image_root = find_image_root(dataset_dir, expected_classes)
    if image_root is None:
        raise FileNotFoundError(
            f"Extraction finished, but could not locate class folders {list(expected_classes)} under {dataset_dir}."
        )
    return image_root


def inspect_dataset(
    image_root: Path,
    classes: Sequence[str] = EUROSAT_CLASSES,
    report_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Inspect every image in the EuroSAT RGB directory for readability, size, and channels.

    Returns a DataFrame of valid images and a summary dictionary.
    """
    image_root = Path(image_root)
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    records: List[Dict[str, Any]] = []
    corrupted: List[Dict[str, str]] = []
    dimension_counts: Dict[str, int] = {}
    mode_counts: Dict[str, int] = {}
    class_counts: Dict[str, int] = {cls_name: 0 for cls_name in classes}

    for cls_name in classes:
        cls_dir = image_root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing expected class directory: {cls_dir}")

        files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        for img_path in tqdm(files, desc=f"Inspecting {cls_name}", leave=False):
            rel_path = img_path.relative_to(image_root).as_posix()
            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    width, height = img.size
                    mode = img.mode
                    dim_key = f"{width}x{height}"
                    dimension_counts[dim_key] = dimension_counts.get(dim_key, 0) + 1
                    mode_counts[mode] = mode_counts.get(mode, 0) + 1
                    if mode != "RGB":
                        raise ValueError(f"Unexpected image mode {mode} (expected RGB)")

                class_counts[cls_name] += 1
                records.append(
                    {
                        "rel_path": rel_path,
                        "class_name": cls_name,
                        "label": class_to_idx[cls_name],
                        "width": width,
                        "height": height,
                        "channels": 3,
                    }
                )
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted.append({"rel_path": rel_path, "class_name": cls_name, "error": str(exc)})

    df = pd.DataFrame(records)
    summary: Dict[str, Any] = {
        "image_root": str(image_root),
        "total_valid_images": len(df),
        "total_corrupted_images": len(corrupted),
        "corrupted_files": corrupted,
        "num_classes": len(classes),
        "class_counts": class_counts,
        "dimension_counts": dimension_counts,
        "mode_counts": mode_counts,
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return df, summary


def create_or_load_stratified_splits(
    image_root: Path,
    split_csv_path: Path,
    classes: Sequence[str] = EUROSAT_CLASSES,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    inspection_report_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Load existing stratified splits or inspect dataset and generate fixed 70/15/15 splits."""
    split_csv_path = Path(split_csv_path)
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    inspection_summary: Optional[Dict[str, Any]] = None
    if split_csv_path.exists():
        splits_df = pd.read_csv(split_csv_path)
        if inspection_report_path is not None and Path(inspection_report_path).exists():
            with open(inspection_report_path, "r", encoding="utf-8") as f:
                inspection_summary = json.load(f)
        _verify_no_data_leakage(splits_df)
        return splits_df, inspection_summary

    df, inspection_summary = inspect_dataset(
        image_root=image_root,
        classes=classes,
        report_path=inspection_report_path,
    )
    if df.empty:
        raise RuntimeError(f"No valid images found in {image_root}")

    # Deterministic sort before stratified splitting
    df = df.sort_values("rel_path").reset_index(drop=True)

    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        df.index.to_numpy(),
        test_size=temp_ratio,
        stratify=df["label"].to_numpy(),
        random_state=seed,
    )

    test_fraction_of_temp = test_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_fraction_of_temp,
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
    return df, inspection_summary


def _verify_no_data_leakage(splits_df: pd.DataFrame) -> None:
    """Assert that train, val, and test splits are strictly disjoint and cover all rows."""
    valid_splits = {"train", "val", "test"}
    observed = set(splits_df["split"].unique())
    if not observed.issubset(valid_splits) or observed != valid_splits:
        raise ValueError(f"Invalid split labels found: {observed}")

    train_paths = set(splits_df.loc[splits_df["split"] == "train", "rel_path"])
    val_paths = set(splits_df.loc[splits_df["split"] == "val", "rel_path"])
    test_paths = set(splits_df.loc[splits_df["split"] == "test", "rel_path"])

    if train_paths & val_paths:
        raise AssertionError("Data leakage detected between train and val splits!")
    if train_paths & test_paths:
        raise AssertionError("Data leakage detected between train and test splits!")
    if val_paths & test_paths:
        raise AssertionError("Data leakage detected between val and test splits!")


class EuroSATSplitDataset(Dataset):
    """PyTorch Dataset backed by a fixed split DataFrame and image root directory."""

    def __init__(
        self,
        image_root: Path,
        df: pd.DataFrame,
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        cache_in_memory: bool = False,
    ) -> None:
        self.image_root = Path(image_root)
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.cache_in_memory = cache_in_memory
        self._labels = self.df["label"].astype(int).to_numpy()
        self._rel_paths = self.df["rel_path"].astype(str).tolist()
        self._images_cache: Optional[List[np.ndarray]] = None

        if self.cache_in_memory:
            cache: List[np.ndarray] = []
            for rel_path in tqdm(self._rel_paths, desc="Caching split RGB images", leave=False):
                img_path = self.image_root / rel_path
                try:
                    with Image.open(img_path) as img:
                        cache.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"Failed to cache image {img_path}: {exc}") from exc
            self._images_cache = cache

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self._images_cache is not None:
            img = Image.fromarray(self._images_cache[idx], mode="RGB")
            if self.transform is not None:
                tensor = self.transform(img)
            else:
                tensor = torch.from_numpy(self._images_cache[idx]).permute(2, 0, 1).float() / 255.0
            return tensor, int(self._labels[idx])

        img_path = self.image_root / self._rel_paths[idx]
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                if self.transform is not None:
                    tensor = self.transform(img)
                else:
                    tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to load image {img_path}: {exc}") from exc

        return tensor, int(self._labels[idx])


def seed_everything(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloaders(
    image_root: Path,
    splits_df: pd.DataFrame,
    train_transform: Callable[[Image.Image], torch.Tensor],
    eval_transform: Callable[[Image.Image], torch.Tensor],
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    cache_in_memory: bool = False,
) -> Dict[str, DataLoader]:
    """Create deterministic train, val, and test DataLoaders."""
    train_df = splits_df[splits_df["split"] == "train"]
    val_df = splits_df[splits_df["split"] == "val"]
    test_df = splits_df[splits_df["split"] == "test"]

    datasets = {
        "train": EuroSATSplitDataset(
            image_root, train_df, transform=train_transform, cache_in_memory=cache_in_memory
        ),
        "val": EuroSATSplitDataset(
            image_root, val_df, transform=eval_transform, cache_in_memory=cache_in_memory
        ),
        "test": EuroSATSplitDataset(
            image_root, test_df, transform=eval_transform, cache_in_memory=cache_in_memory
        ),
    }

    pin_memory = torch.cuda.is_available() and num_workers > 0
    generator = torch.Generator()
    generator.manual_seed(seed)

    loaders = {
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
    return loaders
