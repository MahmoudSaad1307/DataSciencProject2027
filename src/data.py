"""
PyTorch Dataset and DataLoader builders reading from data/splits.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import config
from src.transforms import get_eval_transforms, get_train_transforms


class BRISCDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None, root_dir: Path = config.ROOT_DIR):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.root_dir = root_dir

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        relative_path = Path(str(row["path"]).replace("\\", "/"))
        img_path = self.root_dir / relative_path
        # Support older manifests after the dataset directory was moved under data/.
        if not img_path.is_file() and relative_path.parts[:2] == ("dataset", "brisc2025"):
            img_path = config.DATASET_DIR.joinpath(*relative_path.parts[2:])
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = int(row["label_idx"])
        return img, label


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor | None:
    """
    Return inverse-frequency class weights if max/min class ratio > 1.5, else None.
    """
    counts = train_df["label_idx"].value_counts().sort_index()
    ratio = float(counts.max() / counts.min())
    if ratio <= 1.5:
        return None
    total = float(counts.sum())
    n_classes = len(config.CLASSES)
    weights = [total / (n_classes * float(counts.get(i, 1))) for i in range(n_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    splits_csv: Path = config.SPLITS_CSV,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: bool = config.PIN_MEMORY,
) -> tuple[dict[str, DataLoader], torch.Tensor | None]:
    # Fail before constructing loaders if the referenced dataset has not been downloaded.
    if not config.CLASSIFICATION_DIR.is_dir():
        # Tell the user how to populate the configured dataset directory.
        raise FileNotFoundError(
            f"Dataset images not found at {config.CLASSIFICATION_DIR}; run 00_download_data.py first."
        )
    df = pd.read_csv(splits_csv)
    use_pin = pin_memory and torch.cuda.is_available()

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    test_clean_df = df[(df["split"] == "test") & (~df["is_cross_split_dup"])]

    train_ds = BRISCDataset(train_df, transform=get_train_transforms())
    val_ds = BRISCDataset(val_df, transform=get_eval_transforms())
    test_ds = BRISCDataset(test_df, transform=get_eval_transforms())
    test_clean_ds = BRISCDataset(test_clean_df, transform=get_eval_transforms())

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
        ),
        "test_clean": DataLoader(
            test_clean_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
        ),
    }

    class_weights = compute_class_weights(train_df)
    return loaders, class_weights
