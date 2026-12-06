"""
Phase 2: Duplicate-aware StratifiedGroupKFold split and DataLoader sanity checks.
Run: python 02_preprocess.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

import config
from src.data import build_dataloaders
from src.utils import ensure_dirs, set_seed


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_duplicate_groups(df: pd.DataFrame, pairs_df: pd.DataFrame) -> pd.Series:
    uf = UnionFind(len(df))
    # Union exact SHA-256 duplicates
    for _, grp in df[df["sha256"] != ""].groupby("sha256"):
        idxs = grp.index.tolist()
        for k in idxs[1:]:
            uf.union(idxs[0], k)
    # Union near-duplicate pairs
    for _, row in pairs_df.iterrows():
        uf.union(int(row["idx_a"]), int(row["idx_b"]))
    return pd.Series([uf.find(i) for i in range(len(df))], index=df.index)


def save_augmented_grid(loader) -> None:
    images, labels = next(iter(loader))
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)

    n_show = min(12, len(images))
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for i, ax in enumerate(axes.flat):
        if i >= n_show:
            ax.axis("off")
            continue
        img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(config.IDX_TO_CLASS[int(labels[i])], fontsize=9)
        ax.axis("off")
    plt.suptitle("Augmented Training Batch Sanity Check", fontsize=12)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "07_augmented_samples.png", dpi=150)
    plt.close(fig)


def main() -> None:
    # Stop before rewriting split outputs when the source image dataset is missing.
    if not config.CLASSIFICATION_DIR.is_dir():
        # Direct the user to the existing dataset download step.
        raise FileNotFoundError(
            f"Dataset not found at {config.CLASSIFICATION_DIR}. Run 00_download_data.py first."
        )
    set_seed()
    ensure_dirs()

    audit_csv = config.DATA_DIR / "metadata_audit.csv"
    pairs_csv = config.DATA_DIR / "near_duplicate_pairs.csv"
    if not audit_csv.exists():
        raise FileNotFoundError(f"Missing {audit_csv}. Run 01_eda.py first.")

    df = pd.read_csv(audit_csv)
    df = df[~df["corrupt"]].reset_index(drop=True)
    pairs_df = pd.read_csv(pairs_csv) if pairs_csv.exists() else pd.DataFrame(columns=["idx_a", "idx_b", "hamming_dist"])

    df["dup_group"] = assign_duplicate_groups(df, pairs_df)

    # Split official train -> 80% train / 20% val using StratifiedGroupKFold (5 folds)
    train_mask = df["official_split"] == "train"
    train_pool = df[train_mask].copy()

    strat_col = train_pool["label"] + "_" + train_pool["plane"]
    # Fall back to label-only stratification if any label_plane stratum has < 5 groups
    min_groups_per_stratum = (
        train_pool.groupby(strat_col)["dup_group"].nunique().min()
    )
    y_strat = strat_col if min_groups_per_stratum >= 5 else train_pool["label"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    train_idx, val_idx = next(sgkf.split(train_pool, y_strat, groups=train_pool["dup_group"]))

    df["split"] = df["official_split"]
    pool_indices = train_pool.index.to_numpy()
    df.loc[pool_indices[train_idx], "split"] = "train"
    df.loc[pool_indices[val_idx], "split"] = "val"

    # Flag test images that share a duplicate group with train or val
    trainval_groups = set(df.loc[df["split"].isin(["train", "val"]), "dup_group"])
    df["is_cross_split_dup"] = (df["split"] == "test") & df["dup_group"].isin(trainval_groups)

    # Assertions: disjoint paths & no train/val group overlap
    train_paths = set(df.loc[df["split"] == "train", "path"])
    val_paths = set(df.loc[df["split"] == "val", "path"])
    test_paths = set(df.loc[df["split"] == "test", "path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    train_groups = set(df.loc[df["split"] == "train", "dup_group"])
    val_groups = set(df.loc[df["split"] == "val", "dup_group"])
    assert train_groups.isdisjoint(val_groups), "Duplicate group leaked across train and val!"

    df.to_csv(config.SPLITS_CSV, index=False)

    print("=== Split Summary ===")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\nCross-split duplicate test images flagged: {int(df['is_cross_split_dup'].sum())} / {len(test_paths)}")
    print(f"Saved splits -> {config.SPLITS_CSV}")

    # DataLoader sanity check
    loaders, class_weights = build_dataloaders()
    batch_x, batch_y = next(iter(loaders["train"]))
    assert batch_x.shape[1:] == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert batch_x.dtype == torch.float32
    assert set(batch_y.tolist()).issubset({0, 1, 2, 3})
    print(f"Batch check passed: shape={tuple(batch_x.shape)}, dtype={batch_x.dtype}")
    print(f"Class weights: {class_weights}")

    save_augmented_grid(loaders["train"])
    print(f"Saved augmented grid -> {config.FIGURES_DIR / '07_augmented_samples.png'}")


if __name__ == "__main__":
    main()
