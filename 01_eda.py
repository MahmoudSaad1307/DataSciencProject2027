"""
Phase 1: Data Quality Audit & Exploratory Data Analysis (EDA).
Run: python 01_eda.py
"""
import hashlib
import json
from pathlib import Path

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tqdm import tqdm

import config
from src.utils import ensure_dirs, parse_brisc_filename, set_seed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_dataset() -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        for cls in config.CLASSES:
            cls_dir = config.CLASSIFICATION_DIR / split / cls
            if not cls_dir.exists():
                continue
            files = sorted(cls_dir.glob("*"))
            for p in tqdm(files, desc=f"Scanning {split}/{cls}", leave=False):
                meta = parse_brisc_filename(p)
                corrupt = False
                width = height = 0
                mode = "unknown"
                phash_hex = ""
                mean_int = std_int = np.nan

                try:
                    with Image.open(p) as im:
                        im.verify()
                    with Image.open(p) as im:
                        width, height = im.size
                        mode = im.mode
                        gray = im.convert("L")
                        phash_hex = str(imagehash.phash(gray))
                        arr = np.asarray(gray, dtype=np.float32) / 255.0
                        mean_int = float(arr.mean())
                        std_int = float(arr.std())
                except Exception:
                    corrupt = True

                rows.append({
                    "path": str(p.relative_to(config.ROOT_DIR)),
                    "official_split": split,
                    "label": cls,
                    "label_idx": config.CLASS_TO_IDX[cls],
                    "plane": meta["plane"],
                    "tumor_code": meta["tumor_code"],
                    "sequence": meta["sequence"],
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "corrupt": corrupt,
                    "sha256": sha256_file(p) if not corrupt else "",
                    "phash": phash_hex,
                    "mean_intensity": mean_int,
                    "std_intensity": std_int,
                })
    return pd.DataFrame(rows)


def find_near_duplicates(df: pd.DataFrame, threshold: int = config.PHASH_THRESHOLD) -> list[tuple[int, int, int]]:
    """Find pairs (i, j, hamming_dist) with phash distance <= threshold."""
    valid = df[~df["corrupt"] & (df["phash"] != "")].reset_index()
    # Convert 16-char hex phash to uint64 for fast vectorized Hamming distance
    hashes = np.array([int(h, 16) for h in valid["phash"]], dtype=np.uint64)
    orig_indices = valid["index"].to_numpy()

    pairs = []
    n = len(hashes)
    for i in range(n):
        xor = hashes[i + 1:] ^ hashes[i]
        # Vectorized popcount via bit_count in Python or byte lookup
        dists = np.unpackbits(xor.view(np.uint8)).reshape(-1, 8).sum(axis=1)
        # Wait: uint64 is 8 bytes, so reshape(-1, 8) gives 64 bits per item?
        # No, unpackbits on uint8 gives 8 bits per byte -> 64 bits per uint64!
        dists = np.unpackbits(xor.view(np.uint8)).reshape(-1, 64).sum(axis=1)
        matches = np.where(dists <= threshold)[0]
        for m in matches:
            j = i + 1 + int(m)
            pairs.append((int(orig_indices[i]), int(orig_indices[j]), int(dists[m])))
    return pairs


def save_eda_figures(df: pd.DataFrame, near_pairs: list[tuple[int, int, int]]) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Class distribution (train vs test)
    fig, ax = plt.subplots(figsize=(8, 5))
    order = config.CLASSES
    sns.countplot(data=df, x="label", hue="official_split", order=order, ax=ax)
    ax.set_title("Class Distribution by Official Split")
    ax.set_xlabel("Tumor Class")
    ax.set_ylabel("Image Count")
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Plane x Class heatmap
    ct = pd.crosstab(df["label"], df["plane"]).reindex(order)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("MRI Plane vs Class Distribution (All Splits)")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "02_plane_class_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Image dimensions
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["width"], bins=20, ax=axes[0], color="steelblue")
    axes[0].set_title("Image Width Distribution")
    sns.histplot(df["height"], bins=20, ax=axes[1], color="darkorange")
    axes[1].set_title("Image Height Distribution")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "03_image_dimensions.png", dpi=150)
    plt.close(fig)

    # 4. Pixel intensity distribution per class
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls in order:
        sub = df[df["label"] == cls]["mean_intensity"].dropna()
        sns.kdeplot(sub, label=cls, ax=ax, fill=False)
    ax.set_title("Mean Normalized Pixel Intensity by Class")
    ax.set_xlabel("Mean Intensity [0, 1]")
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "04_intensity_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Sample images grid (4 classes x 4 samples)
    fig, axes = plt.subplots(len(order), 4, figsize=(10, 10))
    for r, cls in enumerate(order):
        sub = df[(df["label"] == cls) & (~df["corrupt"])].sample(
            min(4, len(df[df["label"] == cls])), random_state=config.SEED
        )
        for c, (_, row) in enumerate(sub.iterrows()):
            img = Image.open(config.ROOT_DIR / row["path"]).convert("L")
            axes[r, c].imshow(img, cmap="gray")
            axes[r, c].set_title(f"{cls} ({row['plane']})", fontsize=9)
            axes[r, c].axis("off")
    plt.suptitle("Sample MRI Images per Class", fontsize=13)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "05_sample_images.png", dpi=150)
    plt.close(fig)

    # 6. Cross-split near-duplicate gallery (up to 6 pairs)
    cross_pairs = [
        (i, j, d)
        for i, j, d in near_pairs
        if df.loc[i, "official_split"] != df.loc[j, "official_split"]
    ]
    if cross_pairs:
        show = cross_pairs[:6]
        fig, axes = plt.subplots(len(show), 2, figsize=(6, 3 * len(show)))
        if len(show) == 1:
            axes = np.array([axes])
        for row_idx, (i, j, d) in enumerate(show):
            for col_idx, idx in enumerate((i, j)):
                r = df.loc[idx]
                img = Image.open(config.ROOT_DIR / r["path"]).convert("L")
                axes[row_idx, col_idx].imshow(img, cmap="gray")
                axes[row_idx, col_idx].set_title(
                    f"{r['official_split']} | {r['label']} (d={d})", fontsize=8
                )
                axes[row_idx, col_idx].axis("off")
        plt.suptitle("Sample Cross-Split Near-Duplicates", fontsize=12)
        plt.tight_layout()
        plt.savefig(config.FIGURES_DIR / "06_duplicate_pairs.png", dpi=150)
        plt.close(fig)


def main() -> None:
    set_seed()
    ensure_dirs()

    if not config.CLASSIFICATION_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.CLASSIFICATION_DIR}. Run 00_download_data.py first."
        )

    df = scan_dataset()
    audit_csv = config.DATA_DIR / "metadata_audit.csv"
    df.to_csv(audit_csv, index=False)

    # Exact duplicates
    exact_groups = df[df["sha256"] != ""].groupby("sha256")
    exact_dup_files = int(sum(len(g) - 1 for _, g in exact_groups if len(g) > 1))
    cross_exact = int(
        sum(1 for _, g in exact_groups if g["official_split"].nunique() > 1)
    )

    # Near duplicates
    near_pairs = find_near_duplicates(df, config.PHASH_THRESHOLD)
    cross_near = [
        (i, j, d)
        for i, j, d in near_pairs
        if df.loc[i, "official_split"] != df.loc[j, "official_split"]
    ]

    # Save near-duplicate pairs for Phase 2 split grouping
    pairs_df = pd.DataFrame(near_pairs, columns=["idx_a", "idx_b", "hamming_dist"])
    pairs_df.to_csv(config.DATA_DIR / "near_duplicate_pairs.csv", index=False)

    class_counts = df.groupby(["official_split", "label"]).size().unstack(fill_value=0)
    train_counts = df[df["official_split"] == "train"]["label"].value_counts()
    imbalance_ratio = float(train_counts.max() / train_counts.min())

    summary = {
        "total_images": int(len(df)),
        "train_images": int((df["official_split"] == "train").sum()),
        "test_images": int((df["official_split"] == "test").sum()),
        "corrupt_images": int(df["corrupt"].sum()),
        "exact_duplicate_extra_files": exact_dup_files,
        "cross_split_exact_duplicate_groups": cross_exact,
        "near_duplicate_pairs_total": int(len(near_pairs)),
        "cross_split_near_duplicate_pairs": int(len(cross_near)),
        "train_imbalance_ratio": round(imbalance_ratio, 3),
        "modes": df["mode"].value_counts().to_dict(),
        "unique_resolutions": int(df[["width", "height"]].drop_duplicates().shape[0]),
    }

    with open(config.AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_eda_figures(df, near_pairs)

    print("=== BRISC 2025 Audit Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("\nClass counts by split:")
    print(class_counts)
    print(f"\nSaved audit CSV -> {audit_csv}")
    print(f"Saved figures   -> {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
