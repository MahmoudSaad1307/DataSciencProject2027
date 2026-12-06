"""
Download BRISC 2025 from Kaggle into the configured dataset directory and verify it.
Run: python 00_download_data.py
"""
import shutil
from pathlib import Path
import kagglehub

import config


def find_classification_root(base: Path) -> Path | None:
    if (base / "classification_task" / "train").exists():
        return base
    for p in base.rglob("classification_task"):
        if (p / "train").exists() and (p / "test").exists():
            return p.parent
    return None


def main() -> None:
    existing = find_classification_root(config.DATASET_DIR)
    if existing is not None:
        print(f"Dataset already present at: {existing}")
    else:
        if config.DATASET_DIR.exists():
            raise FileExistsError(
                f"Dataset destination already exists but is incomplete: {config.DATASET_DIR}. "
                "Move it aside before downloading a clean copy."
            )
        print("Downloading briscdataset/brisc2025 via kagglehub...")
        downloaded_path = Path(kagglehub.dataset_download("briscdataset/brisc2025"))
        print(f"Downloaded cache path: {downloaded_path}")

        src_root = find_classification_root(downloaded_path)
        if src_root is None:
            raise FileNotFoundError(
                f"Could not locate classification_task/train inside {downloaded_path}"
            )

        config.DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_root, config.DATASET_DIR)
        print(f"Copied dataset to: {config.DATASET_DIR}")

    # Verify expected split counts
    for split in ("train", "test"):
        split_dir = config.CLASSIFICATION_DIR / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing directory: {split_dir}")
        total = 0
        print(f"\n[{split.upper()}]")
        for cls in config.CLASSES:
            cls_dir = split_dir / cls
            count = len(list(cls_dir.glob("*"))) if cls_dir.exists() else 0
            total += count
            print(f"  {cls:12s}: {count}")
        print(f"  TOTAL       : {total}")


if __name__ == "__main__":
    main()
