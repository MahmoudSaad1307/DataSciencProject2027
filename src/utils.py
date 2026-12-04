import random
from pathlib import Path
import numpy as np
import torch

import config


def set_seed(seed: int = config.SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dirs() -> None:
    """Create all project output directories if they do not exist."""
    for d in (config.DATA_DIR, config.MODELS_DIR, config.RESULTS_DIR, config.FIGURES_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


def parse_brisc_filename(path: Path) -> dict:
    """
    Parse metadata from BRISC filename convention:
    e.g. brisc2025_train_00001_gl_ax_t1.jpg
    """
    stem = path.stem
    parts = stem.split("_")
    info = {
        "filename": path.name,
        "split_name": parts[1] if len(parts) > 1 else "unknown",
        "sample_id": parts[2] if len(parts) > 2 else "unknown",
        "tumor_code": parts[3] if len(parts) > 3 else "unknown",
        "plane": parts[4] if len(parts) > 4 else "unknown",
        "sequence": parts[5] if len(parts) > 5 else "unknown",
    }
    return info
