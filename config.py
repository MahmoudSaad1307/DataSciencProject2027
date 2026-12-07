from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset" / "brisc2025"
if not DATASET_DIR.is_dir() and (ROOT_DIR / "data" / "brisc2025").is_dir():
    DATASET_DIR = ROOT_DIR / "data" / "brisc2025"
CLASSIFICATION_DIR = DATASET_DIR / "classification_task"
MANIFEST_CSV = DATASET_DIR / "manifest.csv"

DATA_DIR = ROOT_DIR / "data"
SPLITS_CSV = DATA_DIR / "splits.csv"
AUDIT_JSON = DATA_DIR / "audit_summary.json"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

CLASSES = ["glioma", "meningioma", "pituitary", "no_tumor"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

SEED = 42

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VAL_FRACTION = 0.20
PHASH_THRESHOLD = 4

BATCH_SIZE = 32
NUM_WORKERS = 0
PIN_MEMORY = True
