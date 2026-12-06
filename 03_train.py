"""
Phase 3: Train and evaluate a BRISC classification model.

Run: python 03_train.py
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

import config
from src.data import build_dataloaders
from src.evaluation import classification_metrics, save_confusion_matrix_plot
from src.models.custom_cnn import build_model
from src.utils import ensure_dirs, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BRISC brain MRI classifier.")
    parser.add_argument("--model", choices=("cnn_v1", "cnn_v2", "cnn_lstm"), default="cnn_v2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--splits-csv", type=Path, default=config.SPLITS_CSV)
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but this PyTorch installation cannot access CUDA.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return get_device()


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        all_targets.extend(labels.detach().cpu().tolist())
        all_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_targets, all_predictions)
    macro_f1 = f1_score(all_targets, all_predictions, average="macro", zero_division=0)
    return average_loss, accuracy, macro_f1


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []

    with torch.inference_mode():
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    return classification_metrics(targets, predictions)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if not args.splits_csv.is_file():
        raise FileNotFoundError(f"Split file not found: {args.splits_csv}. Run 02_preprocess.py first.")

    splits = pd.read_csv(args.splits_csv)
    for split in ("train", "val", "test"):
        if not (splits["split"] == split).any():
            raise ValueError(f"No {split!r} samples found in {args.splits_csv}.")

    set_seed(args.seed)
    ensure_dirs()
    device = select_device(args.device)
    loaders, class_weights = build_dataloaders(
        splits_csv=args.splits_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = build_model(args.model).to(device)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    checkpoint_path = config.MODELS_DIR / f"{args.model}_best.pth"
    metrics_path = config.RESULTS_DIR / f"{args.model}_metrics.json"
    history = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"Model: {args.model} ({sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters)")
    print(f"Device: {device}; train/val/test samples: "
          f"{len(loaders['train'].dataset)}/{len(loaders['val'].dataset)}/{len(loaders['test'].dataset)}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, train_f1 = run_epoch(
            model, loaders["train"], criterion, device, optimizer
        )
        val_loss, val_accuracy, val_f1 = run_epoch(
            model, loaders["val"], criterion, device
        )
        scheduler.step(val_f1)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train loss={train_loss:.4f} acc={train_accuracy:.4f} f1={train_f1:.4f} | "
            f"val loss={val_loss:.4f} acc={val_accuracy:.4f} f1={val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_macro_f1": val_f1,
                    "class_names": config.CLASSES,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping: validation macro-F1 did not improve for {args.patience} epochs.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    evaluation_results = {}
    for split_name, loader_name in (
        ("validation", "val"),
        ("test", "test"),
        ("test_clean", "test_clean"),
    ):
        split_metrics = evaluate(model, loaders[loader_name], device)
        plot_path = config.FIGURES_DIR / f"{args.model}_{split_name}_confusion_matrix.png"
        save_confusion_matrix_plot(
            split_metrics,
            plot_path,
            f"{args.model} - {split_name.replace('_', ' ').title()}",
        )
        split_metrics["confusion_matrix_plot"] = str(plot_path)
        evaluation_results[split_name] = split_metrics

    results = {
        "model": args.model,
        "device": str(device),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "class_names": config.CLASSES,
        "history": history,
        "validation": evaluation_results["validation"],
        "test": evaluation_results["test"],
        "test_clean": evaluation_results["test_clean"],
        "checkpoint": str(checkpoint_path),
    }
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(results, metrics_file, indent=2)

    print(f"Best checkpoint: {checkpoint_path} (epoch {best_epoch}, val macro-F1={best_val_f1:.4f})")
    test_metrics = evaluation_results["test"]
    clean_test_metrics = evaluation_results["test_clean"]
    print(
        f"Test accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['f1_macro']:.4f}, "
        f"weighted-F1={test_metrics['f1_weighted']:.4f}"
    )
    print(
        f"Clean test accuracy={clean_test_metrics['accuracy']:.4f}, "
        f"macro-F1={clean_test_metrics['f1_macro']:.4f}, "
        f"weighted-F1={clean_test_metrics['f1_weighted']:.4f}"
    )
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()
