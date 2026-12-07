import argparse
import json
from typing import Any

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

import config
from src.data import build_dataloaders
from src.evaluation import classification_metrics, save_confusion_matrix_plot
from src.models.pretrained_efficientnet import build_model
from src.utils import ensure_dirs, get_device, set_seed


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    if len(loader.dataset) == 0:
        raise ValueError("Cannot run an epoch with an empty data split.")
    total_loss = 0.0
    actual: list[int] = []
    predicted: list[int] = []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            actual.extend(labels.detach().cpu().tolist())
            predicted.extend(logits.argmax(dim=1).detach().cpu().tolist())
    return (
        total_loss / len(loader.dataset),
        accuracy_score(actual, predicted),
        f1_score(actual, predicted, average="macro", zero_division=0),
        actual,
        predicted,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune pretrained EfficientNet-B0 on BRISC.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of training epochs.")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for all data splits.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience, and batch-size must all be positive integers.")
    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError(f"Missing {config.SPLITS_CSV}; run 02_preprocess.py first.")
    ensure_dirs()
    set_seed()
    device = get_device()
    loaders, class_weights = build_dataloaders(batch_size=args.batch_size)
    model = build_model(pretrained=True).to(device)
    weights = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(
        [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    checkpoint_path = config.MODELS_DIR / "pretrained_efficientnet_b0.pth"
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, train_f1, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_accuracy, val_f1, _, _ = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "train_macro_f1": train_f1,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_f1,
                "learning_rate_features": optimizer.param_groups[0]["lr"],
                "learning_rate_classifier": optimizer.param_groups[1]["lr"],
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f} acc={train_accuracy:.4f} macro-F1={train_f1:.4f} | "
            f"val loss={val_loss:.4f} acc={val_accuracy:.4f} macro-F1={val_f1:.4f}"
        )
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": config.CLASSES,
                    "best_epoch": best_epoch,
                    "validation_loss": best_val_loss,
                    "architecture": "torchvision EfficientNet-B0",
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch} epochs; best epoch was {best_epoch}.")
                break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    evaluation_results: dict[str, Any] = {}
    for split_name, loader_name in (
        ("validation", "val"),
        ("test", "test"),
        ("test_clean", "test_clean"),
    ):
        split_loss, _, _, actual, predicted = run_epoch(
            model, loaders[loader_name], criterion, device
        )
        split_metrics = classification_metrics(actual, predicted)
        split_metrics["loss"] = split_loss
        plot_path = config.FIGURES_DIR / f"pretrained_efficientnet_b0_{split_name}_confusion_matrix.png"
        save_confusion_matrix_plot(
            split_metrics,
            plot_path,
            f"EfficientNet-B0 - {split_name.replace('_', ' ').title()}",
        )
        split_metrics["confusion_matrix_plot"] = str(plot_path)
        evaluation_results[split_name] = split_metrics
        print(
            f"{split_name}: loss={split_loss:.4f} accuracy={split_metrics['accuracy']:.4f} "
            f"macro-F1={split_metrics['f1_macro']:.4f} "
            f"weighted-F1={split_metrics['f1_weighted']:.4f}"
        )
    results_path = config.RESULTS_DIR / "pretrained_efficientnet_b0_metrics.json"
    results_path.write_text(
        json.dumps(
            {
                "architecture": "torchvision EfficientNet-B0",
                "pretrained_weights": "ImageNet DEFAULT",
                "classes": config.CLASSES,
                "best_epoch": checkpoint["best_epoch"],
                "best_validation_loss": checkpoint["validation_loss"],
                "history": history,
                "validation": evaluation_results["validation"],
                "test": evaluation_results["test"],
                "test_clean": evaluation_results["test_clean"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Test metrics: {results_path}")


if __name__ == "__main__":
    main()
