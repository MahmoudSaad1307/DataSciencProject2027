# Import the argument parser for configurable training runs.
import argparse
# Import JSON output for machine-readable held-out evaluation results.
import json
# Import typing helpers for metric dictionaries.
from typing import Any
# Import pandas-backed project data loading indirectly through the project loader builder.
import torch
# Import PyTorch's cross-entropy objective.
from torch import nn
# Import AdamW and validation-loss learning-rate scheduling.
from torch.optim import AdamW
# Import the shared PyTorch loader type for the epoch helper.
from torch.utils.data import DataLoader
# Import the epoch-level accuracy and F1 metrics.
from sklearn.metrics import accuracy_score, f1_score
# Import project settings and shared loaders, model, and utilities.
import config
# Import the project's shared split-aware DataLoader builder.
from src.data import build_dataloaders
# Import shared metrics and confusion-matrix plotting for model comparison.
from src.evaluation import classification_metrics, save_confusion_matrix_plot
# Import this file's EfficientNet-B0 model factory.
from src.models.pretrained_efficientnet import build_model
# Import existing reproducibility, output-directory, and device helpers.
from src.utils import ensure_dirs, get_device, set_seed


# Run one complete training or evaluation epoch and return loss and class predictions.
def run_epoch(
    # Receive the EfficientNet model to train or evaluate.
    model: nn.Module,
    # Receive the split-specific batch loader.
    loader: DataLoader,
    # Receive the classification loss function.
    criterion: nn.Module,
    # Receive the CPU or CUDA execution device.
    device: torch.device,
    # Optionally receive an optimizer to enable training updates.
    optimizer: torch.optim.Optimizer | None = None,
    # Return loss, accuracy, macro-F1, observed labels, and predicted labels.
) -> tuple[float, float, float, list[int], list[int]]:
    # Treat a supplied optimizer as the signal to update model parameters.
    training = optimizer is not None
    # Set train/evaluation mode so dropout and batch normalization behave correctly.
    model.train(training)
    # Refuse to report misleading metrics when a requested split has no examples.
    if len(loader.dataset) == 0:
        # Explain which configured data split needs to be fixed.
        raise ValueError("Cannot run an epoch with an empty data split.")
    # Track the sum of per-example losses for an exact epoch mean.
    total_loss = 0.0
    # Collect labels and predictions to calculate split-level classification metrics.
    actual: list[int] = []
    # Collect predicted class indices in the same order as the labels.
    predicted: list[int] = []
    # Enable gradients only for training batches.
    with torch.set_grad_enabled(training):
        # Process every batch provided by the shared project DataLoader.
        for images, labels in loader:
            # Move input images to the selected CPU or CUDA device.
            images = images.to(device, non_blocking=True)
            # Move class labels to the same device as the model.
            labels = labels.to(device, non_blocking=True)
            # Clear stale gradients before the next optimization step.
            if training:
                # Set gradients to None to reduce memory use and improve performance.
                optimizer.zero_grad(set_to_none=True)
            # Calculate raw class logits from EfficientNet-B0.
            logits = model(images)
            # Calculate cross-entropy loss from logits and integer class labels.
            loss = criterion(logits, labels)
            # Compute gradients and update the model only during training.
            if training:
                # Backpropagate the current batch's loss.
                loss.backward()
                # Apply the optimizer's parameter update.
                optimizer.step()
            # Add the batch's summed loss for a correctly weighted epoch average.
            total_loss += float(loss.item()) * labels.size(0)
            # Append ground-truth labels for split-level metrics.
            actual.extend(labels.detach().cpu().tolist())
            # Append predicted class indices for split-level metrics.
            predicted.extend(logits.argmax(dim=1).detach().cpu().tolist())
    # Return mean loss, accuracy, macro-F1, and predictions for downstream reporting.
    return (
        # Normalize accumulated loss by the exact number of examples.
        total_loss / len(loader.dataset),
        # Report overall split accuracy.
        accuracy_score(actual, predicted),
        # Report macro-F1 so each tumor class contributes equally.
        f1_score(actual, predicted, average="macro", zero_division=0),
        # Return ground-truth labels for detailed test reporting.
        actual,
        # Return model predictions for detailed test reporting.
        predicted,
        # Close the tuple of epoch metrics and predictions.
    )


# Parse only the training options needed for this pretrained model.
def parse_args() -> argparse.Namespace:
    # Create a command-line parser with a short model-specific description.
    parser = argparse.ArgumentParser(description="Fine-tune pretrained EfficientNet-B0 on BRISC.")
    # Let the user control the maximum training duration.
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of training epochs.")
    # Stop when validation loss has not improved for this many epochs.
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience.")
    # Use a conservative default batch size suitable for modest GPUs.
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for all data splits.")
    # Return the parsed options to the training entry point.
    return parser.parse_args()


# Train the pretrained model, select it using validation loss, and evaluate held-out test data.
def main() -> None:
    # Read user-provided training options.
    args = parse_args()
    # Reject invalid settings before creating loaders or starting an experiment.
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        # Explain that training length, patience, and batch size must be positive.
        raise ValueError("epochs, patience, and batch-size must all be positive integers.")
    # Stop with an actionable message if preprocessing has not generated the split manifest.
    if not config.SPLITS_CSV.exists():
        # Point the user to the existing preprocessing stage that creates this file.
        raise FileNotFoundError(f"Missing {config.SPLITS_CSV}; run 02_preprocess.py first.")
    # Initialize output directories shared by the existing project.
    ensure_dirs()
    # Seed Python, NumPy, and PyTorch for a repeatable experiment.
    set_seed()
    # Select CUDA automatically when available, otherwise use CPU.
    device = get_device()
    # Build the existing train, validation, test, and duplicate-clean test loaders.
    loaders, class_weights = build_dataloaders(batch_size=args.batch_size)
    # Construct EfficientNet-B0 and load its official ImageNet pretrained weights.
    model = build_model(pretrained=True).to(device)
    # Move optional imbalance weights to the same device as the model.
    weights = class_weights.to(device) if class_weights is not None else None
    # Use the standard multi-class objective with optional training-set class weights.
    criterion = nn.CrossEntropyLoss(weight=weights)
    # Fine-tune the pretrained feature extractor gently and learn the new head faster.
    optimizer = AdamW(
        # Use a lower learning rate for pretrained features and a higher one for the new head.
        [
            # Update pretrained visual features conservatively.
            {"params": model.features.parameters(), "lr": 1e-4},
            # Adapt the randomly initialized classification layer faster.
            {"params": model.classifier.parameters(), "lr": 1e-3},
            # Close the optimizer parameter groups.
        ],
        # Apply weight decay to reduce overfitting.
        weight_decay=1e-4,
        # Close the AdamW configuration.
    )
    # Reduce both learning rates when validation loss stops improving.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    # Store the best validation-loss checkpoint outside the source tree.
    checkpoint_path = config.MODELS_DIR / "pretrained_efficientnet_b0.pth"
    # Initialize the best observed validation loss to positive infinity.
    best_val_loss = float("inf")
    # Track the epoch associated with the selected checkpoint.
    best_epoch = 0
    # Count consecutive epochs without a meaningful validation-loss improvement.
    epochs_without_improvement = 0
    # Keep epoch metrics so training and validation behavior can be reviewed later.
    history: list[dict[str, float | int]] = []
    # Train until the requested maximum or early-stopping criterion is reached.
    for epoch in range(1, args.epochs + 1):
        # Optimize the model using only the training split.
        train_loss, train_accuracy, train_f1, _, _ = run_epoch(model, loaders["train"], criterion, device, optimizer)
        # Measure generalization on validation data without updating the model.
        val_loss, val_accuracy, val_f1, _, _ = run_epoch(model, loaders["val"], criterion, device)
        # Adjust learning rates based on validation loss.
        scheduler.step(val_loss)
        # Record train and validation metrics for the saved experiment report.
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
        # Print both training and validation metrics to monitor overfitting.
        print(
            # Include epoch progress and training metrics.
            f"Epoch {epoch:02d}/{args.epochs} | "
            # Include validation metrics for early stopping and comparison.
            f"train loss={train_loss:.4f} acc={train_accuracy:.4f} macro-F1={train_f1:.4f} | "
            # Complete the printed validation metric summary.
            f"val loss={val_loss:.4f} acc={val_accuracy:.4f} macro-F1={val_f1:.4f}"
            # Close this epoch's progress message.
        )
        # Save a checkpoint whenever validation loss improves.
        if val_loss < best_val_loss - 1e-4:
            # Record the best validation loss for early stopping.
            best_val_loss = val_loss
            # Record which epoch produced this checkpoint.
            best_epoch = epoch
            # Reset the early-stopping counter after an improvement.
            epochs_without_improvement = 0
            # Persist model weights and enough metadata to identify the experiment.
            torch.save(
                # Save model parameters and metadata required to identify the selected checkpoint.
                {
                    # Preserve the selected network parameters.
                    "model_state_dict": model.state_dict(),
                    # Preserve the output label order.
                    "classes": config.CLASSES,
                    # Preserve which epoch yielded the best validation loss.
                    "best_epoch": best_epoch,
                    # Preserve the validation metric used for model selection.
                    "validation_loss": best_val_loss,
                    # Identify the architecture in the saved checkpoint.
                    "architecture": "torchvision EfficientNet-B0",
                    # Close the checkpoint payload.
                },
                # Write the best checkpoint to the configured model directory.
                checkpoint_path,
                # Close the checkpoint save operation.
            )
        # Count validation epochs that did not improve the selected checkpoint.
        else:
            # Increase the consecutive non-improvement count.
            epochs_without_improvement += 1
            # Stop once the configured patience has been exhausted.
            if epochs_without_improvement >= args.patience:
                # Explain why training has ended.
                print(f"Early stopping after {epoch} epochs; best epoch was {best_epoch}.")
                # Leave the training loop and restore the best validation checkpoint.
                break
    # Load the model selected exclusively with validation data.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    # Restore the selected model weights before any test-set evaluation.
    model.load_state_dict(checkpoint["model_state_dict"])
    # Prepare comparable validation, official test, and duplicate-clean test evaluations.
    evaluation_results: dict[str, Any] = {}
    # Evaluate the selected checkpoint on validation and both held-out test variants.
    for split_name, loader_name in (
        ("validation", "val"),
        ("test", "test"),
        ("test_clean", "test_clean"),
    ):
        # Collect predictions and loss without updating the selected model.
        split_loss, _, _, actual, predicted = run_epoch(
            model, loaders[loader_name], criterion, device
        )
        # Calculate the same aggregate and per-class metrics used by the custom CNN.
        split_metrics = classification_metrics(actual, predicted)
        # Include loss alongside the classification scores.
        split_metrics["loss"] = split_loss
        # Save a confusion-matrix figure for this split.
        plot_path = config.FIGURES_DIR / f"pretrained_efficientnet_b0_{split_name}_confusion_matrix.png"
        # Draw and save the matrix using the shared class order.
        save_confusion_matrix_plot(
            split_metrics,
            plot_path,
            f"EfficientNet-B0 - {split_name.replace('_', ' ').title()}",
        )
        # Store the image path so the report points to its corresponding plot.
        split_metrics["confusion_matrix_plot"] = str(plot_path)
        # Save metrics under the split name for direct comparison with the custom model.
        evaluation_results[split_name] = split_metrics
        # Print the key scores for quick review after evaluation.
        print(
            f"{split_name}: loss={split_loss:.4f} accuracy={split_metrics['accuracy']:.4f} "
            f"macro-F1={split_metrics['f1_macro']:.4f} "
            f"weighted-F1={split_metrics['f1_weighted']:.4f}"
        )
    # Save the test results alongside the project's other experiment outputs.
    results_path = config.RESULTS_DIR / "pretrained_efficientnet_b0_metrics.json"
    # Write readable JSON with model-selection metadata and both test evaluations.
    results_path.write_text(
        # Serialize architecture, checkpoint selection, and held-out metrics.
        json.dumps(
            # Include enough metadata to identify the selected experiment.
            {
                # Name the pretrained architecture.
                "architecture": "torchvision EfficientNet-B0",
                # Record the pretrained weight source.
                "pretrained_weights": "ImageNet DEFAULT",
                # Record the classification label ordering.
                "classes": config.CLASSES,
                # Record which epoch was selected using validation data.
                "best_epoch": checkpoint["best_epoch"],
                # Record the best validation loss.
                "best_validation_loss": checkpoint["validation_loss"],
                # Preserve epoch-level learning and validation history.
                "history": history,
                # Save the fully detailed validation metrics and plot path.
                "validation": evaluation_results["validation"],
                # Save the fully detailed official test metrics and plot path.
                "test": evaluation_results["test"],
                # Save the test metrics excluding flagged cross-split duplicates.
                "test_clean": evaluation_results["test_clean"],
                # Close the experiment metadata object.
            },
            # Indent the output for convenient reading and review.
            indent=2,
            # Close the JSON serialization call.
        ),
        # Write the results as UTF-8 text.
        encoding="utf-8",
        # Close the results file write.
    )
    # Print the locations of the final checkpoint and evaluation report.
    print(f"Best checkpoint: {checkpoint_path}")
    # Print the saved metrics location for easy retrieval.
    print(f"Test metrics: {results_path}")


# Run this module as a standalone training script.
if __name__ == "__main__":
    # Start the training and evaluation workflow.
    main()
