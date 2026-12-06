# Import Path for writing confusion-matrix figures.
from pathlib import Path
# Import Sequence for typed target and prediction lists.
from typing import Any, Sequence
# Import NumPy to convert the saved matrix to the array expected by scikit-learn plotting.
import numpy as np
# Import Matplotlib for saving confusion-matrix plots.
import matplotlib.pyplot as plt
# Import all aggregate and per-class classification metrics used by both trainers.
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
# Use the shared project class order for all evaluation outputs.
import config


# Calculate a consistent set of four-class metrics for validation and test predictions.
def classification_metrics(targets: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    # Reject empty splits rather than producing misleading or undefined metrics.
    if len(targets) == 0:
        # Identify the invalid condition for the caller.
        raise ValueError("Cannot calculate classification metrics for an empty split.")
    # Ensure every target has exactly one corresponding model prediction.
    if len(targets) != len(predictions):
        # Explain the input-shape problem explicitly.
        raise ValueError("Targets and predictions must have the same number of samples.")
    # Include every configured class even when a split has no examples for a class.
    labels = list(range(len(config.CLASSES)))
    # Calculate class-wise precision, recall, F1, and support once for the saved report.
    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=config.CLASSES,
        output_dict=True,
        zero_division=0,
    )
    # Calculate macro averages with equal influence from every configured class.
    precision_macro = precision_score(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    # Calculate macro recall with equal influence from every configured class.
    recall_macro = recall_score(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    # Calculate macro F1 with equal influence from every configured class.
    f1_macro = f1_score(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    # Calculate weighted precision using each class's true sample count.
    precision_weighted = precision_score(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    # Calculate weighted recall using each class's true sample count.
    recall_weighted = recall_score(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    # Calculate weighted F1 using each class's true sample count.
    f1_weighted = f1_score(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    # Return stable scalar metric names and detailed per-class diagnostics.
    return {
        # Count evaluated examples.
        "samples": len(targets),
        # Report the fraction of all predictions that are correct.
        "accuracy": float(accuracy_score(targets, predictions)),
        # Give every class equal weight when averaging precision.
        "precision_macro": float(precision_macro),
        # Give every class equal weight when averaging recall.
        "recall_macro": float(recall_macro),
        # Give every class equal weight when averaging F1.
        "f1_macro": float(f1_macro),
        # Preserve the previous macro-F1 key for compatibility with existing results.
        "macro_f1": float(f1_macro),
        # Weight precision by each class's true sample count.
        "precision_weighted": float(precision_weighted),
        # Weight recall by each class's true sample count.
        "recall_weighted": float(recall_weighted),
        # Weight F1 by each class's true sample count.
        "f1_weighted": float(f1_weighted),
        # Keep the full per-class report for detailed analysis.
        "classification_report": report,
        # Keep confusion counts in the shared class order.
        "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
    }


# Save a labeled confusion-matrix figure for presentation and model comparison.
def save_confusion_matrix_plot(metrics: dict[str, Any], output_path: Path, title: str) -> None:
    # Create the plot canvas at a readable size.
    figure, axis = plt.subplots(figsize=(7, 6))
    # Render the stored matrix with the project's class labels.
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(metrics["confusion_matrix"], dtype=np.int64),
        display_labels=config.CLASSES,
    )
    # Draw integer counts without adding a redundant color scale.
    display.plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    # Add a split-specific title for clarity in reports.
    axis.set_title(title)
    # Keep labels and title within the saved figure.
    figure.tight_layout()
    # Ensure the destination folder exists before saving.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Save the plot as a high-resolution PNG.
    figure.savefig(output_path, dpi=150)
    # Close the figure so repeated evaluations do not leak memory.
    plt.close(figure)
