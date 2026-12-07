from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config


def classification_metrics(targets: Sequence[int], predictions: Sequence[int]) -> dict[str, Any]:
    if len(targets) == 0:
        raise ValueError("Cannot calculate classification metrics for an empty split.")
    if len(targets) != len(predictions):
        raise ValueError("Targets and predictions must have the same number of samples.")
    labels = list(range(len(config.CLASSES)))
    report = classification_report(
        targets,
        predictions,
        labels=labels,
        target_names=config.CLASSES,
        output_dict=True,
        zero_division=0,
    )
    precision_macro = precision_score(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    recall_macro = recall_score(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    f1_macro = f1_score(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    precision_weighted = precision_score(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    recall_weighted = recall_score(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    f1_weighted = f1_score(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    return {
        "samples": len(targets),
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "macro_f1": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
    }


def save_confusion_matrix_plot(metrics: dict[str, Any], output_path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(metrics["confusion_matrix"], dtype=np.int64),
        display_labels=config.CLASSES,
    )
    display.plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
