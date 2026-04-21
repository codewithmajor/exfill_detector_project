"""
metrics.py
-----------
Evaluation metrics, plotting utilities, and training progress tracking.

Author: Research Implementation
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score,
)
from typing import Dict, List, Optional, Tuple
import os
import json
import logging

logger = logging.getLogger(__name__)

# ── Color scheme for publication-quality plots ────────────────────────────────
COLORS = {
    "primary":   "#2563EB",
    "secondary": "#DC2626",
    "accent":    "#16A34A",
    "neutral":   "#6B7280",
    "background":"#F8FAFC",
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute comprehensive binary classification metrics.

    Args:
        y_true        : Ground truth labels (0/1)
        y_pred_proba  : Predicted probabilities (0-1)
        threshold     : Decision threshold

    Returns:
        Dict of metric name → value
    """
    y_pred = (y_pred_proba >= threshold).astype(int)

    metrics = {
        "accuracy":          accuracy_score(y_true, y_pred),
        "precision":         precision_score(y_true, y_pred, zero_division=0),
        "recall":            recall_score(y_true, y_pred, zero_division=0),
        "f1":                f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":           roc_auc_score(y_true, y_pred_proba),
        "avg_precision":     average_precision_score(y_true, y_pred_proba),
        "false_positive_rate": _false_positive_rate(y_true, y_pred),
        "false_negative_rate": _false_negative_rate(y_true, y_pred),
        "threshold":         threshold,
    }

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
) -> float:
    """Find threshold that maximizes F1 (or other metric) on validation data."""
    thresholds = np.linspace(0.1, 0.9, 80)
    best_score = -1
    best_thresh = 0.5

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "accuracy":
            score = accuracy_score(y_true, y_pred)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score = score
            best_thresh = t

    logger.info(f"Optimal threshold: {best_thresh:.3f} → {metric}={best_score:.4f}")
    return best_thresh


def _false_positive_rate(y_true, y_pred):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return fp / (fp + tn + 1e-9)


def _false_negative_rate(y_true, y_pred):
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    return fn / (fn + tp + 1e-9)


# ── Plotting Functions ────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float],
    val_accs: List[float],
    save_path: str = "results/training_curves.png",
):
    """Plot loss and accuracy curves over training epochs."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0F172A")

    epochs = range(1, len(train_losses) + 1)

    # Loss
    ax1.set_facecolor("#1E293B")
    ax1.plot(epochs, train_losses, color=COLORS["primary"],  lw=2, label="Train Loss", marker="o", ms=4)
    ax1.plot(epochs, val_losses,   color=COLORS["secondary"], lw=2, label="Val Loss",   marker="s", ms=4)
    ax1.set_title("Training & Validation Loss", color="white", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", color="white")
    ax1.set_ylabel("Loss",  color="white")
    ax1.legend(facecolor="#1E293B", labelcolor="white")
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#475569")
    ax1.grid(True, alpha=0.3, color="#475569")

    # Accuracy
    ax2.set_facecolor("#1E293B")
    ax2.plot(epochs, train_accs, color=COLORS["primary"],  lw=2, label="Train Acc", marker="o", ms=4)
    ax2.plot(epochs, val_accs,   color=COLORS["accent"],   lw=2, label="Val Acc",   marker="s", ms=4)
    ax2.set_title("Training & Validation Accuracy", color="white", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch", color="white")
    ax2.set_ylabel("Accuracy", color="white")
    ax2.legend(facecolor="#1E293B", labelcolor="white")
    ax2.tick_params(colors="white")
    ax2.spines[:].set_color("#475569")
    ax2.grid(True, alpha=0.3, color="#475569")
    ax2.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Training curves saved to {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = "results/confusion_matrix.png",
    class_names: List[str] = ["Benign", "Exfiltration"],
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0F172A")

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Confusion Matrix (Counts)", "Confusion Matrix (Normalized)"],
        ["d", ".2%"],
    ):
        ax.set_facecolor("#1E293B")
        sns.heatmap(
            data, annot=True, fmt=fmt, ax=ax,
            xticklabels=class_names, yticklabels=class_names,
            cmap="Blues", linewidths=0.5, linecolor="#334155",
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted", color="white")
        ax.set_ylabel("Actual",    color="white")
        ax.tick_params(colors="white")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    save_path: str = "results/roc_curve.png",
    model_name: str = "Hybrid Transformer-CNN",
):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    prec, rec, _ = precision_recall_curve(y_true, y_pred_proba)
    ap = average_precision_score(y_true, y_pred_proba)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0F172A")

    # ROC
    ax1.set_facecolor("#1E293B")
    ax1.plot(fpr, tpr, color=COLORS["primary"], lw=2.5, label=f"{model_name}\nAUC = {auc:.4f}")
    ax1.plot([0, 1], [0, 1], color=COLORS["neutral"], lw=1, linestyle="--", label="Random (AUC=0.5)")
    ax1.fill_between(fpr, tpr, alpha=0.15, color=COLORS["primary"])
    ax1.set_title("ROC Curve", color="white", fontsize=14, fontweight="bold")
    ax1.set_xlabel("False Positive Rate", color="white")
    ax1.set_ylabel("True Positive Rate",  color="white")
    ax1.legend(facecolor="#1E293B", labelcolor="white", fontsize=10)
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#475569")
    ax1.grid(True, alpha=0.3, color="#475569")
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1.01])

    # PR
    ax2.set_facecolor("#1E293B")
    ax2.plot(rec, prec, color=COLORS["accent"], lw=2.5, label=f"AP = {ap:.4f}")
    ax2.fill_between(rec, prec, alpha=0.15, color=COLORS["accent"])
    ax2.set_title("Precision-Recall Curve", color="white", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Recall",    color="white")
    ax2.set_ylabel("Precision", color="white")
    ax2.legend(facecolor="#1E293B", labelcolor="white", fontsize=10)
    ax2.tick_params(colors="white")
    ax2.spines[:].set_color("#475569")
    ax2.grid(True, alpha=0.3, color="#475569")
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1.01])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info(f"ROC curve saved to {save_path}")


def print_epoch_summary(
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: float,
    metrics: Dict[str, float],
):
    """Pretty-print epoch summary to console."""
    line = (
        f"Epoch [{epoch:3d}/{total_epochs}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Val Loss: {val_loss:.4f} "
        f"| Acc: {metrics['accuracy']:.4f} "
        f"| P: {metrics['precision']:.4f} "
        f"| R: {metrics['recall']:.4f} "
        f"| F1: {metrics['f1']:.4f} "
        f"| AUC: {metrics['roc_auc']:.4f}"
    )
    print(line)


def save_metrics(metrics: Dict, path: str = "results/metrics.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Convert numpy types to Python native
    clean = {k: float(v) if hasattr(v, "item") else v for k, v in metrics.items()}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    logger.info(f"Metrics saved to {path}")


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = ["Benign", "Exfiltration"],
):
    """Print full classification report."""
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
