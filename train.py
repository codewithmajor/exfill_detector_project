"""
train.py
---------
Full training pipeline for HybridExfilDetector.

Features:
- AdamW optimizer with cosine annealing LR schedule
- BCEWithLogitsLoss with pos_weight for class imbalance
- Auxiliary loss for intermediate supervision
- Early stopping with best-checkpoint saving
- GPU/CPU auto-detection (Colab compatible)
- Per-epoch metrics: Loss | Acc | P | R | F1 | AUC

Usage:
    python train.py                     # Auto-generate synthetic data
    python train.py --data data/my.csv  # Use real dataset
    python train.py --epochs 50 --batch_size 256
"""

import os
import sys
import time
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hybrid_model import HybridExfilDetector, build_model
from utils.preprocessing import load_dataset, prepare_data
from utils.metrics import (
    compute_metrics, print_epoch_summary, save_metrics,
    plot_training_curves, plot_confusion_matrix, plot_roc_curve,
    find_optimal_threshold, print_classification_report,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("results/training.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "epochs":             50,
    "batch_size":         256,
    "learning_rate":      3e-4,
    "weight_decay":       1e-4,
    "early_stopping":     10,
    "label_smoothing":    0.05,
    "aux_loss_weight":    0.2,    # Weight for auxiliary branch losses
    "gradient_clip":      1.0,
    "dropout":            0.15,
    "transformer_dim":    64,
    "cnn_dim":            64,
    "fusion_dims":        [256, 128, 64],
    "use_attention_fusion": True,
    "use_cnn":            True,
    "checkpoint_dir":     "models/checkpoints",
    "results_dir":        "results",
}


# ── Dataset Utilities ─────────────────────────────────────────────────────────

def make_weighted_sampler(y_train: np.ndarray) -> WeightedRandomSampler:
    """Create weighted random sampler to handle class imbalance."""
    class_counts = np.bincount(y_train.astype(int))
    weights = 1.0 / class_counts
    sample_weights = torch.tensor([weights[int(y)] for y in y_train], dtype=torch.float)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def create_dataloaders(data: dict, batch_size: int, use_sampler: bool = True):
    """Convert numpy arrays to PyTorch DataLoaders."""

    def to_tensor(X, y):
        return TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )

    train_ds = to_tensor(data["X_train"], data["y_train"])
    val_ds   = to_tensor(data["X_val"],   data["y_val"])
    test_ds  = to_tensor(data["X_test"],  data["y_test"])

    sampler = make_weighted_sampler(data["y_train"]) if use_sampler else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader


# ── Label Smoothing Loss ──────────────────────────────────────────────────────

class LabelSmoothingBCE(nn.Module):
    """BCEWithLogits + label smoothing for better calibration."""

    def __init__(self, pos_weight: torch.Tensor = None, smoothing: float = 0.05):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="mean")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Smooth: 0 → ε, 1 → 1-ε
        smooth_targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits.squeeze(1), smooth_targets)


# ── Training Loop ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: HybridExfilDetector,
    loader: DataLoader,
    optimizer: AdamW,
    criterion: nn.Module,
    scheduler,
    device: torch.device,
    grad_clip: float,
    aux_loss_weight: float,
) -> float:
    """Single training epoch. Returns mean loss."""
    model.train()
    total_loss = 0.0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Forward with auxiliary outputs
        logits, (aux_t, aux_c) = model(X_batch, return_aux=True)

        # Main loss
        loss_main = criterion(logits.squeeze(1), y_batch)

        # Auxiliary losses (deep supervision)
        loss_aux_t = criterion(aux_t.squeeze(1), y_batch)
        loss_aux_c = criterion(aux_c.squeeze(1), y_batch)
        loss_aux   = (loss_aux_t + loss_aux_c) / 2

        loss = loss_main + aux_loss_weight * loss_aux

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss_main.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: HybridExfilDetector,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model. Returns (loss, y_true, y_pred_proba)."""
    model.eval()
    total_loss = 0.0
    all_probs  = []
    all_labels = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        logits = model(X_batch)
        loss   = criterion(logits.squeeze(1), y_batch)
        probs  = torch.sigmoid(logits.squeeze(1))

        total_loss += loss.item()
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

    return (
        total_loss / len(loader),
        np.array(all_labels),
        np.array(all_probs),
    )


# ── Main Training Function ────────────────────────────────────────────────────

def train(
    data_path: str = None,
    config: dict = None,
    data_dir: str = "data",
):
    """Full training pipeline."""
    if config is None:
        config = DEFAULT_CONFIG.copy()

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["results_dir"],    exist_ok=True)

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info(f"Training device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    logger.info("Loading dataset...")
    df = load_dataset(data_path=data_path, data_dir=data_dir)
    data = prepare_data(df, max_features=30)

    input_dim = data["input_dim"]
    logger.info(f"Input dimension: {input_dim}")

    train_loader, val_loader, test_loader = create_dataloaders(
        data, config["batch_size"], use_sampler=True
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model_config = {
        "input_dim":           input_dim,
        "transformer_dim":     config["transformer_dim"],
        "cnn_dim":             config["cnn_dim"],
        "fusion_dims":         config["fusion_dims"],
        "dropout":             config["dropout"],
        "use_attention_fusion":config["use_attention_fusion"],
        "use_cnn":             config["use_cnn"],
    }
    model = build_model(model_config).to(device)
    logger.info(f"Model:\n{model}")
    logger.info(f"Parameters: {model.get_num_parameters():,}")

    # ── Loss ──────────────────────────────────────────────────────────────
    pos_weight = torch.tensor([data["pos_weight"]], dtype=torch.float32).to(device)
    criterion  = LabelSmoothingBCE(pos_weight=pos_weight, smoothing=config["label_smoothing"])

    # ── Optimizer + Scheduler ─────────────────────────────────────────────
    optimizer = AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    total_steps = config["epochs"] * len(train_loader)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config["learning_rate"],
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_auc  = 0.0
    patience_ctr  = 0
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    print("\n" + "=" * 110)
    print(f"{'Epoch':>7} | {'Train Loss':>10} | {'Val Loss':>8} | {'Accuracy':>8} | "
          f"{'Precision':>9} | {'Recall':>6} | {'F1':>6} | {'AUC':>6}")
    print("=" * 110)

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scheduler,
            device, config["gradient_clip"], config["aux_loss_weight"],
        )

        val_loss, y_val_true, y_val_proba = evaluate(
            model, val_loader, criterion, device
        )

        # Train metrics (on a subset for speed)
        _, y_tr_true, y_tr_proba = evaluate(model, train_loader, criterion, device)
        tr_metrics = compute_metrics(y_tr_true, y_tr_proba)

        val_metrics = compute_metrics(y_val_true, y_val_proba)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(tr_metrics["accuracy"])
        val_accs.append(val_metrics["accuracy"])

        elapsed = time.time() - t0
        print(
            f"{epoch:7d} | {train_loss:10.4f} | {val_loss:8.4f} | "
            f"{val_metrics['accuracy']:8.4f} | {val_metrics['precision']:9.4f} | "
            f"{val_metrics['recall']:6.4f} | {val_metrics['f1']:6.4f} | "
            f"{val_metrics['roc_auc']:6.4f}  [{elapsed:.1f}s]"
        )

        # ── Checkpoint saving ─────────────────────────────────────────
        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            patience_ctr = 0
            torch.save(
                {
                    "epoch":        epoch,
                    "model_state":  model.state_dict(),
                    "optimizer":    optimizer.state_dict(),
                    "val_auc":      best_val_auc,
                    "model_config": model_config,
                    "input_dim":    input_dim,
                },
                os.path.join(config["checkpoint_dir"], "best_model.pt"),
            )
        else:
            patience_ctr += 1

        # ── Early stopping ────────────────────────────────────────────
        if patience_ctr >= config["early_stopping"]:
            logger.info(f"Early stopping at epoch {epoch} (patience={config['early_stopping']})")
            break

    print("=" * 110)
    logger.info(f"Training complete. Best Val AUC: {best_val_auc:.4f}")

    # ── Load best model for final evaluation ─────────────────────────────
    checkpoint = torch.load(
        os.path.join(config["checkpoint_dir"], "best_model.pt"),
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state"])
    logger.info(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")

    # ── Final test evaluation ─────────────────────────────────────────────
    logger.info("\nRunning final test evaluation...")
    _, y_test_true, y_test_proba = evaluate(model, test_loader, criterion, device)

    # Find optimal threshold on validation set
    _, y_val_true, y_val_proba = evaluate(model, val_loader, criterion, device)
    optimal_thresh = find_optimal_threshold(y_val_true, y_val_proba, metric="f1")

    test_metrics = compute_metrics(y_test_true, y_test_proba, threshold=optimal_thresh)
    y_test_pred  = (y_test_proba >= optimal_thresh).astype(int)

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    for k, v in test_metrics.items():
        print(f"  {k:<25}: {v:.4f}")

    print_classification_report(y_test_true, y_test_pred)

    # ── Save plots ────────────────────────────────────────────────────────
    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        save_path=os.path.join(config["results_dir"], "training_curves.png"),
    )
    plot_confusion_matrix(
        y_test_true, y_test_pred,
        save_path=os.path.join(config["results_dir"], "confusion_matrix.png"),
    )
    plot_roc_curve(
        y_test_true, y_test_proba,
        save_path=os.path.join(config["results_dir"], "roc_curve.png"),
    )

    # Save metrics JSON
    save_metrics(test_metrics, path=os.path.join(config["results_dir"], "metrics.json"))

    # Save training history
    history = {
        "train_losses": train_losses,
        "val_losses":   val_losses,
        "train_accs":   train_accs,
        "val_accs":     val_accs,
        "best_val_auc": float(best_val_auc),
        "final_test_metrics": {k: float(v) for k, v in test_metrics.items()},
    }
    with open(os.path.join(config["results_dir"], "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    logger.info("All results saved to results/")
    return model, test_metrics, data


# Patch for evaluate return type annotation
from typing import Tuple


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train HybridExfilDetector for Data Exfiltration Detection"
    )
    parser.add_argument("--data",        type=str,   default=None,  help="Path to CSV dataset")
    parser.add_argument("--data_dir",    type=str,   default="data",help="Data directory (scanned for CSVs)")
    parser.add_argument("--epochs",      type=int,   default=50,    help="Training epochs")
    parser.add_argument("--batch_size",  type=int,   default=256,   help="Batch size")
    parser.add_argument("--lr",          type=float, default=3e-4,  help="Learning rate")
    parser.add_argument("--dropout",     type=float, default=0.15,  help="Dropout rate")
    parser.add_argument("--patience",    type=int,   default=10,    help="Early stopping patience")
    parser.add_argument("--no_cnn",      action="store_true",       help="Use MLP instead of CNN branch")
    parser.add_argument("--no_attn_fusion", action="store_true",    help="Disable cross-attention fusion")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = DEFAULT_CONFIG.copy()
    config.update({
        "epochs":              args.epochs,
        "batch_size":          args.batch_size,
        "learning_rate":       args.lr,
        "dropout":             args.dropout,
        "early_stopping":      args.patience,
        "use_cnn":             not args.no_cnn,
        "use_attention_fusion":not args.no_attn_fusion,
    })

    os.makedirs("results", exist_ok=True)
    train(data_path=args.data, config=config, data_dir=args.data_dir)
