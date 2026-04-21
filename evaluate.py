"""
evaluate.py
------------
Standalone evaluation script. Loads a trained checkpoint and runs full
evaluation on test data, generating all metrics and plots.

Usage:
    python evaluate.py                            # Uses synthetic data
    python evaluate.py --data data/test.csv       # Real dataset
    python evaluate.py --checkpoint models/checkpoints/best_model.pt
"""

import os
import sys
import argparse
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hybrid_model import build_model
from utils.preprocessing import load_dataset, prepare_data
from utils.metrics import (
    compute_metrics, plot_confusion_matrix, plot_roc_curve,
    save_metrics, print_classification_report, find_optimal_threshold,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device):
    """Load model architecture and weights from checkpoint."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", {
        "input_dim":           checkpoint.get("input_dim", 30),
        "transformer_dim":     64,
        "cnn_dim":             64,
        "fusion_dims":         [256, 128, 64],
        "dropout":             0.0,    # No dropout during eval
        "use_attention_fusion":True,
        "use_cnn":             True,
    })
    model_config["dropout"] = 0.0  # Disable dropout at inference

    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    epoch   = checkpoint.get("epoch", "?")
    val_auc = checkpoint.get("val_auc", "?")
    logger.info(f"Loaded checkpoint: epoch={epoch}, val_auc={val_auc}")

    return model, checkpoint


@torch.no_grad()
def predict(model, X: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    """Run batched inference. Returns probability array."""
    model.eval()
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []
    for (X_batch,) in loader:
        logits = model(X_batch.to(device))
        probs  = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
        all_probs.extend(probs)

    return np.array(all_probs)


def evaluate_model(
    checkpoint_path: str = "models/checkpoints/best_model.pt",
    data_path: str = None,
    results_dir: str = "results",
    threshold: float = None,  # None → auto-optimize on val set
):
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    logger.info(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device)

    # ── Load data ─────────────────────────────────────────────────────────
    df   = load_dataset(data_path=data_path)
    data = prepare_data(df, max_features=30)

    # ── Validate input_dim matches model ──────────────────────────────────
    expected_dim = checkpoint.get("input_dim", data["input_dim"])
    if data["input_dim"] != expected_dim:
        logger.warning(
            f"Input dim mismatch: model expects {expected_dim}, data has {data['input_dim']}. "
            "Padding/truncating features..."
        )
        X_test = _adjust_dims(data["X_test"], expected_dim)
        X_val  = _adjust_dims(data["X_val"],  expected_dim)
    else:
        X_test = data["X_test"]
        X_val  = data["X_val"]

    # ── Predict ───────────────────────────────────────────────────────────
    logger.info("Running inference on validation set (threshold tuning)...")
    y_val_proba = predict(model, X_val, device)

    logger.info("Running inference on test set...")
    y_test_proba = predict(model, X_test, device)

    y_val_true  = data["y_val"]
    y_test_true = data["y_test"]

    # ── Find optimal threshold ────────────────────────────────────────────
    if threshold is None:
        threshold = find_optimal_threshold(y_val_true, y_val_proba, metric="f1")

    y_test_pred = (y_test_proba >= threshold).astype(int)

    # ── Compute metrics ───────────────────────────────────────────────────
    metrics = compute_metrics(y_test_true, y_test_proba, threshold=threshold)

    print("\n" + "═" * 65)
    print("  HYBRID TRANSFORMER-CNN EXFILTRATION DETECTOR — TEST RESULTS")
    print("═" * 65)
    for name, val in metrics.items():
        print(f"  {name:<30} : {val:.4f}")
    print("═" * 65)

    print_classification_report(y_test_true, y_test_pred)

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_confusion_matrix(
        y_test_true, y_test_pred,
        save_path=os.path.join(results_dir, "eval_confusion_matrix.png"),
    )
    plot_roc_curve(
        y_test_true, y_test_proba,
        save_path=os.path.join(results_dir, "eval_roc_curve.png"),
    )
    save_metrics(metrics, path=os.path.join(results_dir, "eval_metrics.json"))

    logger.info(f"Evaluation complete. Plots saved to {results_dir}/")
    return metrics


def _adjust_dims(X: np.ndarray, target_dim: int) -> np.ndarray:
    """Pad (with zeros) or truncate feature matrix to target_dim."""
    current = X.shape[1]
    if current < target_dim:
        padding = np.zeros((X.shape[0], target_dim - current), dtype=X.dtype)
        return np.hstack([X, padding])
    return X[:, :target_dim]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained HybridExfilDetector")
    parser.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    parser.add_argument("--data",       default=None, help="Path to test CSV")
    parser.add_argument("--results",    default="results")
    parser.add_argument("--threshold",  type=float, default=None,
                        help="Decision threshold (default: auto from val set)")
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        results_dir=args.results,
        threshold=args.threshold,
    )
