"""
preprocessing.py
-----------------
Data loading, cleaning, splitting, and scaling utilities.
Supports CICIDS2017, CIC-DNS-Exfiltration, and synthetic fallback datasets.

Author: Research Implementation
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Optional

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Column mappings for known datasets ────────────────────────────────────────

CICIDS2017_LABEL_COL = " Label"
CICIDS2017_EXFIL_CLASSES = [
    "Infiltration",
    "Web Attack – Brute Force",
    "Web Attack – XSS",
    "Web Attack – Sql Injection",
    "PortScan",
    "Bot",
    "FTP-Patator",
    "SSH-Patator",
    "DoS slowloris",
    "DoS Slowhttptest",
    "DoS Hulk",
    "DoS GoldenEye",
    "Heartbleed",
]

DNS_EXFIL_CLASSES = ["DNS-Exfiltration", "dns_exfil", "exfiltration", "attack"]

# Features we want from CICIDS2017 (subset of most informative)
CICIDS_FEATURE_COLS = [
    " Flow Duration",
    " Total Fwd Packets",
    " Total Backward Packets",
    "Total Length of Fwd Packets",
    " Total Length of Bwd Packets",
    " Fwd Packet Length Max",
    " Fwd Packet Length Min",
    " Fwd Packet Length Mean",
    " Fwd Packet Length Std",
    "Bwd Packet Length Max",
    " Bwd Packet Length Min",
    " Bwd Packet Length Mean",
    " Bwd Packet Length Std",
    " Flow Bytes/s",
    " Flow Packets/s",
    " Flow IAT Mean",
    " Flow IAT Std",
    " Flow IAT Max",
    " Flow IAT Min",
    "Fwd IAT Total",
    " Fwd IAT Mean",
    " Fwd IAT Std",
    " Fwd IAT Max",
    " Fwd IAT Min",
    "Bwd IAT Total",
    " Bwd IAT Mean",
    " Bwd IAT Std",
    " Bwd IAT Max",
    " Bwd IAT Min",
    " Fwd PSH Flags",
    " Bwd PSH Flags",
    " Fwd URG Flags",
    " Bwd URG Flags",
    " Fwd Header Length",
    " Bwd Header Length",
    "Fwd Packets/s",
    " Bwd Packets/s",
    " Min Packet Length",
    " Max Packet Length",
    " Packet Length Mean",
    " Packet Length Std",
    " Packet Length Variance",
    " FIN Flag Count",
    " SYN Flag Count",
    " RST Flag Count",
    " PSH Flag Count",
    " ACK Flag Count",
    " URG Flag Count",
    " CWE Flag Count",
    " ECE Flag Count",
    " Down/Up Ratio",
    " Average Packet Size",
    " Avg Fwd Segment Size",
    " Avg Bwd Segment Size",
    " Fwd Header Length.1",
    "Subflow Fwd Packets",
    " Subflow Fwd Bytes",
    " Subflow Bwd Packets",
    " Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    " Init_Win_bytes_backward",
    " act_data_pkt_fwd",
    " min_seg_size_forward",
    "Active Mean",
    " Active Std",
    " Active Max",
    " Active Min",
    "Idle Mean",
    " Idle Std",
    " Idle Max",
    " Idle Min",
]


def generate_synthetic_dataset(
    n_samples: int = 50000,
    n_features: int = 30,
    attack_ratio: float = 0.25,
    random_state: int = 42,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic network flow dataset for testing.
    Incorporates statistical patterns observed in real exfiltration datasets.

    Returns:
        DataFrame with n_features columns + 'label' column (0=benign, 1=attack)
    """
    rng = np.random.RandomState(random_state)
    n_attack = int(n_samples * attack_ratio)
    n_benign = n_samples - n_attack

    feature_names = [
        "flow_duration", "fwd_packets", "bwd_packets",
        "fwd_bytes", "bwd_bytes",
        "fwd_pkt_len_max", "fwd_pkt_len_min", "fwd_pkt_len_mean", "fwd_pkt_len_std",
        "bwd_pkt_len_max", "bwd_pkt_len_min", "bwd_pkt_len_mean", "bwd_pkt_len_std",
        "flow_bytes_per_sec", "flow_pkts_per_sec",
        "flow_iat_mean", "flow_iat_std", "flow_iat_max", "flow_iat_min",
        "fwd_iat_mean", "fwd_iat_std",
        "bwd_iat_mean", "bwd_iat_std",
        "psh_flag_count", "syn_flag_count", "fin_flag_count",
        "entropy_payload", "domain_length",
        "dns_query_count", "bytes_uploaded_ratio",
    ]

    # Pad or truncate to exactly n_features
    while len(feature_names) < n_features:
        feature_names.append(f"feature_{len(feature_names)}")
    feature_names = feature_names[:n_features]

    def make_benign(n):
        """Normal enterprise traffic profile."""
        data = {
            "flow_duration":      rng.exponential(50000, n),
            "fwd_packets":        rng.poisson(20, n).astype(float),
            "bwd_packets":        rng.poisson(18, n).astype(float),
            "fwd_bytes":          rng.lognormal(8, 1.5, n),
            "bwd_bytes":          rng.lognormal(9, 1.5, n),
            "fwd_pkt_len_max":    rng.lognormal(6, 1, n),
            "fwd_pkt_len_min":    rng.uniform(40, 100, n),
            "fwd_pkt_len_mean":   rng.lognormal(5.5, 0.8, n),
            "fwd_pkt_len_std":    rng.lognormal(4, 1, n),
            "bwd_pkt_len_max":    rng.lognormal(7, 1, n),
            "bwd_pkt_len_min":    rng.uniform(40, 100, n),
            "bwd_pkt_len_mean":   rng.lognormal(6, 0.8, n),
            "bwd_pkt_len_std":    rng.lognormal(4, 1, n),
            "flow_bytes_per_sec": rng.lognormal(8, 2, n),
            "flow_pkts_per_sec":  rng.lognormal(3, 1.5, n),
            "flow_iat_mean":      rng.exponential(100000, n),
            "flow_iat_std":       rng.exponential(80000, n),
            "flow_iat_max":       rng.exponential(500000, n),
            "flow_iat_min":       rng.uniform(0, 1000, n),
            "fwd_iat_mean":       rng.exponential(120000, n),
            "fwd_iat_std":        rng.exponential(90000, n),
            "bwd_iat_mean":       rng.exponential(130000, n),
            "bwd_iat_std":        rng.exponential(100000, n),
            "psh_flag_count":     rng.poisson(5, n).astype(float),
            "syn_flag_count":     rng.binomial(1, 0.5, n).astype(float),
            "fin_flag_count":     rng.binomial(1, 0.6, n).astype(float),
            "entropy_payload":    rng.normal(4.5, 0.8, n),
            "domain_length":      rng.normal(12, 5, n),
            "dns_query_count":    rng.poisson(2, n).astype(float),
            "bytes_uploaded_ratio": rng.beta(2, 8, n),  # mostly download
        }
        return pd.DataFrame(data)[feature_names[:30]]

    def make_attack(n):
        """
        Exfiltration traffic profile:
        - High upload ratio (data leaving the network)
        - High entropy (encrypted/compressed payload)
        - Unusual DNS patterns (long domain names, high query count)
        - Bursty small packets (DNS tunnel) or large sustained flows
        """
        # Mix of DNS tunnel, HTTPS exfil, and covert channel patterns
        n_dns     = n // 3
        n_https   = n // 3
        n_covert  = n - n_dns - n_https

        def dns_tunnel(k):
            return {
                "flow_duration":      rng.exponential(200000, k),
                "fwd_packets":        rng.poisson(100, k).astype(float),
                "bwd_packets":        rng.poisson(80, k).astype(float),
                "fwd_bytes":          rng.lognormal(7, 1, k),
                "bwd_bytes":          rng.lognormal(6, 1, k),
                "fwd_pkt_len_max":    rng.uniform(60, 512, k),
                "fwd_pkt_len_min":    rng.uniform(40, 100, k),
                "fwd_pkt_len_mean":   rng.normal(200, 50, k),
                "fwd_pkt_len_std":    rng.normal(80, 20, k),
                "bwd_pkt_len_max":    rng.uniform(60, 512, k),
                "bwd_pkt_len_min":    rng.uniform(40, 80, k),
                "bwd_pkt_len_mean":   rng.normal(150, 40, k),
                "bwd_pkt_len_std":    rng.normal(60, 15, k),
                "flow_bytes_per_sec": rng.lognormal(6, 1, k),
                "flow_pkts_per_sec":  rng.lognormal(5, 1, k),
                "flow_iat_mean":      rng.exponential(5000, k),   # frequent queries
                "flow_iat_std":       rng.exponential(3000, k),
                "flow_iat_max":       rng.exponential(20000, k),
                "flow_iat_min":       rng.uniform(0, 100, k),
                "fwd_iat_mean":       rng.exponential(4000, k),
                "fwd_iat_std":        rng.exponential(2000, k),
                "bwd_iat_mean":       rng.exponential(5000, k),
                "bwd_iat_std":        rng.exponential(3000, k),
                "psh_flag_count":     rng.poisson(20, k).astype(float),
                "syn_flag_count":     rng.binomial(1, 0.9, k).astype(float),
                "fin_flag_count":     rng.binomial(1, 0.8, k).astype(float),
                "entropy_payload":    rng.normal(7.2, 0.4, k),   # HIGH entropy
                "domain_length":      rng.normal(45, 10, k),     # LONG domains
                "dns_query_count":    rng.poisson(80, k).astype(float),  # many queries
                "bytes_uploaded_ratio": rng.beta(8, 2, k),      # HIGH upload
            }

        def https_exfil(k):
            return {
                "flow_duration":      rng.lognormal(12, 1, k),
                "fwd_packets":        rng.poisson(500, k).astype(float),
                "bwd_packets":        rng.poisson(50, k).astype(float),
                "fwd_bytes":          rng.lognormal(14, 1, k),   # LARGE uploads
                "bwd_bytes":          rng.lognormal(8, 1, k),
                "fwd_pkt_len_max":    rng.normal(1400, 100, k),  # MTU-size packets
                "fwd_pkt_len_min":    rng.uniform(40, 200, k),
                "fwd_pkt_len_mean":   rng.normal(1200, 150, k),
                "fwd_pkt_len_std":    rng.normal(200, 50, k),
                "bwd_pkt_len_max":    rng.normal(800, 200, k),
                "bwd_pkt_len_min":    rng.uniform(40, 100, k),
                "bwd_pkt_len_mean":   rng.normal(400, 100, k),
                "bwd_pkt_len_std":    rng.normal(150, 40, k),
                "flow_bytes_per_sec": rng.lognormal(11, 1, k),
                "flow_pkts_per_sec":  rng.lognormal(4, 1, k),
                "flow_iat_mean":      rng.exponential(2000, k),
                "flow_iat_std":       rng.exponential(1000, k),
                "flow_iat_max":       rng.exponential(10000, k),
                "flow_iat_min":       rng.uniform(0, 500, k),
                "fwd_iat_mean":       rng.exponential(1500, k),
                "fwd_iat_std":        rng.exponential(800, k),
                "bwd_iat_mean":       rng.exponential(3000, k),
                "bwd_iat_std":        rng.exponential(2000, k),
                "psh_flag_count":     rng.poisson(50, k).astype(float),
                "syn_flag_count":     rng.binomial(1, 0.95, k).astype(float),
                "fin_flag_count":     rng.binomial(1, 0.85, k).astype(float),
                "entropy_payload":    rng.normal(7.5, 0.3, k),
                "domain_length":      rng.normal(20, 8, k),
                "dns_query_count":    rng.poisson(3, k).astype(float),
                "bytes_uploaded_ratio": rng.beta(9, 1, k),
            }

        def covert_channel(k):
            return {
                "flow_duration":      rng.exponential(1000000, k),
                "fwd_packets":        rng.poisson(10, k).astype(float),
                "bwd_packets":        rng.poisson(10, k).astype(float),
                "fwd_bytes":          rng.normal(400, 50, k),   # suspiciously uniform
                "bwd_bytes":          rng.normal(400, 50, k),
                "fwd_pkt_len_max":    rng.normal(64, 5, k),     # tiny packets
                "fwd_pkt_len_min":    rng.normal(60, 3, k),
                "fwd_pkt_len_mean":   rng.normal(63, 2, k),
                "fwd_pkt_len_std":    rng.normal(2, 0.5, k),    # LOW variance
                "bwd_pkt_len_max":    rng.normal(64, 5, k),
                "bwd_pkt_len_min":    rng.normal(60, 3, k),
                "bwd_pkt_len_mean":   rng.normal(63, 2, k),
                "bwd_pkt_len_std":    rng.normal(2, 0.5, k),
                "flow_bytes_per_sec": rng.lognormal(5, 0.5, k),
                "flow_pkts_per_sec":  rng.lognormal(2, 0.5, k),
                "flow_iat_mean":      rng.normal(60000000, 1000, k),  # fixed timing
                "flow_iat_std":       rng.normal(500, 100, k),         # LOW variance
                "flow_iat_max":       rng.normal(61000000, 1000, k),
                "flow_iat_min":       rng.normal(59000000, 1000, k),
                "fwd_iat_mean":       rng.normal(60000000, 1000, k),
                "fwd_iat_std":        rng.normal(400, 80, k),
                "bwd_iat_mean":       rng.normal(60000000, 1000, k),
                "bwd_iat_std":        rng.normal(400, 80, k),
                "psh_flag_count":     rng.poisson(2, k).astype(float),
                "syn_flag_count":     rng.binomial(1, 0.3, k).astype(float),
                "fin_flag_count":     rng.binomial(1, 0.3, k).astype(float),
                "entropy_payload":    rng.normal(6.8, 0.2, k),
                "domain_length":      rng.normal(15, 3, k),
                "dns_query_count":    rng.poisson(1, k).astype(float),
                "bytes_uploaded_ratio": rng.normal(0.5, 0.02, k),  # 50/50 symmetric
            }

        dfs = [
            pd.DataFrame(dns_tunnel(n_dns))[feature_names[:30]],
            pd.DataFrame(https_exfil(n_https))[feature_names[:30]],
            pd.DataFrame(covert_channel(n_covert))[feature_names[:30]],
        ]
        return pd.concat(dfs, ignore_index=True)

    benign_df = make_benign(n_benign)
    benign_df["label"] = 0

    attack_df = make_attack(n_attack)
    attack_df["label"] = 1

    df = pd.concat([benign_df, attack_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Clip negative values for count/size features
    non_neg_cols = [c for c in df.columns if c != "label" and c != "entropy_payload"]
    df[non_neg_cols] = df[non_neg_cols].clip(lower=0)

    # Clip entropy to [0, 8]
    if "entropy_payload" in df.columns:
        df["entropy_payload"] = df["entropy_payload"].clip(0, 8)

    if save_path:
        df.to_csv(save_path, index=False)
        logger.info(f"Synthetic dataset saved to {save_path}")

    logger.info(
        f"Generated synthetic dataset: {n_samples:,} samples "
        f"({n_benign:,} benign / {n_attack:,} attack)"
    )
    return df


def load_dataset(
    data_path: Optional[str] = None,
    data_dir: str = "data",
    synthetic_samples: int = 50000,
) -> pd.DataFrame:
    """
    Load dataset from file or generate synthetic fallback.

    Supports:
    - CICIDS2017 CSV files
    - CIC-DNS-Exfiltration CSV
    - Any CSV with a 'Label' or 'label' column
    - Auto-generates synthetic data if no file found

    Returns:
        DataFrame with feature columns + 'label' column (0/1)
    """
    # ── Try loading from explicit path ────────────────────────────────────
    if data_path and os.path.exists(data_path):
        logger.info(f"Loading dataset from: {data_path}")
        df = pd.read_csv(data_path, low_memory=False)
        return _process_loaded_df(df)

    # ── Scan data directory for CSV files ─────────────────────────────────
    data_dir_path = Path(data_dir)
    if data_dir_path.exists():
        csv_files = list(data_dir_path.glob("*.csv"))
        if csv_files:
            logger.info(f"Found {len(csv_files)} CSV files in {data_dir}/")
            dfs = []
            for f in csv_files:
                try:
                    logger.info(f"  Loading: {f.name}")
                    df_tmp = pd.read_csv(f, low_memory=False)
                    dfs.append(df_tmp)
                except Exception as e:
                    logger.warning(f"  Failed to load {f.name}: {e}")
            if dfs:
                df = pd.concat(dfs, ignore_index=True)
                return _process_loaded_df(df)

    # ── Synthetic fallback ────────────────────────────────────────────────
    logger.warning("No dataset found. Generating synthetic data...")
    os.makedirs(data_dir, exist_ok=True)
    syn_path = os.path.join(data_dir, "synthetic_exfil_dataset.csv")
    return generate_synthetic_dataset(n_samples=synthetic_samples, save_path=syn_path)


def _process_loaded_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize loaded DataFrame:
    - Detect and binarize label column
    - Select numeric feature columns
    - Handle infinite/NaN values
    """
    df.columns = df.columns.str.strip()

    # Find label column
    label_col = None
    for candidate in ["Label", "label", "Class", "class", "Attack", "attack"]:
        if candidate in df.columns:
            label_col = candidate
            break

    if label_col is None:
        raise ValueError("Could not find label column. Expected: Label, label, Class, Attack")

    # Binarize labels
    raw_labels = df[label_col].astype(str).str.strip()
    benign_mask = raw_labels.str.upper().isin(["BENIGN", "NORMAL", "0", "LEGITIMATE"])
    df["label"] = (~benign_mask).astype(int)

    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")

    # Select numeric features only
    feature_cols = [c for c in df.columns if c not in [label_col, "label"]]
    df_features = df[feature_cols].select_dtypes(include=[np.number])

    df = pd.concat([df_features, df["label"]], axis=1)

    # Clean infinities and NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(thresh=int(0.7 * len(df.columns)), inplace=True)  # drop if >30% NaN
    df.fillna(df.median(numeric_only=True), inplace=True)

    logger.info(f"Processed dataset: {df.shape[0]:,} rows × {df.shape[1]-1} features")
    return df


def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    scaler_path: str = "models/scaler.pkl",
    max_features: int = 30,
) -> Dict:
    """
    Full data preparation pipeline:
    1. Feature selection (variance threshold + correlation filtering)
    2. Train/val/test split
    3. StandardScaler normalization
    4. Class weight computation

    Returns dict with keys:
        X_train, X_val, X_test, y_train, y_val, y_test,
        feature_names, class_weights, scaler
    """
    # Separate features and labels
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(np.float32)

    # ── Feature selection: remove low-variance features ───────────────────
    from sklearn.feature_selection import VarianceThreshold
    selector = VarianceThreshold(threshold=0.01)
    X = selector.fit_transform(X)
    selected_cols = [feature_cols[i] for i in selector.get_support(indices=True)]
    logger.info(f"After variance filter: {X.shape[1]} features")

    # ── Cap features at max_features using mutual information ─────────────
    if X.shape[1] > max_features:
        from sklearn.feature_selection import mutual_info_classif
        mi_scores = mutual_info_classif(X[:10000], y[:10000], random_state=random_state)
        top_idx = np.argsort(mi_scores)[::-1][:max_features]
        top_idx = np.sort(top_idx)
        X = X[:, top_idx]
        selected_cols = [selected_cols[i] for i in top_idx]
        logger.info(f"After MI selection: {X.shape[1]} features")

    feature_names = selected_cols

    # ── Train/val/test split ──────────────────────────────────────────────
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=random_state
    )

    logger.info(
        f"Split: train={len(y_train):,} | val={len(y_val):,} | test={len(y_test):,}"
    )

    # ── StandardScaler ────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    # Clip extreme outliers post-scaling
    X_train = np.clip(X_train, -10, 10)
    X_val   = np.clip(X_val, -10, 10)
    X_test  = np.clip(X_test, -10, 10)

    # Save scaler for inference
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")

    # ── Class weights for imbalanced data ─────────────────────────────────
    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes.astype(int), cw))
    pos_weight = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)
    logger.info(f"Class weights: {class_weights} | pos_weight: {pos_weight:.3f}")

    return {
        "X_train": X_train,
        "X_val":   X_val,
        "X_test":  X_test,
        "y_train": y_train,
        "y_val":   y_val,
        "y_test":  y_test,
        "feature_names": feature_names,
        "class_weights": class_weights,
        "pos_weight": pos_weight,
        "scaler": scaler,
        "input_dim": X_train.shape[1],
    }
