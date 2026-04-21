"""
feature_engineering.py
------------------------
Domain-specific feature engineering for network flow exfiltration detection.
Computes entropy, timing stats, DNS features, and behavioral indicators.

Author: Research Implementation
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
from typing import Optional, List, Dict
import math


# ── Shannon Entropy Calculation ───────────────────────────────────────────────

def byte_entropy(data: bytes) -> float:
    """
    Compute Shannon entropy of a byte sequence.
    H(X) = -Σ p(x) * log2(p(x))

    High entropy (>7.0) suggests encrypted or compressed data (exfiltration indicator).
    Normal text/HTML sits around 4.5-5.5.
    """
    if not data:
        return 0.0
    byte_counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probabilities = byte_counts / len(data)
    # Filter zeros before log
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def string_entropy(s: str) -> float:
    """Shannon entropy of a string (e.g., DNS subdomain)."""
    if not s:
        return 0.0
    chars = np.frombuffer(s.encode("utf-8", errors="replace"), dtype=np.uint8)
    counts = np.bincount(chars, minlength=256)
    probs = counts[counts > 0] / len(chars)
    return float(-np.sum(probs * np.log2(probs)))


def domain_entropy(domain: str) -> float:
    """
    Entropy of the subdomain portion of a DNS name.
    Long, high-entropy subdomains → DNS tunneling indicator.
    """
    parts = domain.split(".")
    if len(parts) <= 2:
        return 0.0
    subdomain = ".".join(parts[:-2])
    return string_entropy(subdomain)


# ── Timing Feature Engineering ────────────────────────────────────────────────

def compute_iat_features(timestamps: np.ndarray) -> Dict[str, float]:
    """
    Compute inter-arrival time (IAT) statistics from packet timestamps.

    Args:
        timestamps: Array of packet timestamps in microseconds
    Returns:
        Dict of IAT features
    """
    if len(timestamps) < 2:
        return {
            "iat_mean": 0, "iat_std": 0, "iat_min": 0, "iat_max": 0,
            "iat_cv": 0, "iat_kurtosis": 0, "iat_skewness": 0,
            "burst_ratio": 0, "timing_regularity": 0,
        }

    ts = np.sort(timestamps)
    iats = np.diff(ts)

    mean_iat = float(np.mean(iats))
    std_iat  = float(np.std(iats))

    # Coefficient of variation (CV) — covert channels have very low CV
    cv = std_iat / (mean_iat + 1e-9)

    # Burstiness: fraction of IATs below 1ms (burst = potential tunnel)
    burst_ratio = float(np.mean(iats < 1000))

    # Timing regularity: inverse of CV (1 = perfectly regular)
    timing_regularity = 1.0 / (1.0 + cv)

    from scipy.stats import kurtosis, skew
    kurt = float(kurtosis(iats)) if len(iats) > 3 else 0.0
    skewness = float(skew(iats)) if len(iats) > 3 else 0.0

    return {
        "iat_mean":         mean_iat,
        "iat_std":          std_iat,
        "iat_min":          float(np.min(iats)),
        "iat_max":          float(np.max(iats)),
        "iat_cv":           cv,
        "iat_kurtosis":     kurt,
        "iat_skewness":     skewness,
        "burst_ratio":      burst_ratio,
        "timing_regularity": timing_regularity,
    }


# ── Packet Size Feature Engineering ──────────────────────────────────────────

def compute_size_features(packet_sizes: np.ndarray) -> Dict[str, float]:
    """
    Statistical features from packet size distribution.

    Exfiltration indicators:
    - MTU-filling packets (large uploads)
    - Very uniform sizes (covert channel)
    - Unusual size distribution
    """
    if len(packet_sizes) == 0:
        return {k: 0 for k in [
            "size_mean", "size_std", "size_min", "size_max",
            "size_cv", "size_entropy", "size_q25", "size_q75",
            "large_pkt_ratio", "small_pkt_ratio", "mtu_ratio",
        ]}

    sizes = np.array(packet_sizes, dtype=float)
    mean_s = float(np.mean(sizes))
    std_s  = float(np.std(sizes))

    # Discretize sizes into bins for entropy
    bins = np.linspace(0, 1500, 32)
    hist, _ = np.histogram(sizes, bins=bins)
    hist = hist[hist > 0]
    size_ent = float(scipy_entropy(hist / hist.sum(), base=2)) if len(hist) > 1 else 0.0

    return {
        "size_mean":        mean_s,
        "size_std":         std_s,
        "size_min":         float(np.min(sizes)),
        "size_max":         float(np.max(sizes)),
        "size_cv":          std_s / (mean_s + 1e-9),
        "size_entropy":     size_ent,
        "size_q25":         float(np.percentile(sizes, 25)),
        "size_q75":         float(np.percentile(sizes, 75)),
        "large_pkt_ratio":  float(np.mean(sizes > 1000)),
        "small_pkt_ratio":  float(np.mean(sizes < 100)),
        "mtu_ratio":        float(np.mean(sizes > 1400)),
    }


# ── DNS Feature Engineering ───────────────────────────────────────────────────

def compute_dns_features(domain: str) -> Dict[str, float]:
    """
    DNS-specific features for detecting DNS tunneling / exfiltration.

    Key indicators:
    - Long subdomains (>50 chars)
    - High entropy subdomains (base64/hex encoded data)
    - High number of labels
    - Numeric subdomain ratio
    - TLD anomalies
    """
    domain = domain.lower().strip().rstrip(".")
    parts  = domain.split(".")

    total_len   = len(domain)
    labels      = len(parts)
    subdomain   = ".".join(parts[:-2]) if labels > 2 else ""
    sub_len     = len(subdomain)
    sub_entropy = string_entropy(subdomain) if subdomain else 0.0

    # Numeric ratio in subdomain (base64/hex has many alphanumeric chars)
    if subdomain:
        alphanum_chars = sum(c.isalnum() for c in subdomain)
        alpha_ratio    = alphanum_chars / max(len(subdomain), 1)
        digit_ratio    = sum(c.isdigit() for c in subdomain) / max(len(subdomain), 1)
    else:
        alpha_ratio = 0.0
        digit_ratio = 0.0

    # Longest label length
    max_label_len = max(len(p) for p in parts) if parts else 0

    # Known suspicious TLDs
    suspicious_tlds = {".xyz", ".info", ".top", ".ru", ".cn", ".tk", ".ml", ".ga"}
    tld = "." + parts[-1] if parts else ""
    suspicious_tld = float(tld in suspicious_tlds)

    return {
        "domain_len":       float(total_len),
        "domain_labels":    float(labels),
        "subdomain_len":    float(sub_len),
        "subdomain_entropy": sub_entropy,
        "alpha_ratio":      alpha_ratio,
        "digit_ratio":      digit_ratio,
        "max_label_len":    float(max_label_len),
        "suspicious_tld":   suspicious_tld,
        # Combined score: high → likely tunnel
        "dns_tunnel_score": (sub_len / 63.0) * (sub_entropy / 8.0) * (labels / 5.0),
    }


# ── Flow-Level Feature Engineering ───────────────────────────────────────────

def compute_flow_features(
    fwd_sizes:  np.ndarray,
    bwd_sizes:  np.ndarray,
    timestamps: np.ndarray,
    protocol:   int = 6,
) -> Dict[str, float]:
    """
    Compute comprehensive flow-level features.

    Args:
        fwd_sizes:  Forward (upload) packet sizes
        bwd_sizes:  Backward (download) packet sizes
        timestamps: Packet timestamps in microseconds
        protocol:   IP protocol number (6=TCP, 17=UDP, 1=ICMP)

    Returns:
        Feature dictionary
    """
    fwd = np.array(fwd_sizes, dtype=float)
    bwd = np.array(bwd_sizes, dtype=float)
    all_pkts = np.concatenate([fwd, bwd])

    flow_duration = float(np.max(timestamps) - np.min(timestamps)) if len(timestamps) > 1 else 0.0

    total_fwd_bytes = float(np.sum(fwd))
    total_bwd_bytes = float(np.sum(bwd))
    total_bytes     = total_fwd_bytes + total_bwd_bytes

    # Upload ratio — key exfiltration indicator
    upload_ratio = total_fwd_bytes / (total_bytes + 1e-9)

    # Bytes per second
    duration_sec = max(flow_duration / 1e6, 1e-6)
    bytes_per_sec = total_bytes / duration_sec
    fwd_bytes_per_sec = total_fwd_bytes / duration_sec

    # Packet rate
    n_packets = len(all_pkts)
    pkt_per_sec = n_packets / duration_sec

    # Size features
    size_feats = compute_size_features(all_pkts)

    # IAT features
    iat_feats = compute_iat_features(timestamps)

    # Protocol one-hot encoding
    proto_tcp  = float(protocol == 6)
    proto_udp  = float(protocol == 17)
    proto_icmp = float(protocol == 1)

    return {
        "flow_duration":     flow_duration,
        "fwd_packets":       float(len(fwd)),
        "bwd_packets":       float(len(bwd)),
        "total_fwd_bytes":   total_fwd_bytes,
        "total_bwd_bytes":   total_bwd_bytes,
        "upload_ratio":      upload_ratio,
        "bytes_per_sec":     bytes_per_sec,
        "fwd_bytes_per_sec": fwd_bytes_per_sec,
        "pkt_per_sec":       pkt_per_sec,
        "proto_tcp":         proto_tcp,
        "proto_udp":         proto_udp,
        "proto_icmp":        proto_icmp,
        **size_feats,
        **iat_feats,
    }


# ── Dataframe-level feature engineering ──────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering to a loaded DataFrame.
    Adds derived features and handles known column transformations.
    """
    df = df.copy()

    # Upload ratio (if fwd/bwd byte columns exist)
    fwd_bytes_col = next((c for c in df.columns if "fwd" in c.lower() and "byte" in c.lower()), None)
    bwd_bytes_col = next((c for c in df.columns if "bwd" in c.lower() and "byte" in c.lower()), None)
    if fwd_bytes_col and bwd_bytes_col:
        total = df[fwd_bytes_col] + df[bwd_bytes_col] + 1e-9
        df["upload_ratio"] = df[fwd_bytes_col] / total

    # Packet symmetry (symmetric flows are suspicious for covert channels)
    fwd_pkt_col = next((c for c in df.columns if "fwd" in c.lower() and "packet" in c.lower()), None)
    bwd_pkt_col = next((c for c in df.columns if "bwd" in c.lower() and "packet" in c.lower()), None)
    if fwd_pkt_col and bwd_pkt_col:
        total_pkts = df[fwd_pkt_col] + df[bwd_pkt_col] + 1e-9
        df["pkt_symmetry"] = 1 - abs(df[fwd_pkt_col] - df[bwd_pkt_col]) / total_pkts

    # Log-transform heavily skewed columns
    skew_cols = [c for c in df.columns
                 if c != "label" and df[c].dtype in [np.float32, np.float64, int]
                 and df[c].skew() > 5]
    for col in skew_cols:
        df[f"log_{col}"] = np.log1p(df[col].clip(lower=0))

    return df
