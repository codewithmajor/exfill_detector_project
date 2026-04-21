"""
realtime_detector.py
---------------------
Real-time data exfiltration detection engine.
Reads network flows (from live capture or file) and runs model inference.

Usage:
    python realtime_detector.py                     # Simulated demo mode
    python realtime_detector.py --interface eth0    # Live capture (needs root)
    python realtime_detector.py --pcap capture.pcap # From PCAP file
    python realtime_detector.py --csv flows.csv     # From extracted CSV
"""

import os
import sys
import time
import threading
import queue
import argparse
import logging
import numpy as np
import torch
import joblib
from datetime import datetime
from collections import deque, defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hybrid_model import build_model
from utils.feature_engineering import compute_flow_features, compute_dns_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── ANSI color codes for terminal output ──────────────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


class FlowState:
    """Tracks state for a single bi-directional network flow."""

    def __init__(self, src_ip: str, dst_ip: str, protocol: int):
        self.src_ip   = src_ip
        self.dst_ip   = dst_ip
        self.protocol = protocol
        self.fwd_sizes:  List[float] = []
        self.bwd_sizes:  List[float] = []
        self.timestamps: List[float] = []
        self.start_time  = time.time()
        self.packet_count = 0
        self.last_seen    = time.time()
        self.dns_queries: List[str] = []
        self.is_dns = (protocol == 17)

    def add_packet(self, size: float, direction: str, timestamp: float,
                   dns_domain: str = None):
        if direction == "fwd":
            self.fwd_sizes.append(size)
        else:
            self.bwd_sizes.append(size)
        self.timestamps.append(timestamp)
        self.packet_count += 1
        self.last_seen = time.time()
        if dns_domain:
            self.dns_queries.append(dns_domain)

    def is_mature(self, min_packets: int = 5) -> bool:
        return self.packet_count >= min_packets

    def to_feature_vector(self, expected_dim: int = 30) -> Optional[np.ndarray]:
        if not self.timestamps:
            return None

        ts_arr  = np.array(self.timestamps)
        flow_feats = compute_flow_features(
            fwd_sizes=np.array(self.fwd_sizes),
            bwd_sizes=np.array(self.bwd_sizes),
            timestamps=ts_arr,
            protocol=self.protocol,
        )

        feat_vals = list(flow_feats.values())

        # Add DNS features if applicable
        if self.dns_queries:
            longest = max(self.dns_queries, key=len)
            dns_feats = compute_dns_features(longest)
            feat_vals += list(dns_feats.values())[:5]  # take top 5

        # Pad or truncate to expected_dim
        feat_vals = feat_vals[:expected_dim]
        while len(feat_vals) < expected_dim:
            feat_vals.append(0.0)

        return np.array(feat_vals, dtype=np.float32)


class RealtimeDetector:
    """
    Real-time inference engine.

    Maintains a flow table, extracts features per flow, and runs the
    hybrid model to detect exfiltration with configurable thresholds.
    """

    def __init__(
        self,
        checkpoint_path: str = "models/checkpoints/best_model.pt",
        scaler_path:      str = "models/scaler.pkl",
        threshold:        float = 0.5,
        alert_threshold:  float = 0.8,   # High-confidence alert
        min_packets:      int = 5,
        flow_timeout:     float = 60.0,   # seconds
    ):
        self.threshold       = threshold
        self.alert_threshold = alert_threshold
        self.min_packets     = min_packets
        self.flow_timeout    = flow_timeout

        # Load device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps"  if torch.backends.mps.is_available() else "cpu"
        )

        # Load model
        self.model, self.input_dim = self._load_model(checkpoint_path)

        # Load scaler
        self.scaler = None
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            logger.info(f"Scaler loaded from {scaler_path}")
        else:
            logger.warning(f"No scaler found at {scaler_path}. Features unscaled.")

        # Flow table: key = (src_ip, dst_ip, protocol)
        self.flow_table: Dict[tuple, FlowState] = {}
        self.flow_lock = threading.Lock()

        # Alert history
        self.alerts: List[dict] = []
        self.alert_lock = threading.Lock()

        # Stats
        self.total_flows   = 0
        self.total_alerts  = 0
        self.start_time    = time.time()

        logger.info(f"RealtimeDetector ready | device={self.device} | threshold={threshold}")

    def _load_model(self, checkpoint_path: str) -> Tuple:
        """Load model from checkpoint or create new one if not found."""
        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            model_config = ckpt.get("model_config", {})
            model_config["dropout"] = 0.0
            input_dim = ckpt.get("input_dim", 30)
            if "input_dim" not in model_config:
                model_config["input_dim"] = input_dim

            model = build_model(model_config).to(self.device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            logger.info(f"Model loaded: {checkpoint_path} (input_dim={input_dim})")
        else:
            logger.warning(f"No checkpoint at {checkpoint_path}. Using untrained model.")
            input_dim = 30
            model = build_model({"input_dim": input_dim, "dropout": 0.0}).to(self.device)
            model.eval()

        return model, input_dim

    def preprocess_features(self, feat_vec: np.ndarray) -> torch.Tensor:
        """Scale and convert feature vector to tensor."""
        feat_vec = feat_vec.reshape(1, -1)
        if self.scaler:
            feat_vec = self.scaler.transform(feat_vec)
        feat_vec = np.clip(feat_vec, -10, 10)
        return torch.tensor(feat_vec, dtype=torch.float32).to(self.device)

    @torch.no_grad()
    def predict_flow(self, flow: FlowState) -> Optional[float]:
        """Run model on a single flow. Returns confidence score or None."""
        feat_vec = flow.to_feature_vector(expected_dim=self.input_dim)
        if feat_vec is None:
            return None

        X = self.preprocess_features(feat_vec)
        logit = self.model(X)
        prob  = torch.sigmoid(logit).item()
        return prob

    def process_flow(self, flow_key: tuple, flow: FlowState):
        """Process a mature flow and emit alert if needed."""
        score = self.predict_flow(flow)
        if score is None:
            return

        self.total_flows += 1
        is_attack = score >= self.threshold

        if is_attack:
            self._emit_alert(flow, score)

    def _emit_alert(self, flow: FlowState, score: float):
        """Print and log a detection alert."""
        self.total_alerts += 1
        severity = "HIGH" if score >= self.alert_threshold else "MEDIUM"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        alert = {
            "timestamp":   ts,
            "src_ip":      flow.src_ip,
            "dst_ip":      flow.dst_ip,
            "protocol":    flow.protocol,
            "score":       score,
            "severity":    severity,
            "packets":     flow.packet_count,
            "fwd_bytes":   sum(flow.fwd_sizes),
            "bwd_bytes":   sum(flow.bwd_sizes),
            "dns_queries": flow.dns_queries[:3],
        }

        with self.alert_lock:
            self.alerts.append(alert)

        color = RED if severity == "HIGH" else YELLOW
        print(f"\n{color}{'═'*65}")
        print(f"  {BOLD}⚠  DATA EXFILTRATION ALERT  [{severity}]{RESET}{color}")
        print(f"{'═'*65}{RESET}")
        print(f"  {BOLD}Timestamp    :{RESET} {ts}")
        print(f"  {BOLD}Source IP    :{RESET} {flow.src_ip}")
        print(f"  {BOLD}Destination  :{RESET} {flow.dst_ip}")
        print(f"  {BOLD}Protocol     :{RESET} {'TCP' if flow.protocol==6 else 'UDP' if flow.protocol==17 else str(flow.protocol)}")
        print(f"  {BOLD}Confidence   :{RESET} {score*100:.1f}%  {'█'*int(score*20)}")
        print(f"  {BOLD}Packets      :{RESET} {flow.packet_count}")
        print(f"  {BOLD}Bytes Up/Down:{RESET} {sum(flow.fwd_sizes)/1024:.1f} KB / {sum(flow.bwd_sizes)/1024:.1f} KB")
        if flow.dns_queries:
            print(f"  {BOLD}DNS Domains  :{RESET} {', '.join(flow.dns_queries[:3])}")
        print(f"{color}{'═'*65}{RESET}\n")

    def ingest_packet(
        self,
        src_ip:     str,
        dst_ip:     str,
        protocol:   int,
        size:       float,
        direction:  str,
        timestamp:  float = None,
        dns_domain: str = None,
    ):
        """Ingest a single packet into the flow table."""
        if timestamp is None:
            timestamp = time.time() * 1e6  # microseconds

        key = (src_ip, dst_ip, protocol)

        with self.flow_lock:
            if key not in self.flow_table:
                self.flow_table[key] = FlowState(src_ip, dst_ip, protocol)

            flow = self.flow_table[key]
            flow.add_packet(size, direction, timestamp, dns_domain)

            # Process mature flows
            if flow.is_mature(self.min_packets) and (flow.packet_count % 10 == 0):
                self.process_flow(key, flow)

    def flush_expired_flows(self):
        """Remove flows that haven't been seen recently."""
        now = time.time()
        with self.flow_lock:
            expired = [
                k for k, v in self.flow_table.items()
                if (now - v.last_seen) > self.flow_timeout
            ]
            for k in expired:
                flow = self.flow_table.pop(k)
                # Final check before expiry
                if flow.is_mature(self.min_packets):
                    self.process_flow(k, flow)

    def print_stats(self):
        """Print running statistics."""
        elapsed = time.time() - self.start_time
        rate = self.total_flows / max(elapsed, 1)
        print(
            f"\r{BLUE}[Stats]{RESET} "
            f"Flows: {self.total_flows:,} | "
            f"Alerts: {RED}{self.total_alerts}{RESET} | "
            f"Active: {len(self.flow_table):,} | "
            f"Rate: {rate:.1f}/s | "
            f"Uptime: {elapsed:.0f}s",
            end="",
            flush=True,
        )

    def get_recent_alerts(self, n: int = 20) -> List[dict]:
        with self.alert_lock:
            return self.alerts[-n:]


# ── Simulation Mode ───────────────────────────────────────────────────────────

def run_simulation(detector: RealtimeDetector, n_packets: int = 1000):
    """
    Simulate network traffic with embedded exfiltration events.
    Useful for testing without live network access.
    """
    print(f"\n{BLUE}{'='*65}")
    print("  SIMULATION MODE — Hybrid Transformer-CNN Exfiltration Detector")
    print(f"{'='*65}{RESET}\n")
    print(f"Injecting {n_packets:,} synthetic packets...\n")

    rng = np.random.RandomState(42)
    t0  = time.time() * 1e6  # base timestamp in microseconds

    # Define traffic scenarios
    scenarios = [
        # (src_ip, dst_ip, proto, description, exfil)
        ("192.168.1.10", "8.8.8.8",       17, "DNS normal",           False),
        ("192.168.1.11", "10.0.0.50",       6, "Internal HTTP",        False),
        ("192.168.1.100","185.220.101.1",  17, "DNS Tunnel (exfil)",   True),
        ("192.168.1.50", "45.142.212.100",  6, "HTTPS Upload (exfil)", True),
        ("192.168.1.20", "172.16.0.1",      6, "SMB normal",           False),
        ("192.168.1.75", "203.0.113.5",    17, "Covert Channel (exfil)",True),
    ]

    for i in range(n_packets):
        # Pick a scenario
        src, dst, proto, desc, is_exfil = scenarios[i % len(scenarios)]

        # Simulate packet characteristics
        if is_exfil:
            # Exfiltration: larger upward packets, higher frequency
            size       = rng.choice([1400, 1200, 64, 60, 512], p=[0.4, 0.3, 0.1, 0.1, 0.1])
            direction  = "fwd" if rng.random() < 0.8 else "bwd"
            iat        = rng.exponential(500)  # Very frequent
            dns_domain = (
                f"{''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz0123456789'), 40))}"
                f".exfil-c2.xyz"
                if proto == 17 else None
            )
        else:
            size       = rng.lognormal(7, 1)
            direction  = "fwd" if rng.random() < 0.5 else "bwd"
            iat        = rng.exponential(50000)
            dns_domain = rng.choice(["google.com", "microsoft.com", "github.com"]) \
                         if proto == 17 else None

        timestamp = t0 + i * iat
        detector.ingest_packet(
            src_ip=src, dst_ip=dst, protocol=proto,
            size=float(size), direction=direction,
            timestamp=timestamp, dns_domain=dns_domain,
        )

        # Print stats periodically
        if i % 100 == 0:
            detector.print_stats()

        time.sleep(0.001)  # Throttle to ~1000 pps

    # Flush remaining flows
    detector.flush_expired_flows()
    detector.print_stats()

    print(f"\n\n{GREEN}Simulation complete.{RESET}")
    print(f"  Total flows processed : {detector.total_flows:,}")
    print(f"  Total alerts generated: {detector.total_alerts:,}")


# ── CSV-based detection mode ──────────────────────────────────────────────────

def run_from_csv(
    detector: RealtimeDetector,
    csv_path:   str,
    delay:      float = 0.0,
):
    """Run detection on pre-computed flow features from a CSV file."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} flows from {csv_path}")

    feature_cols = [c for c in df.columns if c.lower() not in ["label", "class", "attack"]]

    for i, row in df.iterrows():
        feat_vec = row[feature_cols].values.astype(np.float32)

        # Adjust to expected_dim
        if len(feat_vec) < detector.input_dim:
            feat_vec = np.pad(feat_vec, (0, detector.input_dim - len(feat_vec)))
        else:
            feat_vec = feat_vec[:detector.input_dim]

        X = detector.preprocess_features(feat_vec)
        logit = detector.model(X)
        score = torch.sigmoid(logit).item()

        if score >= detector.threshold:
            # Create minimal flow state for alert
            flow = FlowState(
                src_ip=str(row.get("src_ip", f"192.168.1.{i%254+1}")),
                dst_ip=str(row.get("dst_ip", f"10.0.0.{i%254+1}")),
                protocol=int(row.get("protocol", 6)),
            )
            flow.packet_count = int(row.get("fwd_packets", 10) + row.get("bwd_packets", 5))
            detector._emit_alert(flow, score)

        if i % 100 == 0:
            print(f"\rProcessed {i:,}/{len(df):,} flows...", end="", flush=True)

        if delay > 0:
            time.sleep(delay)

    print(f"\nDone. Alerts: {detector.total_alerts:,}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Exfiltration Detector")
    parser.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    parser.add_argument("--scaler",     default="models/scaler.pkl")
    parser.add_argument("--threshold",  type=float, default=0.5)
    parser.add_argument("--csv",        type=str,   default=None, help="CSV flow file")
    parser.add_argument("--simulate",   action="store_true", help="Run simulation mode")
    parser.add_argument("--packets",    type=int, default=1000)
    args = parser.parse_args()

    detector = RealtimeDetector(
        checkpoint_path=args.checkpoint,
        scaler_path=args.scaler,
        threshold=args.threshold,
    )

    if args.csv:
        run_from_csv(detector, args.csv)
    else:
        run_simulation(detector, n_packets=args.packets)
