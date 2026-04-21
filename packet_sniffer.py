"""
packet_sniffer.py
------------------
Live packet capture using Scapy. Bridges raw packet capture to the
RealtimeDetector flow engine. Requires root/admin privileges.

Usage (requires root):
    sudo python packet_sniffer.py --interface eth0
    sudo python packet_sniffer.py --interface eth0 --bpf "port 53 or port 443"
    python packet_sniffer.py --pcap captures/network.pcap   # No root needed

Dependencies:
    pip install scapy
"""

import os
import sys
import time
import argparse
import logging
import threading
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realtime_detector import RealtimeDetector

logger = logging.getLogger(__name__)


def _try_import_scapy():
    """Attempt to import Scapy — may fail without install."""
    try:
        from scapy.all import sniff, rdpcap, IP, TCP, UDP, ICMP, DNS, DNSQR
        return sniff, rdpcap, IP, TCP, UDP, ICMP, DNS, DNSQR
    except ImportError:
        logger.error("Scapy not installed. Run: pip install scapy")
        return None


class PacketSniffer:
    """
    Captures packets from a live interface or PCAP file and feeds
    them into a RealtimeDetector instance.
    """

    def __init__(
        self,
        detector: RealtimeDetector,
        interface:  str = None,
        bpf_filter: str = "ip",
        pcap_file:  str = None,
        stats_interval: float = 5.0,
    ):
        self.detector       = detector
        self.interface      = interface
        self.bpf_filter     = bpf_filter
        self.pcap_file      = pcap_file
        self.stats_interval = stats_interval

        self._packet_count = 0
        self._stop_event   = threading.Event()

        scapy_imports = _try_import_scapy()
        if scapy_imports is None:
            raise ImportError("Scapy required for live capture.")
        self.sniff, self.rdpcap, self.IP, self.TCP, self.UDP, self.ICMP, self.DNS, self.DNSQR = \
            scapy_imports

    def _process_packet(self, pkt):
        """Extract features from a raw packet and feed to detector."""
        try:
            if not pkt.haslayer(self.IP):
                return

            ip_layer  = pkt[self.IP]
            src_ip    = ip_layer.src
            dst_ip    = ip_layer.dst
            proto     = ip_layer.proto
            pkt_len   = len(pkt)
            timestamp = float(pkt.time) * 1e6  # microseconds

            dns_domain = None

            # Extract DNS domain if applicable
            if pkt.haslayer(self.DNS) and pkt.haslayer(self.DNSQR):
                try:
                    dns_domain = pkt[self.DNSQR].qname.decode("utf-8", errors="replace").rstrip(".")
                except Exception:
                    pass

            # Determine direction: src→dst = fwd
            # A real IDS would use interface IP; we approximate
            direction = "fwd"

            self.detector.ingest_packet(
                src_ip=src_ip,
                dst_ip=dst_ip,
                protocol=proto,
                size=float(pkt_len),
                direction=direction,
                timestamp=timestamp,
                dns_domain=dns_domain,
            )

            self._packet_count += 1

            # Flush expired flows periodically
            if self._packet_count % 500 == 0:
                self.detector.flush_expired_flows()

        except Exception as e:
            logger.debug(f"Packet processing error: {e}")

    def _stats_printer(self):
        """Background thread to print periodic statistics."""
        while not self._stop_event.is_set():
            time.sleep(self.stats_interval)
            self.detector.print_stats()

    def start_capture(self, packet_count: int = 0, timeout: int = None):
        """
        Start packet capture.

        Args:
            packet_count: Stop after N packets (0 = unlimited)
            timeout     : Stop after N seconds  (None = unlimited)
        """
        stats_thread = threading.Thread(target=self._stats_printer, daemon=True)
        stats_thread.start()

        if self.pcap_file:
            # Offline PCAP mode
            logger.info(f"Reading PCAP: {self.pcap_file}")
            packets = self.rdpcap(self.pcap_file)
            logger.info(f"Loaded {len(packets):,} packets")
            for pkt in packets:
                self._process_packet(pkt)
            self.detector.flush_expired_flows()

        else:
            # Live capture
            if not self.interface:
                raise ValueError("Specify --interface for live capture (e.g., eth0, wlan0)")

            logger.info(
                f"Starting live capture on {self.interface} "
                f"| filter='{self.bpf_filter}'"
                f"{f' | timeout={timeout}s' if timeout else ''}"
            )

            try:
                self.sniff(
                    iface=self.interface,
                    filter=self.bpf_filter,
                    prn=self._process_packet,
                    count=packet_count or 0,
                    timeout=timeout,
                    store=False,
                )
            except PermissionError:
                logger.error(
                    "Permission denied. Run with sudo: sudo python packet_sniffer.py ..."
                )

        self._stop_event.set()
        logger.info(
            f"Capture complete. "
            f"Packets: {self._packet_count:,} | Alerts: {self.detector.total_alerts:,}"
        )

        # Print final alert summary
        recent = self.detector.get_recent_alerts(10)
        if recent:
            print("\n\n=== ALERT SUMMARY (last 10) ===")
            for a in recent:
                print(
                    f"  [{a['severity']:6}] {a['timestamp']} | "
                    f"{a['src_ip']:15} → {a['dst_ip']:15} | "
                    f"Score: {a['score']:.3f}"
                )


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Packet Sniffer → Exfiltration Detector")
    parser.add_argument("--interface",  "-i", type=str, default=None,
                        help="Network interface (e.g., eth0, wlan0)")
    parser.add_argument("--pcap",       "-p", type=str, default=None,
                        help="Path to PCAP file for offline analysis")
    parser.add_argument("--bpf",        "-f", type=str, default="ip",
                        help="BPF filter string (default: 'ip')")
    parser.add_argument("--checkpoint",       type=str, default="models/checkpoints/best_model.pt")
    parser.add_argument("--scaler",           type=str, default="models/scaler.pkl")
    parser.add_argument("--threshold",        type=float, default=0.5)
    parser.add_argument("--count",      "-c", type=int, default=0,
                        help="Stop after N packets (0=unlimited)")
    parser.add_argument("--timeout",    "-t", type=int, default=None,
                        help="Capture timeout in seconds")
    args = parser.parse_args()

    detector = RealtimeDetector(
        checkpoint_path=args.checkpoint,
        scaler_path=args.scaler,
        threshold=args.threshold,
    )

    sniffer = PacketSniffer(
        detector=detector,
        interface=args.interface,
        bpf_filter=args.bpf,
        pcap_file=args.pcap,
    )

    sniffer.start_capture(packet_count=args.count, timeout=args.timeout)
