"""Central configuration. Values can be overridden with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = Path(os.getenv("NETSENSE_ARTIFACTS", ROOT / "artifacts"))
KB_DIR = Path(os.getenv("NETSENSE_KB", ROOT / "docs" / "lab_kb"))

RANDOM_SEED = int(os.getenv("NETSENSE_SEED", "42"))

# Numeric features describing one network flow (a conversation between two hosts).
NUMERIC_FEATURES = [
    "duration_s",        # how long the flow lasted
    "src_bytes",         # bytes sent by the client
    "dst_bytes",         # bytes sent back by the server
    "packets",           # total packets in the flow
    "pkt_rate",          # packets per second
    "avg_pkt_size",      # bytes per packet
    "unique_dst_ports",  # distinct ports this source touched in the time window
    "syn_ratio",         # share of packets that were TCP SYN (connection attempts)
    "failed_logins",     # auth failures seen in the window (e.g. SSH)
]
CATEGORICAL_FEATURES = ["protocol"]  # tcp / udp / icmp
LABEL = "label"
NORMAL_LABEL = "normal"
ATTACK_LABELS = ["port_scan", "ddos", "exfiltration", "brute_force"]
