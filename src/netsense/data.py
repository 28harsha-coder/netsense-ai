"""Data loading.

Two sources are supported:
1. A synthetic generator (default) so the project runs anywhere with no download.
2. A real flow CSV (e.g. exported from NetFlow / Zeek / CICFlowMeter) via `load_csv`.

The synthetic traffic is modelled on patterns a network engineer sees in practice:
- normal:        web/DNS/SSH traffic with moderate sizes and rates
- port_scan:     one source hits many ports with tiny SYN-only packets
- ddos:          huge packet rate, small packets, mostly SYN or UDP
- exfiltration:  long flows with very large *outbound* byte counts
- brute_force:   many short SSH flows with repeated failed logins
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, LABEL, NUMERIC_FEATURES, RANDOM_SEED


def _normal(rng: np.random.Generator, n: int) -> pd.DataFrame:
    duration = rng.lognormal(0.5, 1.0, n)
    packets = rng.integers(5, 400, n)
    src_bytes = rng.lognormal(7.5, 1.0, n)
    dst_bytes = rng.lognormal(9.0, 1.2, n)  # servers usually send more than they receive
    return pd.DataFrame({
        "duration_s": duration,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "packets": packets,
        "unique_dst_ports": rng.integers(1, 4, n),
        "syn_ratio": rng.uniform(0.01, 0.1, n),
        "failed_logins": rng.choice([0, 0, 0, 0, 1], n),
        "protocol": rng.choice(["tcp", "udp", "icmp"], n, p=[0.75, 0.22, 0.03]),
        LABEL: "normal",
    })


def _port_scan(rng, n):
    return pd.DataFrame({
        "duration_s": rng.uniform(0.001, 0.5, n),
        "src_bytes": rng.uniform(40, 120, n),
        "dst_bytes": rng.uniform(0, 60, n),
        "packets": rng.integers(1, 4, n),
        "unique_dst_ports": rng.integers(50, 1024, n),
        "syn_ratio": rng.uniform(0.8, 1.0, n),
        "failed_logins": 0,
        "protocol": "tcp",
        LABEL: "port_scan",
    })


def _ddos(rng, n):
    packets = rng.integers(5_000, 60_000, n)
    return pd.DataFrame({
        "duration_s": rng.uniform(1, 10, n),
        "src_bytes": packets * rng.uniform(40, 80, n),
        "dst_bytes": rng.uniform(0, 500, n),
        "packets": packets,
        "unique_dst_ports": rng.integers(1, 3, n),
        "syn_ratio": rng.uniform(0.6, 1.0, n),
        "failed_logins": 0,
        "protocol": rng.choice(["tcp", "udp"], n),
        LABEL: "ddos",
    })


def _exfiltration(rng, n):
    return pd.DataFrame({
        "duration_s": rng.uniform(300, 3600, n),
        "src_bytes": rng.lognormal(19, 0.6, n),  # hundreds of MB leaving the network
        "dst_bytes": rng.lognormal(8, 0.8, n),
        "packets": rng.integers(50_000, 400_000, n),
        "unique_dst_ports": 1,
        "syn_ratio": rng.uniform(0.0, 0.02, n),
        "failed_logins": 0,
        "protocol": "tcp",
        LABEL: "exfiltration",
    })


def _brute_force(rng, n):
    return pd.DataFrame({
        "duration_s": rng.uniform(0.5, 4, n),
        "src_bytes": rng.uniform(800, 3000, n),
        "dst_bytes": rng.uniform(1000, 4000, n),
        "packets": rng.integers(10, 40, n),
        "unique_dst_ports": 1,
        "syn_ratio": rng.uniform(0.05, 0.2, n),
        "failed_logins": rng.integers(8, 60, n),
        "protocol": "tcp",
        LABEL: "brute_force",
    })


def generate_synthetic(n_normal: int = 8000, attack_fraction: float = 0.08,
                       stealth_fraction: float = 0.3,
                       seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Return a shuffled DataFrame of synthetic flows with a `label` column."""
    rng = np.random.default_rng(seed)
    n_attack_each = max(1, int(n_normal * attack_fraction / 4))
    parts = [
        _normal(rng, n_normal),
        _port_scan(rng, n_attack_each),
        _ddos(rng, n_attack_each),
        _exfiltration(rng, n_attack_each),
        _brute_force(rng, n_attack_each),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = _make_some_attacks_stealthy(df, rng, stealth_fraction)
    return add_derived_features(df).sample(frac=1, random_state=seed).reset_index(drop=True)


def _make_some_attacks_stealthy(df: pd.DataFrame, rng: np.random.Generator,
                                fraction: float) -> pd.DataFrame:
    """Real attackers try to blend in (slow scans, low-and-slow exfil, throttled
    brute force). Pull a fraction of attack rows part-way towards normal values
    so the classes overlap and the task is not trivially separable."""
    df = df.copy()
    attack_idx = df.index[df[LABEL] != "normal"]
    stealthy = rng.choice(attack_idx, size=int(len(attack_idx) * fraction), replace=False)
    normal = df[df[LABEL] == "normal"]
    cols = ["duration_s", "src_bytes", "dst_bytes", "packets",
            "unique_dst_ports", "syn_ratio", "failed_logins"]
    df[cols] = df[cols].astype(float)
    for i in stealthy:
        donor = normal.iloc[rng.integers(len(normal))]
        w = rng.uniform(0.5, 0.9)  # how far towards normal (0.9 = almost invisible)
        for c in cols:
            a, b = float(df.at[i, c]), float(donor[c])
            if c in ("syn_ratio",):
                df.at[i, c] = (1 - w) * a + w * b
            else:  # interpolate in log space - these columns span many orders of magnitude
                df.at[i, c] = float(np.expm1((1 - w) * np.log1p(a) + w * np.log1p(b)))
    for c in ("packets", "unique_dst_ports", "failed_logins"):
        df[c] = df[c].round().astype(int).clip(lower=1 if c != "failed_logins" else 0)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: rates and averages are often more telling than raw counts."""
    df = df.copy()
    df["pkt_rate"] = df["packets"] / df["duration_s"].clip(lower=1e-3)
    df["avg_pkt_size"] = (df["src_bytes"] + df["dst_bytes"]) / df["packets"].clip(lower=1)
    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load a real flow export. Must contain the raw columns used by the generator."""
    df = pd.read_csv(path)
    if "pkt_rate" not in df or "avg_pkt_size" not in df:
        df = add_derived_features(df)
    missing = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df
