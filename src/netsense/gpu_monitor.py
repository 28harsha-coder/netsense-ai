"""Lab health monitor: GPU servers + host resources.

Uses `nvidia-smi` (ships with the NVIDIA driver) when present, so it works on a
GPU server with no extra Python packages. Falls back to CPU/RAM/disk only on
machines without a GPU (e.g. a laptop or the CI runner).

    python -m netsense.gpu_monitor
"""

from __future__ import annotations

import json
import shutil
import subprocess

import psutil

GPU_QUERY = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu"
TEMP_ALERT_C = 85
MEM_ALERT_PCT = 90


def parse_nvidia_smi(csv_text: str) -> list[dict]:
    """Parse `nvidia-smi --format=csv,noheader,nounits` output."""
    gpus = []
    for line in csv_text.strip().splitlines():
        idx, name, util, used, total, temp = [x.strip() for x in line.split(",")]
        used_f, total_f = float(used), float(total)
        gpus.append({
            "index": int(idx),
            "name": name,
            "util_pct": float(util),
            "mem_used_mb": used_f,
            "mem_total_mb": total_f,
            "mem_pct": round(100 * used_f / total_f, 1) if total_f else 0.0,
            "temp_c": float(temp),
        })
    return gpus


def gpu_stats() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    return parse_nvidia_smi(out.stdout)


def host_stats() -> dict:
    return {
        "cpu_pct": psutil.cpu_percent(interval=0.5),
        "ram_pct": psutil.virtual_memory().percent,
        "disk_pct": psutil.disk_usage("/").percent,
    }


def alerts(gpus: list[dict], host: dict) -> list[str]:
    out = []
    for g in gpus:
        if g["temp_c"] >= TEMP_ALERT_C:
            out.append(f"GPU{g['index']} temperature {g['temp_c']}C")
        if g["mem_pct"] >= MEM_ALERT_PCT:
            out.append(f"GPU{g['index']} memory {g['mem_pct']}%")
    for key in ("ram_pct", "disk_pct"):
        if host[key] >= MEM_ALERT_PCT:
            out.append(f"Host {key} {host[key]}%")
    return out


def snapshot() -> dict:
    gpus, host = gpu_stats(), host_stats()
    return {"host": host, "gpus": gpus, "alerts": alerts(gpus, host)}


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
