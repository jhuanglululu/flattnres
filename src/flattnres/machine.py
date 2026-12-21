"""Device choice, and the code and hardware record that every logged number carries."""

from __future__ import annotations

import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def pick_device(name: str | None = None) -> torch.device:
    """``name`` if given, else the best available: cuda > mps > cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _stdout(*cmd: str) -> str | None:
    """stdout of a command run in the repo, or None if it fails."""
    try:
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def environment(device: torch.device, dtype: torch.dtype, compiled: bool) -> dict:
    """Code version (git commit, uncommitted changes), torch version, and hardware."""
    if device.type == "cuda":
        hardware = torch.cuda.get_device_name(device)
    elif sys.platform == "darwin":
        hardware = _stdout("sysctl", "-n", "machdep.cpu.brand_string")
    else:
        hardware = platform.processor() or platform.machine()
    status = _stdout("git", "status", "--porcelain")
    return {
        "git_commit": _stdout("git", "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "torch": torch.__version__,
        "device": device.type,
        "device_name": hardware,
        "dtype": str(dtype).removeprefix("torch."),
        "compile": compiled,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
