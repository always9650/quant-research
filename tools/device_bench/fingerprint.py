"""機器指紋採集 —— 讓每一份 benchmark 結果都能追溯到確切的硬體與軟體組合。

採購參考的前提是「數字必須綁定機器」。本模組盡量在不安裝額外套件的前提下
取得最多資訊；``psutil`` 存在時會補上更準確的記憶體與核心數，缺席時降級但不失敗。
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from typing import Dict, Optional

_TIMEOUT_SEC = 5


def _run(cmd: list[str]) -> Optional[str]:
    """執行外部指令並回傳 stdout；任何失敗都回 None，絕不中斷 benchmark。"""
    if not cmd or shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=_TIMEOUT_SEC, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out or None


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _cpu_model() -> str:
    system = platform.system()
    if system == "Darwin":
        model = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if model:
            return model
    if system == "Linux":
        cpuinfo = _read_text("/proc/cpuinfo") or ""
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if match:
            return match.group(1).strip()
    return platform.processor() or platform.machine() or "unknown"


def _core_counts() -> Dict[str, Optional[int]]:
    logical = os.cpu_count()
    physical: Optional[int] = None
    try:
        import psutil  # type: ignore

        physical = psutil.cpu_count(logical=False)
        logical = psutil.cpu_count(logical=True) or logical
    except ImportError:
        if platform.system() == "Darwin":
            raw = _run(["sysctl", "-n", "hw.physicalcpu"])
            physical = int(raw) if raw and raw.isdigit() else None
    return {"logical_cores": logical, "physical_cores": physical}


def _total_ram_gb() -> Optional[float]:
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / 1024 ** 3, 2)
    except ImportError:
        pass
    if platform.system() == "Darwin":
        raw = _run(["sysctl", "-n", "hw.memsize"])
        if raw and raw.isdigit():
            return round(int(raw) / 1024 ** 3, 2)
    meminfo = _read_text("/proc/meminfo")
    if meminfo:
        match = re.search(r"^MemTotal:\s+(\d+)\s+kB$", meminfo, re.MULTILINE)
        if match:
            return round(int(match.group(1)) / 1024 ** 2, 2)
    return None


def _virtualization() -> str:
    """回傳虛擬化型態；``bare-metal`` / ``unknown`` / 具體 hypervisor 名稱。

    x86 VM 與實體機的單核效能可能差一截，這欄位是解讀結果時的必要脈絡。
    """
    detected = _run(["systemd-detect-virt"])
    if detected:
        return detected
    product = _read_text("/sys/class/dmi/id/product_name")
    if product:
        product = product.strip()
        for needle in ("VirtualBox", "VMware", "KVM", "QEMU", "Xen", "Hyper-V", "Virtual Machine"):
            if needle.lower() in product.lower():
                return product
    cpuinfo = _read_text("/proc/cpuinfo") or ""
    if "hypervisor" in cpuinfo:
        return "hypervisor-flag"
    if platform.system() == "Darwin":
        return "bare-metal"
    return "unknown"


def _torch_info() -> Dict[str, object]:
    try:
        import torch  # type: ignore
    except ImportError as exc:
        return {"torch_version": None, "torch_import_error": str(exc)}

    info: Dict[str, object] = {
        "torch_version": torch.__version__,
        "torch_cuda_build": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ),
        "torch_default_threads": torch.get_num_threads(),
    }
    if info["cuda_available"]:
        try:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / 1024 ** 3, 2)
            info["gpu_capability"] = f"{props.major}.{props.minor}"
            info["gpu_count"] = torch.cuda.device_count()
        except (RuntimeError, AssertionError) as exc:
            info["gpu_probe_error"] = str(exc)
    return info


def _nvidia_smi() -> Optional[str]:
    return _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    ])


def collect_fingerprint(tag: str) -> Dict[str, object]:
    """採集完整機器指紋。``tag`` 為使用者指定的機器代號（如 ``host-mac-a`` / ``host-cuda``）。"""
    if not tag or not tag.strip():
        raise ValueError("tag 不可為空——跨機彙整時需要它來識別來源機器。")

    fingerprint: Dict[str, object] = {
        "tag": tag.strip(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": _cpu_model(),
        "virtualization": _virtualization(),
        "python_version": sys.version.split()[0],
        "env_omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "env_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    fingerprint.update(_core_counts())
    fingerprint["total_ram_gb"] = _total_ram_gb()
    fingerprint.update(_torch_info())

    smi = _nvidia_smi()
    if smi:
        fingerprint["nvidia_smi"] = smi

    for module_name in ("numpy", "pandas", "psutil"):
        try:
            module = __import__(module_name)
            fingerprint[f"{module_name}_version"] = getattr(module, "__version__", "unknown")
        except ImportError:
            fingerprint[f"{module_name}_version"] = None

    return fingerprint


def format_fingerprint(fingerprint: Dict[str, object]) -> str:
    """人可讀的單段摘要，放在報告開頭。"""
    lines = [f"{key}: {value}" for key, value in fingerprint.items() if value is not None]
    return "\n".join(lines)
