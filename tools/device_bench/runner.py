"""訓練 subprocess 的啟動、監看與資源取樣。

L3 與 L4 都透過 ``main.py`` 的 subprocess 量測，而不是自建一條近似的訓練迴圈。
理由：只有走完整入口才會包含資料載入、callback、logger 等真實 trial 的全部成本，
量到的 fps 才能直接折算成 trials/day。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence

_SAMPLE_INTERVAL_SEC = 2.0
_STDERR_TAIL_CHARS = 2000


def _optional_psutil():
    try:
        import psutil  # type: ignore

        return psutil
    except ImportError:
        return None


class ResourceSampler:
    """背景取樣行程 RSS 與 GPU 用量；缺少 psutil / nvidia-smi 時安靜降級。"""

    def __init__(self, pids: Sequence[int]) -> None:
        self._pids = list(pids)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._psutil = _optional_psutil()
        self._has_smi = shutil.which("nvidia-smi") is not None
        self.peak_rss_gb: Optional[float] = None
        self.peak_gpu_mem_mb: Optional[float] = None
        self.mean_gpu_util_pct: Optional[float] = None
        self._gpu_util_samples: List[float] = []

    def _rss_via_psutil(self) -> Optional[float]:
        if self._psutil is None:
            return None
        total = 0.0
        for pid in self._pids:
            try:
                process = self._psutil.Process(pid)
                total += process.memory_info().rss
                for child in process.children(recursive=True):
                    total += child.memory_info().rss
            except Exception:  # NoSuchProcess / AccessDenied / 競態，皆非致命
                continue
        return total

    def _rss_via_ps(self) -> Optional[float]:
        """psutil 缺席時的零依賴替代路徑。

        ``ps`` 在 macOS 與 Linux 都預裝，這讓「clone 專案後直接在新機器上跑」
        依然能拿到記憶體峰值——而峰值正是決定並行上限的硬約束。
        """
        try:
            proc = subprocess.run(
                ["ps", "-eo", "pid=,ppid=,rss="],
                capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None

        children: Dict[int, List[int]] = {}
        rss_kb: Dict[int, int] = {}
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) != 3:
                continue
            try:
                pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            rss_kb[pid] = rss
            children.setdefault(ppid, []).append(pid)

        total_kb = 0
        pending = list(self._pids)
        seen: set[int] = set()
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            total_kb += rss_kb.get(pid, 0)
            pending.extend(children.get(pid, []))
        return total_kb * 1024.0

    def _sample_rss(self) -> None:
        total = self._rss_via_psutil()
        if total is None:
            total = self._rss_via_ps()
        if total is None:
            return
        gb = total / 1024 ** 3
        if self.peak_rss_gb is None or gb > self.peak_rss_gb:
            self.peak_rss_gb = round(gb, 3)

    def _sample_gpu(self) -> None:
        if not self._has_smi:
            return
        try:
            proc = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return
        if proc.returncode != 0:
            return
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                mem_mb, util = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if self.peak_gpu_mem_mb is None or mem_mb > self.peak_gpu_mem_mb:
                self.peak_gpu_mem_mb = mem_mb
            self._gpu_util_samples.append(util)

    def _loop(self) -> None:
        while not self._stop.wait(_SAMPLE_INTERVAL_SEC):
            self._sample_rss()
            self._sample_gpu()

    def start(self) -> "ResourceSampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> Dict[str, Optional[float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_SAMPLE_INTERVAL_SEC * 2)
        if self._gpu_util_samples:
            self.mean_gpu_util_pct = round(
                sum(self._gpu_util_samples) / len(self._gpu_util_samples), 1,
            )
        return {
            "peak_rss_gb": self.peak_rss_gb,
            "peak_gpu_mem_mb": self.peak_gpu_mem_mb,
            "mean_gpu_util_pct": self.mean_gpu_util_pct,
        }


def device_args(force_cpu: bool) -> List[str]:
    """CPU 對照組另外帶 ``--run.device cpu``：``CUDA_VISIBLE_DEVICES`` 關不掉 Apple MPS，
    而 1.14.10 起 ``run.device auto`` 在 Apple 機器上會選 MPS。"""
    return ["--run.device", "cpu"] if force_cpu else []


def build_child_env(*, force_cpu: bool, threads: Optional[int]) -> Dict[str, str]:
    """建構 subprocess 環境變數。

    ``force_cpu``
        設定 ``CUDA_VISIBLE_DEVICES=""``，讓 ``train.py`` 的
        ``torch.cuda.is_available()`` 回 False 而落到 CPU 分支。這是在**不改任何
        程式碼**的前提下測「GPU 到底是淨貢獻還是淨負擔」的唯一手段。
    ``threads``
        None 代表不干預（torch 自行決定，通常等於邏輯核心數）；
        設為 1 則讓每個 process 只用一核——多 process 並行時這是必要設定，
        否則 N 個 process 各自搶滿所有核心會互相 thrash。
    """
    child_env = dict(os.environ)
    if force_cpu:
        child_env["CUDA_VISIBLE_DEVICES"] = ""
    if threads is not None:
        if threads < 1:
            raise ValueError(f"threads ({threads}) 必須 >= 1。")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS"):
            child_env[key] = str(threads)
    return child_env


def run_training(
    cli_args: Sequence[str],
    *,
    repo_root: str,
    force_cpu: bool,
    threads: Optional[int],
    timeout_s: float,
) -> Dict[str, object]:
    """啟動一個 ``main.py --run.mode train`` 並等待完成。

    Returns
    -------
    dict
        含 ``ok`` / ``elapsed_s`` / 資源峰值；失敗時附 ``stderr_tail`` 供診斷。
    """
    command = [sys.executable, "main.py", *cli_args, *device_args(force_cpu)]
    child_env = build_child_env(force_cpu=force_cpu, threads=threads)

    start = time.perf_counter()
    try:
        process = subprocess.Popen(
            command, cwd=repo_root, env=child_env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
    except OSError as exc:
        return {"ok": False, "error": f"無法啟動 subprocess: {exc}", "elapsed_s": 0.0}

    sampler = ResourceSampler([process.pid]).start()
    try:
        _, stderr = process.communicate(timeout=timeout_s)
        timed_out = False
    except subprocess.TimeoutExpired:
        process.kill()
        _, stderr = process.communicate()
        timed_out = True
    elapsed = time.perf_counter() - start
    resources = sampler.stop()

    ok = (not timed_out) and process.returncode == 0
    result: Dict[str, object] = {
        "ok": ok,
        "elapsed_s": round(elapsed, 3),
        "returncode": process.returncode,
        "timed_out": timed_out,
        **resources,
    }
    if not ok:
        result["stderr_tail"] = (stderr or "")[-_STDERR_TAIL_CHARS:]
    return result


def run_training_batch(
    cli_args_list: Sequence[Sequence[str]],
    *,
    repo_root: str,
    force_cpu: bool,
    threads: Optional[int],
    timeout_s: float,
) -> Dict[str, object]:
    """同時啟動 N 個訓練 process，量測整批的牆鐘時間與資源峰值。

    aggregate fps 以**最慢的一條**為準（``max`` 而非 ``mean``）：研究的實務意義是
    「這批 trial 全部跑完要多久」，用平均會高估機器的實際產能。
    """
    if not cli_args_list:
        raise ValueError("cli_args_list 為空。")

    child_env = build_child_env(force_cpu=force_cpu, threads=threads)
    processes = []
    start = time.perf_counter()
    for cli_args in cli_args_list:
        command = [sys.executable, "main.py", *cli_args, *device_args(force_cpu)]
        processes.append(subprocess.Popen(
            command, cwd=repo_root, env=child_env,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        ))

    sampler = ResourceSampler([p.pid for p in processes]).start()
    failures: List[str] = []
    per_process_elapsed: List[float] = []
    for process in processes:
        try:
            _, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            _, stderr = process.communicate()
            failures.append("timeout")
            continue
        per_process_elapsed.append(round(time.perf_counter() - start, 3))
        if process.returncode != 0:
            failures.append((stderr or "")[-_STDERR_TAIL_CHARS:])

    elapsed = time.perf_counter() - start
    resources = sampler.stop()

    return {
        "ok": not failures,
        "n_processes": len(processes),
        "elapsed_s": round(elapsed, 3),
        "slowest_process_s": max(per_process_elapsed) if per_process_elapsed else None,
        "fastest_process_s": min(per_process_elapsed) if per_process_elapsed else None,
        "failures": failures[:3],
        **resources,
    }
