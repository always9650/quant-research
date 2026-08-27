"""L1 微基準 —— 與專案程式碼解耦的純硬體量尺。

為什麼要獨立一層
----------------
L2/L3/L4 量的是「這份 codebase 在這台機上跑多快」，一旦 ``modules/env`` 被優化，
歷史數字就失去可比性。L1 只依賴 pandas / numpy / torch 的公開 API 與凍結的網路維度，
因此**可以跨 SPEC_VERSION、跨年份比較**——這是採購參考真正需要的基石。

四組探針
--------
``pandas_vs_numpy``   env.step 熱路徑的兩種寫法對照，同時給出「去 pandas 化」的理論上限
``policy_forward``    凍結維度的 Transformer 前向延遲，掃 batch 1→2048
``matmul``            fp32 GEMM 吞吐
``memory``            大陣列複製頻寬
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd

from tools.device_bench import spec

_MICRO_ROWS = 50_000
_HL_WINDOW = 60
_DEFAULT_REPEATS = 3


def _time_loop(fn: Callable[[int], object], n_iters: int, warmup: int = 50) -> float:
    """回傳每次呼叫的平均秒數。``fn`` 接受迴圈索引以避免被最佳化掉。"""
    for i in range(warmup):
        fn(i)
    start = time.perf_counter()
    for i in range(n_iters):
        fn(i)
    return (time.perf_counter() - start) / n_iters


def _best_of(fn: Callable[[], float], repeats: int = _DEFAULT_REPEATS) -> float:
    """取多次量測的最小值——最小值最接近無干擾的真實成本。"""
    return min(fn() for _ in range(repeats))


# ══════════════════════════════════════════════════════════════════════════════
# 探針 1：pandas vs numpy（env.step 熱路徑）
# ══════════════════════════════════════════════════════════════════════════════

def bench_pandas_vs_numpy(n_cols: int = 144, n_iters: int = 3_000) -> Dict[str, float]:
    """對照 ``single_target_env.step()`` 實際使用的四種存取寫法。

    ``ratio_*`` 欄位即「若把該寫法換成 numpy，單步可省下的倍數」，
    是決定要不要投入 env 去 pandas 化的直接依據。
    """
    rng = np.random.default_rng(spec.SYNTH_SEED)
    array = rng.standard_normal((_MICRO_ROWS, n_cols))
    columns = ["Open", "High", "Low", "Close"] + [f"F_{i}" for i in range(n_cols - 4)]
    frame = pd.DataFrame(array, columns=columns)

    high_idx = columns.index("High")
    low_idx = columns.index("Low")
    lo_bound = _HL_WINDOW + 1
    span = _MICRO_ROWS - lo_bound

    def _pos(i: int) -> int:
        return lo_bound + (i * 7919) % span

    pandas_row = _best_of(lambda: _time_loop(
        lambda i: frame.iloc[_pos(i)], n_iters,
    ))
    numpy_row = _best_of(lambda: _time_loop(
        lambda i: array[_pos(i)], n_iters,
    ))
    pandas_slice = _best_of(lambda: _time_loop(
        lambda i: (
            frame.iloc[_pos(i) - _HL_WINDOW:_pos(i)]["High"]
            - frame.iloc[_pos(i) - _HL_WINDOW:_pos(i)]["Low"]
        ),
        n_iters,
    ))
    numpy_slice = _best_of(lambda: _time_loop(
        lambda i: (
            array[_pos(i) - _HL_WINDOW:_pos(i), high_idx]
            - array[_pos(i) - _HL_WINDOW:_pos(i), low_idx]
        ),
        n_iters,
    ))

    return {
        "pandas_iloc_row_us": pandas_row * 1e6,
        "numpy_row_index_us": numpy_row * 1e6,
        "ratio_row_pandas_over_numpy": pandas_row / numpy_row if numpy_row else float("nan"),
        "pandas_hl_slice_us": pandas_slice * 1e6,
        "numpy_hl_slice_us": numpy_slice * 1e6,
        "ratio_slice_pandas_over_numpy": (
            pandas_slice / numpy_slice if numpy_slice else float("nan")
        ),
        # single_target_env.step() 每步的實際用量：iloc[row] ×3（current/prev/prev_prev）
        # + datetime.iloc ×2 + HL slice ×1。此為「去 pandas 化」可回收的上限。
        "step_pandas_cost_us": (pandas_row * 5 + pandas_slice) * 1e6,
        "step_numpy_cost_us": (numpy_row * 5 + numpy_slice) * 1e6,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 探針 2 / 3 / 4：torch
# ══════════════════════════════════════════════════════════════════════════════

def available_devices() -> List[str]:
    """回傳本機可用的 torch device 清單。

    刻意包含 ``mps``：目前 ``train.py`` 只在 cuda / cpu 之間選擇，但量到 MPS 數字
    才能回答「Mac 上加開 MPS 分支值不值得」。
    """
    devices = ["cpu"]
    try:
        import torch
    except ImportError:
        return devices
    if torch.cuda.is_available():
        devices.append("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        devices.append("mps")
    return devices


def _build_probe_policy(input_dim: int):
    """凍結維度的 Transformer 前向網路。

    刻意**不**匯入 ``modules.network``：L1 必須在 codebase 演進後依然可比。
    維度取自 ``spec``，與真實 policy 的 features extractor 同構。
    """
    import torch.nn as nn

    class ProbePolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d_model = spec.TRANSFORMER_HIDDEN_DIM
            self.proj = nn.Linear(input_dim, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=spec.TRANSFORMER_NUM_HEADS,
                dim_feedforward=spec.TRANSFORMER_DIM_FEEDFORWARD,
                dropout=0.0,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=spec.TRANSFORMER_NUM_LAYERS,
            )
            self.head = nn.Sequential(
                nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, 3),
            )

        def forward(self, x):
            h = self.encoder(self.proj(x))
            return self.head(h.mean(dim=1))

    return ProbePolicy()


def _sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def bench_policy_forward(
    device: str,
    input_dim: int,
    batch_sizes: Sequence[int] = spec.MICRO_BATCH_SIZES,
) -> Dict[str, float]:
    """掃描 batch size 的前向延遲。

    ``batch=1`` 對應 rollout 的每一步（``DummyVecEnv`` 單一環境）；
    ``batch=2048`` 對應 PPO update 的 minibatch。兩者在 GPU 上的效率天差地遠，
    分開量測才能判斷 GPU 對本專案到底是淨貢獻還是淨負擔。
    """
    import torch

    torch_device = torch.device(device)
    model = _build_probe_policy(input_dim).to(torch_device).eval()
    results: Dict[str, float] = {}

    with torch.no_grad():
        for batch in batch_sizes:
            sample = torch.randn(
                batch, spec.SLIDE_WINDOW, input_dim, device=torch_device,
            )

            def _measure() -> float:
                for _ in range(5):
                    model(sample)
                _sync(device)
                iters = 200 if batch <= 128 else 50
                start = time.perf_counter()
                for _ in range(iters):
                    model(sample)
                _sync(device)
                return (time.perf_counter() - start) / iters

            latency = _best_of(_measure, repeats=2)
            results[f"fwd_b{batch}_us"] = latency * 1e6
            results[f"fwd_b{batch}_samples_per_s"] = batch / latency

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def bench_matmul(
    device: str, sizes: Sequence[int] = spec.MICRO_MATMUL_SIZES,
) -> Dict[str, float]:
    """fp32 GEMM 吞吐（GFLOP/s）。純硬體指標，最耐得住時間。"""
    import torch

    torch_device = torch.device(device)
    results: Dict[str, float] = {}
    for size in sizes:
        left = torch.randn(size, size, device=torch_device)
        right = torch.randn(size, size, device=torch_device)

        def _measure() -> float:
            for _ in range(3):
                left @ right
            _sync(device)
            iters = 20
            start = time.perf_counter()
            for _ in range(iters):
                left @ right
            _sync(device)
            return (time.perf_counter() - start) / iters

        elapsed = _best_of(_measure, repeats=2)
        results[f"matmul_{size}_gflops"] = (2.0 * size ** 3) / elapsed / 1e9
        del left, right
    if device == "cuda":
        torch.cuda.empty_cache()
    return results


def bench_memory_bandwidth(n_mb: int = 256) -> Dict[str, float]:
    """主記憶體複製頻寬（GB/s）。多程序並行時這是隱形的共用瓶頸。"""
    n_elements = (n_mb * 1024 ** 2) // 8
    source = np.ones(n_elements, dtype=np.float64)

    def _measure() -> float:
        start = time.perf_counter()
        destination = source.copy()
        elapsed = time.perf_counter() - start
        del destination
        return elapsed

    for _ in range(2):
        _measure()
    best = _best_of(_measure, repeats=5)
    return {"memcpy_gb_per_s": (source.nbytes / 1024 ** 3) / best}


def run_micro(input_dim: int, devices: Sequence[str] | None = None) -> Dict[str, object]:
    """執行全部 L1 探針，回傳巢狀結果字典。"""
    target_devices = list(devices) if devices else available_devices()
    results: Dict[str, object] = {
        "pandas_vs_numpy": bench_pandas_vs_numpy(),
        "memory": bench_memory_bandwidth(),
        "devices": {},
    }
    for device in target_devices:
        try:
            device_result = {
                **bench_policy_forward(device, input_dim),
                **bench_matmul(device),
            }
        except (RuntimeError, ImportError) as exc:
            device_result = {"error": f"{type(exc).__name__}: {exc}"}
        results["devices"][device] = device_result  # type: ignore[index]
    return results
