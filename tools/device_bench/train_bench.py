"""L3 端到端訓練 fps —— device × threads 矩陣。

兩點斜率法
----------
單跑一次訓練量到的牆鐘時間包含資料載入、模型建構等啟動成本，短跑時這部分佔比極高，
直接除以 timesteps 會嚴重低估 fps。本模組對每個 cell 跑兩種長度並取斜率：

    fps = (T_hi - T_lo) / (t_hi - t_lo)

啟動成本在相減時被完全消去，且不需要修改 ``main.py`` 加任何計時輸出。
額外副產品 ``startup_s`` 也有用：它是 L4 並行分析的修正項。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from tools.device_bench import runner, spec

_MIN_TIMEOUT_S = 900.0
_TIMEOUT_SAFETY = 6.0


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def build_cells(include_thread_sweep: bool = True) -> List[Dict[str, object]]:
    """列舉本機值得量測的 (device, threads) 組合。

    有 CUDA 的機器一定要跑 ``cpu_*`` 對照組：本專案 rollout 是 ``DummyVecEnv``
    單一環境，每步只有 batch=1 的前向，這在 GPU 上是 kernel-launch 主導的最差型態。
    唯有把 GPU 關掉重測，才能判定它是淨貢獻還是淨負擔。
    """
    has_cuda = _cuda_available()
    cells: List[Dict[str, object]] = []

    if has_cuda:
        cells.append({"name": "gpu_threads_all", "force_cpu": False, "threads": None})
        if include_thread_sweep:
            cells.append({"name": "gpu_threads_1", "force_cpu": False, "threads": 1})

    cells.append({"name": "cpu_threads_all", "force_cpu": True, "threads": None})
    if include_thread_sweep:
        cells.append({"name": "cpu_threads_1", "force_cpu": True, "threads": 1})
    return cells


def _estimate_timeout(timesteps: int, reference_fps: float) -> float:
    return max(_MIN_TIMEOUT_S, (timesteps / max(reference_fps, 1.0)) * _TIMEOUT_SAFETY)


def _measure_point(
    *,
    repo_root: str,
    data_dir: str,
    out_dir: str,
    timesteps: int,
    cell: Dict[str, object],
    reference_fps: float,
) -> Dict[str, object]:
    project_name = f"device_bench_l3_{cell['name']}_{timesteps}"
    cli_args = spec.bench_cli_overrides(
        datapath=data_dir,
        out_dir=out_dir,
        project_name=project_name,
        total_timesteps=timesteps,
    )
    return runner.run_training(
        cli_args,
        repo_root=repo_root,
        force_cpu=bool(cell["force_cpu"]),
        threads=cell["threads"],  # type: ignore[arg-type]
        timeout_s=_estimate_timeout(timesteps, reference_fps),
    )


def run_train_bench(
    *,
    repo_root: str,
    data_dir: str,
    out_dir: str,
    reference_fps: float,
    quick: bool = False,
    cells: Optional[Sequence[Dict[str, object]]] = None,
) -> Dict[str, object]:
    """跑完整個 device × threads 矩陣。

    Parameters
    ----------
    reference_fps:
        L2 量到的 env-only fps，僅用來估 timeout 上限（端到端必定慢於純 env）。
    quick:
        使用較短的兩點長度，換取約一半的執行時間；同 SPEC_VERSION 內仍可比較，
        但 quick 與非 quick 的結果不應互相比較（啟動雜訊佔比不同）。
    """
    timesteps_lo = spec.L3_TIMESTEPS_LO_QUICK if quick else spec.L3_TIMESTEPS_LO
    timesteps_hi = spec.L3_TIMESTEPS_HI_QUICK if quick else spec.L3_TIMESTEPS_HI
    if timesteps_hi <= timesteps_lo:
        raise ValueError("兩點斜率法需要 timesteps_hi > timesteps_lo。")

    target_cells = list(cells) if cells else build_cells()
    results: Dict[str, object] = {
        "timesteps_lo": timesteps_lo,
        "timesteps_hi": timesteps_hi,
        "quick": quick,
        "cells": {},
    }

    for cell in target_cells:
        point_lo = _measure_point(
            repo_root=repo_root, data_dir=data_dir, out_dir=out_dir,
            timesteps=timesteps_lo, cell=cell, reference_fps=reference_fps,
        )
        if not point_lo["ok"]:
            results["cells"][cell["name"]] = {  # type: ignore[index]
                "ok": False, "stage": "lo", **point_lo,
            }
            continue

        point_hi = _measure_point(
            repo_root=repo_root, data_dir=data_dir, out_dir=out_dir,
            timesteps=timesteps_hi, cell=cell, reference_fps=reference_fps,
        )
        if not point_hi["ok"]:
            results["cells"][cell["name"]] = {  # type: ignore[index]
                "ok": False, "stage": "hi", **point_hi,
            }
            continue

        elapsed_lo = float(point_lo["elapsed_s"])
        elapsed_hi = float(point_hi["elapsed_s"])
        delta = elapsed_hi - elapsed_lo
        if delta <= 0:
            results["cells"][cell["name"]] = {  # type: ignore[index]
                "ok": False,
                "stage": "slope",
                "error": (
                    f"t_hi ({elapsed_hi}s) <= t_lo ({elapsed_lo}s)，斜率無效。"
                    "機器負載可能不穩定，請在閒置狀態重跑。"
                ),
            }
            continue

        fps = (timesteps_hi - timesteps_lo) / delta
        startup = max(0.0, elapsed_lo - timesteps_lo / fps)
        results["cells"][cell["name"]] = {  # type: ignore[index]
            "ok": True,
            "force_cpu": cell["force_cpu"],
            "threads": cell["threads"],
            "elapsed_lo_s": elapsed_lo,
            "elapsed_hi_s": elapsed_hi,
            "fps": round(fps, 1),
            "startup_s": round(startup, 2),
            "naive_fps_hi": round(timesteps_hi / elapsed_hi, 1),
            "peak_rss_gb": point_hi.get("peak_rss_gb"),
            "peak_gpu_mem_mb": point_hi.get("peak_gpu_mem_mb"),
            "mean_gpu_util_pct": point_hi.get("mean_gpu_util_pct"),
        }

    results["best_cell"] = _best_cell(results["cells"])  # type: ignore[arg-type]
    return results


def _best_cell(cells: Dict[str, Dict[str, object]]) -> Optional[Tuple[str, float]]:
    ranked = [
        (name, float(data["fps"]))
        for name, data in cells.items()
        if data.get("ok") and data.get("fps")
    ]
    if not ranked:
        return None
    return max(ranked, key=lambda item: item[1])
