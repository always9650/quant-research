"""L4 並行吞吐 —— 找出這台機器的 knee point 與實際產能上限。

為什麼這一層才是採購決策數字
--------------------------
autoresearch 是由大量**獨立 trial** 構成的 campaign，研究速度取決於「單位時間能跑完
幾條 trial」，而非單條 trial 有多快。一台單條較慢但能同時跑八條的機器，總產能可能
遠勝一台單條快兩倍卻只能跑一條的機器。

本層固定 ``threads=1``。原因：每個 process 若各自搶滿所有核心，N 個 process 會互相
thrash，量到的不是機器產能而是排程器的抖動。N=1 也用同樣設定，確保 scaling 曲線
內部自洽（與 L3 的 ``cpu_threads_all`` 不可直接相比）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from tools.device_bench import runner, spec

_MIN_TIMEOUT_S = 1800.0
_TIMEOUT_SAFETY = 8.0


def _concurrency_ladder(
    logical_cores: Optional[int], requested: Sequence[int],
) -> List[int]:
    """裁掉超過邏輯核心數的並行度——超過之後量到的只有 context switch。"""
    ladder = sorted(set(int(n) for n in requested if int(n) >= 1))
    if logical_cores:
        ladder = [n for n in ladder if n <= logical_cores]
        if logical_cores not in ladder and logical_cores <= max(requested, default=0):
            ladder.append(logical_cores)
    return sorted(set(ladder))


def run_parallel_bench(
    *,
    repo_root: str,
    data_dir: str,
    out_dir: str,
    force_cpu: bool,
    startup_s: float,
    single_fps_hint: float,
    logical_cores: Optional[int],
    concurrency: Sequence[int] = spec.L4_CONCURRENCY,
    timesteps: int = spec.L4_TIMESTEPS,
) -> Dict[str, object]:
    """掃描並行度，回傳每個 N 的 aggregate fps 與 scaling efficiency。

    Parameters
    ----------
    force_cpu:
        取自 L3 勝出的 cell —— 若 GPU 在 L3 就是負貢獻，並行測試也不該用它。
    startup_s:
        L3 量到的單條啟動成本，用來把牆鐘時間修正成純訓練時間。
        多條 process 的啟動有重疊，故此修正為近似值；``aggregate_fps_raw``
        同時保留未修正的數字供對照。
    """
    if timesteps < spec.PPO_N_STEPS:
        raise ValueError(f"timesteps ({timesteps}) 至少要有一次完整 rollout。")

    ladder = _concurrency_ladder(logical_cores, concurrency)
    if not ladder:
        raise ValueError("並行度階梯為空；請檢查 logical_cores 與 concurrency 設定。")

    timeout = max(_MIN_TIMEOUT_S, (timesteps / max(single_fps_hint, 1.0)) * _TIMEOUT_SAFETY)
    points: Dict[str, object] = {}
    baseline_per_process_fps: Optional[float] = None
    previous_aggregate_fps: Optional[float] = None

    for n_procs in ladder:
        cli_args_list = [
            spec.bench_cli_overrides(
                datapath=data_dir,
                out_dir=out_dir,
                project_name=f"device_bench_l4_n{n_procs}_p{idx}",
                total_timesteps=timesteps,
            )
            for idx in range(n_procs)
        ]
        batch = runner.run_training_batch(
            cli_args_list,
            repo_root=repo_root,
            force_cpu=force_cpu,
            threads=1,
            timeout_s=timeout * max(1.0, n_procs / 4.0),
        )
        if not batch["ok"]:
            points[str(n_procs)] = {"ok": False, **batch}
            break

        elapsed = float(batch["elapsed_s"])
        corrected = max(elapsed - startup_s, 1e-6)
        aggregate_fps = n_procs * timesteps / corrected
        per_process_fps = aggregate_fps / n_procs
        if baseline_per_process_fps is None:
            baseline_per_process_fps = per_process_fps

        points[str(n_procs)] = {
            "ok": True,
            "n_processes": n_procs,
            "elapsed_s": elapsed,
            "aggregate_fps": round(aggregate_fps, 1),
            "aggregate_fps_raw": round(n_procs * timesteps / elapsed, 1),
            "per_process_fps": round(per_process_fps, 1),
            "scaling_efficiency": round(per_process_fps / baseline_per_process_fps, 3),
            "peak_rss_gb": batch.get("peak_rss_gb"),
            "peak_gpu_mem_mb": batch.get("peak_gpu_mem_mb"),
            "mean_gpu_util_pct": batch.get("mean_gpu_util_pct"),
        }

        stop_reason = _stop_reason(
            aggregate_fps=aggregate_fps,
            previous_aggregate_fps=previous_aggregate_fps,
            efficiency=per_process_fps / baseline_per_process_fps,
        )
        if stop_reason:
            points[str(n_procs)]["note"] = stop_reason  # type: ignore[index]
            break
        previous_aggregate_fps = aggregate_fps

    return {
        "timesteps_per_process": timesteps,
        "threads_per_process": 1,
        "force_cpu": force_cpu,
        "startup_correction_s": round(startup_s, 2),
        "points": points,
        **_summarize(points),
    }


def _stop_reason(
    *,
    aggregate_fps: float,
    previous_aggregate_fps: Optional[float],
    efficiency: float,
) -> Optional[str]:
    """判斷是否該停止往上掃並行度。

    停止條件刻意**不用** ``L4_SCALING_FLOOR``。per-process 效率下降是並行的必然，
    但只要總吞吐還在上升，這台機器的產能上限就還沒到——用效率當停止條件會在找到
    真正的極限前提早收手。因此：

    * 主要條件：aggregate fps 相對前一點**實際回落** → 已越過吞吐峰值
    * 安全閥：效率跌破 ``L4_HARD_FLOOR`` → 機器嚴重超載，再往上只是量 context switch
    """
    if (
        previous_aggregate_fps is not None
        and aggregate_fps < previous_aggregate_fps * spec.L4_REGRESSION_TOLERANCE
    ):
        return (
            f"aggregate fps 由 {previous_aggregate_fps:.1f} 回落至 {aggregate_fps:.1f}，"
            "已越過吞吐峰值，停止往上掃。"
        )
    if efficiency < spec.L4_HARD_FLOOR:
        return (
            f"per-process 效率 {efficiency:.2f} 已跌破安全閥 {spec.L4_HARD_FLOOR}，"
            "機器嚴重超載，停止往上掃。"
        )
    return None


def _summarize(points: Dict[str, object]) -> Dict[str, object]:
    """挑出吞吐最高的並行度，以及最後一個仍在有效 scaling 區間內的 knee point。"""
    valid = [
        data for data in points.values()
        if isinstance(data, dict) and data.get("ok")
    ]
    if not valid:
        return {"best_concurrency": None, "peak_aggregate_fps": None, "knee_concurrency": None}

    best = max(valid, key=lambda d: float(d["aggregate_fps"]))
    in_band = [
        d for d in valid
        if float(d["scaling_efficiency"]) >= spec.L4_SCALING_FLOOR
    ]
    knee = max(in_band, key=lambda d: int(d["n_processes"])) if in_band else None

    return {
        "best_concurrency": int(best["n_processes"]),
        "peak_aggregate_fps": float(best["aggregate_fps"]),
        "peak_rss_gb_at_best": best.get("peak_rss_gb"),
        "knee_concurrency": int(knee["n_processes"]) if knee else None,
    }
