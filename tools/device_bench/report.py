"""結果彙整、對帳與輸出。

三種產物
--------
``*.json``  完整巢狀結果，是唯一的事實來源，供 ``merge.py`` 跨機比對
``*.tsv``   攤平成一列，方便貼進試算表或 results 表
``*.md``    人可讀報告，含決策數字與判讀提示
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from tools.device_bench import spec

TSV_COLUMNS: List[str] = [
    "tag", "spec_version", "cpu_model", "virtualization", "logical_cores",
    "total_ram_gb", "gpu_name", "gpu_vram_gb", "cuda_available",
    "env_only_fps", "env_us_per_step",
    "pandas_share_lower_pct", "pandas_share_upper_pct",
    "fwd_b1_us_best", "fwd_b2048_us_best", "matmul_1024_gflops_best",
    "best_l3_cell", "best_l3_fps", "gpu_verdict",
    "best_concurrency", "knee_concurrency", "peak_aggregate_fps",
    "peak_rss_gb_at_best", "trials_per_day", "single_trial_hours",
]


# ══════════════════════════════════════════════════════════════════════════════
# 對帳：pandas 佔比的上下界
# ══════════════════════════════════════════════════════════════════════════════

def reconcile_pandas_share(
    micro_result: Dict[str, object], env_result: Dict[str, object],
) -> Dict[str, Optional[float]]:
    """框出 ``env.step()`` 中 pandas 的真實成本佔比。

    兩個估計值的偏誤方向已知，必須一起看：

    * **下界** —— L1 量到的單次無偏成本 × cProfile 數到的每步呼叫次數。
      只涵蓋列舉得到的進入點，故必然偏低。
    * **上界** —— cProfile 的 tottime 佔比。profiler 對每次函式呼叫收固定 overhead，
      而 pandas 呼叫堆疊極深，故必然偏高。

    只回報單一數字會讓「要不要投入 env 去 pandas 化」建立在偏誤估計上，
    因此本函式刻意回傳區間而非點估計。
    """
    pandas_micro = micro_result.get("pandas_vs_numpy", {})
    attribution = env_result.get("attribution", {})
    clean = env_result.get("clean", {})

    calls = attribution.get("pandas_calls_per_step", {}) if isinstance(attribution, dict) else {}
    us_per_step = clean.get("us_per_step") if isinstance(clean, dict) else None
    upper = None
    if isinstance(attribution, dict):
        upper = attribution.get("bucket_share_pct", {}).get("pandas")

    lower_pct = None
    lower_us = None
    if isinstance(pandas_micro, dict) and calls and us_per_step:
        row_us = float(pandas_micro.get("pandas_iloc_row_us", 0.0))
        slice_us = float(pandas_micro.get("pandas_hl_slice_us", 0.0))
        # fast_xs = 整列擷取（df.iloc[i]）；frame_getitem 成對出現在 HL slice。
        row_calls = float(calls.get("fast_xs", 0.0))
        slice_calls = float(calls.get("frame_getitem", 0.0)) / 2.0
        lower_us = row_us * row_calls + slice_us * slice_calls
        lower_pct = round(100.0 * lower_us / float(us_per_step), 2)

    return {
        "pandas_share_lower_pct": lower_pct,
        "pandas_share_upper_pct": upper,
        "pandas_lower_us_per_step": round(lower_us, 2) if lower_us is not None else None,
        "us_per_step": us_per_step,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 決策數字
# ══════════════════════════════════════════════════════════════════════════════

def derive_decision_metrics(result: Dict[str, object]) -> Dict[str, Optional[float]]:
    """折算成採購 / 派工能直接使用的兩個數字。

    ``trials_per_day``    這台機一天能跑完幾條參考長度的 trial（產能）
    ``single_trial_hours`` 單條 trial 的牆鐘時間（延遲）

    兩者要分開看：產能決定 campaign 推進速度，延遲決定單一實驗的回饋週期。
    """
    l3 = result.get("l3_train", {})
    l4 = result.get("l4_parallel", {})

    best_cell = l3.get("best_cell") if isinstance(l3, dict) else None
    best_fps = float(best_cell[1]) if best_cell else None

    peak_aggregate = l4.get("peak_aggregate_fps") if isinstance(l4, dict) else None

    trials_per_day = None
    if peak_aggregate:
        trials_per_day = round(
            float(peak_aggregate) * 86400.0 / spec.REFERENCE_TIMESTEPS, 2,
        )
    single_trial_hours = None
    if best_fps:
        single_trial_hours = round(spec.REFERENCE_TIMESTEPS / best_fps / 3600.0, 2)

    return {
        "best_l3_cell": best_cell[0] if best_cell else None,
        "best_l3_fps": best_fps,
        "trials_per_day": trials_per_day,
        "single_trial_hours": single_trial_hours,
    }


def derive_gpu_verdict(result: Dict[str, object]) -> str:
    """比較 GPU 與 CPU cell 的端到端 fps，直接給出結論。

    本專案 rollout 是 ``DummyVecEnv`` 單一環境（每步 batch=1 前向），
    但 PPO update 的 minibatch 是 2048。兩段對 GPU 的友善度相反，
    孰勝孰負只能實測，不能靠推理。
    """
    l3 = result.get("l3_train", {})
    cells = l3.get("cells", {}) if isinstance(l3, dict) else {}

    gpu_fps = [
        float(d["fps"]) for name, d in cells.items()
        if name.startswith("gpu_") and isinstance(d, dict) and d.get("ok")
    ]
    cpu_fps = [
        float(d["fps"]) for name, d in cells.items()
        if name.startswith("cpu_") and isinstance(d, dict) and d.get("ok")
    ]
    if not gpu_fps:
        return "no_gpu"
    if not cpu_fps:
        return "no_cpu_baseline"

    ratio = max(gpu_fps) / max(cpu_fps)
    if ratio >= 1.10:
        return f"gpu_helps_{ratio:.2f}x"
    if ratio <= 0.90:
        return f"gpu_hurts_{ratio:.2f}x"
    return f"gpu_neutral_{ratio:.2f}x"


def _best_device_metric(result: Dict[str, object], key: str, lower_is_better: bool) -> Optional[float]:
    devices = result.get("l1_micro", {}).get("devices", {})
    values = [
        float(data[key]) for data in devices.values()
        if isinstance(data, dict) and key in data
    ]
    if not values:
        return None
    return round(min(values) if lower_is_better else max(values), 2)


# ══════════════════════════════════════════════════════════════════════════════
# 輸出
# ══════════════════════════════════════════════════════════════════════════════

def build_flat_row(result: Dict[str, object]) -> Dict[str, object]:
    """把巢狀結果攤平成 TSV 一列。"""
    fingerprint = result.get("fingerprint", {})
    env_clean = result.get("l2_env", {}).get("clean", {})
    pandas_bounds = result.get("pandas_reconciliation", {})
    decisions = result.get("decision_metrics", {})
    l4 = result.get("l4_parallel", {})

    row = {
        "tag": fingerprint.get("tag"),
        "spec_version": spec.SPEC_VERSION,
        "cpu_model": fingerprint.get("cpu_model"),
        "virtualization": fingerprint.get("virtualization"),
        "logical_cores": fingerprint.get("logical_cores"),
        "total_ram_gb": fingerprint.get("total_ram_gb"),
        "gpu_name": fingerprint.get("gpu_name"),
        "gpu_vram_gb": fingerprint.get("gpu_vram_gb"),
        "cuda_available": fingerprint.get("cuda_available"),
        "env_only_fps": env_clean.get("steps_per_s"),
        "env_us_per_step": env_clean.get("us_per_step"),
        "pandas_share_lower_pct": pandas_bounds.get("pandas_share_lower_pct"),
        "pandas_share_upper_pct": pandas_bounds.get("pandas_share_upper_pct"),
        "fwd_b1_us_best": _best_device_metric(result, "fwd_b1_us", lower_is_better=True),
        "fwd_b2048_us_best": _best_device_metric(result, "fwd_b2048_us", lower_is_better=True),
        "matmul_1024_gflops_best": _best_device_metric(
            result, "matmul_1024_gflops", lower_is_better=False,
        ),
        "gpu_verdict": result.get("gpu_verdict"),
        "best_concurrency": l4.get("best_concurrency"),
        "knee_concurrency": l4.get("knee_concurrency"),
        "peak_aggregate_fps": l4.get("peak_aggregate_fps"),
        "peak_rss_gb_at_best": l4.get("peak_rss_gb_at_best"),
    }
    row.update(decisions)
    return {column: row.get(column) for column in TSV_COLUMNS}


def write_outputs(result: Dict[str, object], out_dir: str, tag: str) -> Dict[str, str]:
    """寫出 json / tsv / md 三份產物，回傳各自路徑。"""
    results_dir = os.path.join(out_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    stem = f"device_bench_{tag}_{spec.SPEC_VERSION}"

    json_path = os.path.join(results_dir, f"{stem}.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False, default=str)

    row = build_flat_row(result)
    tsv_path = os.path.join(results_dir, f"{stem}.tsv")
    with open(tsv_path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(TSV_COLUMNS) + "\n")
        fh.write("\t".join("" if row[c] is None else str(row[c]) for c in TSV_COLUMNS) + "\n")

    md_path = os.path.join(results_dir, f"{stem}.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(result))

    return {"json": json_path, "tsv": tsv_path, "md": md_path}


def _md_table(headers: List[str], rows: List[List[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("-" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def render_markdown(result: Dict[str, object]) -> str:
    """產出人可讀報告。"""
    fingerprint = result.get("fingerprint", {})
    decisions = result.get("decision_metrics", {})
    bounds = result.get("pandas_reconciliation", {})
    env_clean = result.get("l2_env", {}).get("clean", {})

    parts: List[str] = [
        f"# Device Bench — {fingerprint.get('tag')} ({spec.SPEC_VERSION})",
        "",
        "## 決策數字",
        "",
        _md_table(
            ["指標", "值", "說明"],
            [
                ["trials/day", decisions.get("trials_per_day"),
                 f"參考長度 {spec.REFERENCE_TIMESTEPS:,} timesteps；產能"],
                ["單條 trial 時數", decisions.get("single_trial_hours"), "延遲（回饋週期）"],
                ["最佳 L3 cell", decisions.get("best_l3_cell"), "device × threads 組合"],
                ["最佳 L3 fps", decisions.get("best_l3_fps"), "兩點斜率，已消去啟動成本"],
                ["GPU 判定", result.get("gpu_verdict"), "GPU 對端到端 fps 的淨效果"],
                ["最佳並行度", result.get("l4_parallel", {}).get("best_concurrency"), "吞吐最高的 N"],
                ["knee 並行度", result.get("l4_parallel", {}).get("knee_concurrency"),
                 f"scaling efficiency ≥ {spec.L4_SCALING_FLOOR} 的最大 N"],
            ],
        ),
        "",
        "## 機器指紋",
        "",
        "```",
        "\n".join(f"{k}: {v}" for k, v in fingerprint.items() if v is not None),
        "```",
        "",
        "## L2 — env.step 成本",
        "",
        _md_table(
            ["指標", "值"],
            [
                ["env-only fps", env_clean.get("steps_per_s")],
                ["µs / step", env_clean.get("us_per_step")],
                ["pandas 佔比下界 %", bounds.get("pandas_share_lower_pct")],
                ["pandas 佔比上界 %", bounds.get("pandas_share_upper_pct")],
            ],
        ),
        "",
        "> 下界＝L1 無偏單次成本 × cProfile 每步呼叫數（只涵蓋列舉到的進入點，偏低）；",
        "> 上界＝cProfile tottime 佔比（深呼叫堆疊被 profiler overhead 放大，偏高）。",
        "> 真實值落在區間內；區間越窄，去 pandas 化的收益估計越可靠。",
        "",
    ]

    devices = result.get("l1_micro", {}).get("devices", {})
    if devices:
        headers = ["device"] + [f"fwd_b{b} µs" for b in spec.MICRO_BATCH_SIZES] + ["matmul_1024 GFLOPS"]
        rows = []
        for name, data in devices.items():
            if not isinstance(data, dict) or "error" in data:
                rows.append([name] + ["err"] * (len(headers) - 1))
                continue
            rows.append(
                [name]
                + [round(data.get(f"fwd_b{b}_us", float("nan")), 1) for b in spec.MICRO_BATCH_SIZES]
                + [round(data.get("matmul_1024_gflops", float("nan")), 1)]
            )
        parts += ["## L1 — 硬體微基準", "", _md_table(headers, rows), "",
                  "> `fwd_b1` 對應 rollout 每一步（DummyVecEnv 單環境）；",
                  "> `fwd_b2048` 對應 PPO update 的 minibatch。兩者對 GPU 的友善度相反。", ""]

    cells = result.get("l3_train", {}).get("cells", {})
    if cells:
        rows = [
            [name, data.get("fps"), data.get("startup_s"),
             data.get("peak_rss_gb"), data.get("mean_gpu_util_pct")]
            if data.get("ok") else [name, "FAIL", data.get("stage"), "-", "-"]
            for name, data in cells.items()
        ]
        parts += ["## L3 — 端到端 fps 矩陣", "",
                  _md_table(["cell", "fps", "startup s", "peak RSS GB", "GPU util %"], rows), ""]

    points = result.get("l4_parallel", {}).get("points", {})
    if points:
        rows = [
            [data.get("n_processes"), data.get("aggregate_fps"), data.get("per_process_fps"),
             data.get("scaling_efficiency"), data.get("peak_rss_gb")]
            if data.get("ok") else [n, "FAIL", "-", "-", "-"]
            for n, data in points.items()
        ]
        n_bars = result.get("dataset", {}).get("n_bars", spec.N_BARS)
        parts += [
            "## L4 — 並行吞吐", "",
            _md_table(["N", "aggregate fps", "per-process fps", "scaling eff", "peak RSS GB"], rows),
            "",
            "> 全部以 `threads=1` 執行，確保 scaling 曲線內部自洽；不可與 L3 的 "
            "`*_threads_all` cell 直接相比。",
            "",
            f"> **記憶體峰值需自行換算**：`load_data._load_from_npy()` 是整檔 `np.load`（非 mmap），"
            f"每個 process 的常駐量大致與資料列數成正比。本次量測用 {n_bars:,} bars，"
            f"真實 BTC 1MIN cache 約 4,000,000 bars —— 實際 campaign 的峰值約為上表的 "
            f"**{4_000_000 / max(n_bars, 1):.0f} 倍**。並行上限請以換算後的數字對照機器 RAM，"
            "而非直接採用上表。fps 不受此影響（資料載入屬啟動成本，已被兩點斜率消去）。",
            "",
        ]

    return "\n".join(parts) + "\n"
