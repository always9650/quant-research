"""跨機彙整 —— 把各台機器的結果 JSON 併成一張對照表。

用法
----
    # 先把各機的 device_bench_*.json 收進同一個目錄（gitee 推拉或 SCP 皆可）
    uv run python tools/device_bench/merge.py --results-dir bench_out/results --baseline host-mac-a

輸出 ``device_bench_comparison.md`` 與 ``.tsv``，所有速度欄位都會額外附上相對
baseline 的倍率——採購決策看的是倍率，不是絕對值。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.device_bench import compatibility, report, spec  # noqa: E402

_RATIO_COLUMNS = (
    "env_only_fps", "best_l3_fps", "peak_aggregate_fps", "trials_per_day",
    "matmul_1024_gflops_best",
)
_INVERSE_RATIO_COLUMNS = ("fwd_b1_us_best", "fwd_b2048_us_best", "single_trial_hours")


def load_results(results_dir: str) -> List[Dict[str, object]]:
    """載入目錄下所有 benchmark JSON，並確認它們量的是同一件事。

    可比性由 ``compatibility.assert_comparable()`` 把關——它比 SPEC_VERSION 嚴格得多，
    因為同一版規格在特徵集不同的分支上會產生不同寬度的 observation（見該模組說明）。
    """
    pattern = os.path.join(results_dir, "device_bench_*.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"在 '{results_dir}' 找不到任何 device_bench_*.json。")

    loaded: List[Dict[str, object]] = []
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"無法讀取 '{path}': {exc}") from exc
        loaded.append(payload)

    compatibility.assert_comparable(loaded)
    return loaded


def _ratio(value: Optional[float], base: Optional[float], inverse: bool) -> Optional[float]:
    if value in (None, "") or base in (None, "", 0):
        return None
    try:
        numeric, base_numeric = float(value), float(base)
    except (TypeError, ValueError):
        return None
    if base_numeric == 0:
        return None
    ratio = base_numeric / numeric if inverse else numeric / base_numeric
    return round(ratio, 3)


def build_comparison(
    results: List[Dict[str, object]], baseline_tag: Optional[str],
) -> Dict[str, object]:
    """建立對照表；``baseline_tag`` 未指定時取 trials/day 最高者為基準。"""
    rows = [report.build_flat_row(payload) for payload in results]
    by_tag = {str(row["tag"]): row for row in rows}

    if baseline_tag is None:
        ranked = [r for r in rows if r.get("trials_per_day") is not None]
        baseline_tag = str(max(
            ranked, key=lambda r: float(r["trials_per_day"]),
        )["tag"]) if ranked else str(rows[0]["tag"])

    if baseline_tag not in by_tag:
        raise ValueError(
            f"找不到 baseline tag '{baseline_tag}'；可用的有 {sorted(by_tag)}。"
        )
    baseline = by_tag[baseline_tag]

    enriched: List[Dict[str, object]] = []
    for row in rows:
        record = dict(row)
        for column in _RATIO_COLUMNS:
            record[f"{column}_x"] = _ratio(row.get(column), baseline.get(column), inverse=False)
        for column in _INVERSE_RATIO_COLUMNS:
            record[f"{column}_x"] = _ratio(row.get(column), baseline.get(column), inverse=True)
        enriched.append(record)

    return {
        "baseline_tag": baseline_tag,
        "rows": enriched,
        "shape_key": compatibility.assert_comparable(results),
    }


def render_comparison_markdown(comparison: Dict[str, object]) -> str:
    baseline_tag = comparison["baseline_tag"]
    rows: List[Dict[str, object]] = comparison["rows"]  # type: ignore[assignment]

    def table(headers: List[str], keys: List[str]) -> str:
        lines = ["| " + " | ".join(headers) + " |",
                 "|" + "|".join(["---"] * len(headers)) + "|"]
        for row in rows:
            lines.append("| " + " | ".join(
                "-" if row.get(k) is None else str(row.get(k)) for k in keys
            ) + " |")
        return "\n".join(lines)

    shape_key = comparison.get("shape_key", {})
    return "\n".join([
        f"# Device Bench 跨機對照（{spec.SPEC_VERSION}）",
        "",
        f"Baseline：**{baseline_tag}**（所有 `×` 欄位皆相對於它；>1 代表更快／更強）",
        "",
        "## 本表比較的是什麼",
        "",
        compatibility.format_shape_key(shape_key),
        "",
        "> 以上欄位在所有機器上完全一致才會產出本表——它們決定 observation 寬度與網路",
        "> 輸入維度，不同即代表量到的不是同一件事。`merge.py` 會在不一致時拒絕彙整。",
        "",
        "## 決策數字",
        "",
        table(
            ["機器", "trials/day", "×", "單條 trial 小時", "×", "最佳 cell", "GPU 判定"],
            ["tag", "trials_per_day", "trials_per_day_x",
             "single_trial_hours", "single_trial_hours_x", "best_l3_cell", "gpu_verdict"],
        ),
        "",
        "> `trials/day` 是產能（campaign 推進速度），`單條 trial 小時` 是延遲（實驗回饋週期）。",
        "> 兩者可以指向不同機器——一台單條慢但並行度高的機器，產能仍可能勝出。",
        "",
        "## 規模與並行",
        "",
        table(
            ["機器", "CPU", "虛擬化", "核心", "RAM GB", "GPU", "VRAM GB",
             "最佳 N", "knee N", "peak agg fps", "×", "峰值 RSS GB"],
            ["tag", "cpu_model", "virtualization", "logical_cores", "total_ram_gb",
             "gpu_name", "gpu_vram_gb", "best_concurrency", "knee_concurrency",
             "peak_aggregate_fps", "peak_aggregate_fps_x", "peak_rss_gb_at_best"],
        ),
        "",
        "## 單條速度拆解",
        "",
        table(
            ["機器", "env-only fps", "×", "µs/step", "最佳 L3 fps", "×",
             "pandas 佔比下界%", "上界%"],
            ["tag", "env_only_fps", "env_only_fps_x", "env_us_per_step",
             "best_l3_fps", "best_l3_fps_x",
             "pandas_share_lower_pct", "pandas_share_upper_pct"],
        ),
        "",
        "## L1 硬體量尺（跨 SPEC_VERSION 可比）",
        "",
        table(
            ["機器", "fwd b1 µs", "×", "fwd b2048 µs", "×", "matmul 1024 GFLOPS", "×"],
            ["tag", "fwd_b1_us_best", "fwd_b1_us_best_x",
             "fwd_b2048_us_best", "fwd_b2048_us_best_x",
             "matmul_1024_gflops_best", "matmul_1024_gflops_best_x"],
        ),
        "",
        "> 只有本節與專案程式碼解耦，可與未來任何版本的量測直接比較；",
        "> 其餘章節僅在同一 SPEC_VERSION 內有效。",
        "",
    ]) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="彙整多台機器的 device bench 結果。")
    parser.add_argument(
        "--results-dir", default=os.path.join(_REPO_ROOT, "bench_out", "results"),
        help="存放各機 device_bench_*.json 的目錄。",
    )
    parser.add_argument(
        "--baseline", default=None,
        help="作為 1.00× 基準的機器 tag；省略時取 trials/day 最高者。",
    )
    args = parser.parse_args(argv)

    # 可比性失敗是預期中的使用者錯誤（某台機器跑錯分支/模式），不是程式缺陷——
    # 印出可讀訊息並以非零碼結束，而不是丟一整串 traceback。
    try:
        results = load_results(args.results_dir)
        comparison = build_comparison(results, args.baseline)
    except (FileNotFoundError, ValueError) as exc:
        print(f"彙整中止：{exc}", file=sys.stderr)
        return 1

    md_path = os.path.join(args.results_dir, "device_bench_comparison.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_comparison_markdown(comparison))

    rows: List[Dict[str, object]] = comparison["rows"]  # type: ignore[assignment]
    columns = list(report.TSV_COLUMNS) + [
        c for c in rows[0] if c.endswith("_x")
    ]
    tsv_path = os.path.join(args.results_dir, "device_bench_comparison.tsv")
    with open(tsv_path, "w", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in rows:
            fh.write("\t".join(
                "" if row.get(c) is None else str(row.get(c)) for c in columns
            ) + "\n")

    print(f"baseline: {comparison['baseline_tag']}")
    print(f"markdown: {md_path}")
    print(f"tsv:      {tsv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
