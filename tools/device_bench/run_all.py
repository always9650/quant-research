"""Device Bench 主入口 —— 一台機器跑一次，產出可跨機比較的完整結果。

用法
----
    uv run python tools/device_bench/run_all.py --tag host-mac-a
    uv run python tools/device_bench/run_all.py --tag host-cuda
    uv run python tools/device_bench/run_all.py --tag newbox --quick --skip l4

一切輸出都落在 ``--out-dir``（預設 ``bench_out/``）之下，包含合成資料集。
本工具**不會**讀寫 ``Datas/`` / ``logs/`` / ``runs/`` / ``saved_models/``，
因此可以與進行中的 campaign 同機併行而不互相干擾（但會搶 CPU，量測時請避免）。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.device_bench import (  # noqa: E402  (需先修正 sys.path)
    env_bench,
    fingerprint as fingerprint_mod,
    micro,
    parallel_bench,
    report,
    spec,
    synth_data,
    train_bench,
)

_ALL_LAYERS = ("l1", "l2", "l3", "l4")


def _parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="跨設備效能量測：L1 微基準 / L2 env.step / L3 端到端 fps / L4 並行吞吐。",
    )
    parser.add_argument(
        "--tag", required=True,
        help="機器代號，用於結果檔名與跨機彙整（例：host-mac-a / host-mac-b / host-cuda）。",
    )
    parser.add_argument(
        "--out-dir", default=os.path.join(_REPO_ROOT, "bench_out"),
        help="所有產物的根目錄（預設 bench_out/）。絕不可指向 Datas/。",
    )
    parser.add_argument(
        "--skip", nargs="*", default=[], choices=list(_ALL_LAYERS),
        help="略過指定層級，例如 --skip l3 l4（只跑硬體與 env 量測，數分鐘完成）。",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="L3 使用較短的兩點長度。quick 結果只能與 quick 結果比較。",
    )
    parser.add_argument(
        "--l2-steps", type=int, default=spec.L2_STEPS,
        help=f"L2 量測步數（預設 {spec.L2_STEPS}）。",
    )
    parser.add_argument(
        "--l4-concurrency", nargs="*", type=int, default=None,
        help="覆寫 L4 並行度階梯（預設 %s）。超過邏輯核心數的值會自動裁掉。"
             % (list(spec.L4_CONCURRENCY),),
    )
    parser.add_argument(
        "--regen-data", action="store_true",
        help="強制重新產生合成資料集（規格變更後使用）。",
    )
    return parser.parse_args(argv)


def _log(message: str) -> None:
    print(f"[device_bench] {message}", flush=True)


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv)
    skip = set(args.skip)
    out_dir = os.path.abspath(args.out_dir)
    data_dir = os.path.join(out_dir, "data")
    started = time.time()

    result: Dict[str, object] = {
        "spec": spec.spec_summary(),
        "fingerprint": fingerprint_mod.collect_fingerprint(args.tag),
    }
    _log(f"機器：{result['fingerprint'].get('cpu_model')} "  # type: ignore[union-attr]
         f"/ 虛擬化：{result['fingerprint'].get('virtualization')}")  # type: ignore[union-attr]

    # ── 資料集 ────────────────────────────────────────────────────────────────
    hp = spec.build_bench_hp(datapath=data_dir, out_dir=out_dir)
    dataset = synth_data.ensure_synth_dataset(
        data_dir=data_dir, hp=hp, force=args.regen_data,
    )
    result["dataset"] = dataset
    _log(f"合成資料集：{dataset['n_bars']} bars × {dataset['n_columns']} cols "
         f"({'新產生' if dataset['regenerated'] else '重用既有'})")

    from modules.load_data import DataLoader  # 延後匯入：先確保資料已就位

    loaded = DataLoader(hp).prepare_all_data(hp.symbols)
    if not loaded.train_datas:
        raise RuntimeError(
            "訓練資料為空——請確認 spec 的 train_end_date 落在合成資料的日期範圍內。"
        )
    # observation 寬度 = 特徵數 + BaseTradingEnv._POSITION_STATE_DIMS（position_flag / unrealized_pnl_pct）
    input_dim = int(dataset["n_features"]) + 2

    # ── L1 ────────────────────────────────────────────────────────────────────
    if "l1" not in skip:
        _log("L1 微基準…")
        result["l1_micro"] = micro.run_micro(input_dim=int(input_dim))
        pandas_probe = result["l1_micro"]["pandas_vs_numpy"]  # type: ignore[index]
        _log(f"  pandas iloc row {pandas_probe['pandas_iloc_row_us']:.2f} µs "
             f"（numpy 的 {pandas_probe['ratio_row_pandas_over_numpy']:.0f}×）")

    # ── L2 ────────────────────────────────────────────────────────────────────
    env_fps = 1000.0
    if "l2" not in skip:
        _log(f"L2 env.step（{args.l2_steps} steps）…")
        result["l2_env"] = env_bench.run_env_bench(
            hp, loaded.train_datas, n_steps=args.l2_steps,
        )
        env_fps = float(result["l2_env"]["clean"]["steps_per_s"])  # type: ignore[index]
        _log(f"  env-only {env_fps:.0f} steps/s")
        if "l1_micro" in result:
            result["pandas_reconciliation"] = report.reconcile_pandas_share(
                result["l1_micro"], result["l2_env"],  # type: ignore[arg-type]
            )

    # ── L3 ────────────────────────────────────────────────────────────────────
    if "l3" not in skip:
        _log("L3 端到端 fps 矩陣（每個 cell 跑兩點斜率，耗時較長）…")
        result["l3_train"] = train_bench.run_train_bench(
            repo_root=_REPO_ROOT, data_dir=data_dir, out_dir=out_dir,
            reference_fps=env_fps, quick=args.quick,
        )
        result["gpu_verdict"] = report.derive_gpu_verdict(result)
        for name, cell in result["l3_train"]["cells"].items():  # type: ignore[index]
            status = f"{cell['fps']} fps" if cell.get("ok") else f"FAIL@{cell.get('stage')}"
            _log(f"  {name}: {status}")

    # ── L4 ────────────────────────────────────────────────────────────────────
    if "l4" not in skip and "l3" not in skip:
        best = result["l3_train"].get("best_cell")  # type: ignore[union-attr]
        if best is None:
            _log("L4 略過：L3 沒有成功的 cell 可作為基準。")
        else:
            best_name, best_fps = best
            best_cell = result["l3_train"]["cells"][best_name]  # type: ignore[index]
            _log(f"L4 並行吞吐（以 {best_name} 為基準，threads=1）…")
            result["l4_parallel"] = parallel_bench.run_parallel_bench(
                repo_root=_REPO_ROOT, data_dir=data_dir, out_dir=out_dir,
                force_cpu=bool(best_cell["force_cpu"]),
                startup_s=float(best_cell["startup_s"]),
                single_fps_hint=float(best_fps),
                logical_cores=result["fingerprint"].get("logical_cores"),  # type: ignore[union-attr]
                timesteps=spec.L4_TIMESTEPS_QUICK if args.quick else spec.L4_TIMESTEPS,
                concurrency=args.l4_concurrency or spec.L4_CONCURRENCY,
            )
            _log(f"  最佳並行度 N={result['l4_parallel'].get('best_concurrency')}，"  # type: ignore[union-attr]
                 f"peak {result['l4_parallel'].get('peak_aggregate_fps')} fps")  # type: ignore[union-attr]

    result["decision_metrics"] = report.derive_decision_metrics(result)
    result["elapsed_total_s"] = round(time.time() - started, 1)

    paths = report.write_outputs(result, out_dir, args.tag)
    _log(f"完成（{result['elapsed_total_s']}s）")
    for kind, path in paths.items():
        _log(f"  {kind}: {path}")

    decisions = result["decision_metrics"]
    _log(f"→ trials/day = {decisions.get('trials_per_day')}"  # type: ignore[union-attr]
         f" / 單條 trial {decisions.get('single_trial_hours')} 小時")  # type: ignore[union-attr]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
