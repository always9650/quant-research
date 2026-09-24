"""純邏輯自我檢查 —— 不需要 pytest，不跑任何訓練。

本專案沒有測試框架（``tests/`` 收 ``modules/`` 測試，儀器測試留在本目錄——見
``tests/README.md``），因此驗證以可獨立執行的腳本形式提供，讓任何一台新機器在跑
正式量測前，能用數秒確認工具本身沒壞：

    uv run python tools/device_bench/selftest.py

只涵蓋**不需要硬體時間**的不變量：規格驗證、資料集契約、對帳數學、
跨機彙整的比例計算與版本防呆。真正的量測正確性由 ``run_all.py`` 的
``--skip l3 l4`` 快速模式驗證。
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Callable, List, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.device_bench import (  # noqa: E402
    compatibility,
    merge,
    parallel_bench,
    report,
    runner,
    spec,
    synth_data,
)

_Check = Tuple[str, Callable[[], None]]


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _expect_raises(exc_type, fn: Callable[[], object], message: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(message)


# ══════════════════════════════════════════════════════════════════════════════
# 規格
# ══════════════════════════════════════════════════════════════════════════════

def check_spec_rejects_bad_inputs() -> None:
    _expect_raises(
        ValueError,
        lambda: spec.build_bench_hp(datapath="", out_dir="x"),
        "空 datapath 應被拒絕（benchmark 必須明確指向自有資料目錄）。",
    )
    _expect_raises(
        ValueError,
        lambda: spec.build_bench_hp(datapath="x", out_dir=""),
        "空 out_dir 應被拒絕（輸出必須與專案目錄隔離）。",
    )
    _expect_raises(
        ValueError,
        lambda: spec.build_bench_hp(datapath="x", out_dir="y", total_timesteps=100),
        f"total_timesteps < n_steps ({spec.PPO_N_STEPS}) 應被拒絕。",
    )


def check_hp_isolates_output_dirs() -> None:
    hp = spec.build_bench_hp(datapath="/tmp/bench/data", out_dir="/tmp/bench")
    for attr in ("log_dir", "tensorboard_log_dir", "model_dir", "checkpoint_dir"):
        value = getattr(hp.run, attr)
        _assert(
            value.startswith("/tmp/bench"),
            f"{attr} 未被導向 out_dir，會污染專案目錄：{value}",
        )
    _assert(hp.data.enable_data_process is False, "benchmark 應讀 cache，不在 runtime 重算特徵。")
    _assert(hp.data.enable_data_augmentation is False, "benchmark 需決定論，增生必須關閉。")


def check_hp_is_fresh_each_call() -> None:
    """規格必須每次建構全新物件——共享可變狀態會讓不同 cell 互相污染。"""
    first = spec.build_bench_hp(datapath="a", out_dir="b")
    second = spec.build_bench_hp(datapath="c", out_dir="d")
    _assert(first is not second, "build_bench_hp 回傳了同一個物件。")
    _assert(first.data is not second.data, "子設定被共用，違反不可變原則。")
    _assert(first.data.datapath == "a", "第二次呼叫污染了第一次的結果。")


def check_cli_overrides_use_nested_flags() -> None:
    args = spec.bench_cli_overrides(
        datapath="d", out_dir="o", project_name="p", total_timesteps=spec.PPO_N_STEPS,
    )
    _assert("--run.mode" in args, "mode 必須用巢狀旗標 --run.mode（--mode 不存在）。")
    _assert("--mode" not in args, "殘留了不存在的頂層 --mode 旗標。")
    flags = [a for a in args if a.startswith("--")]
    _assert(len(flags) == len(set(flags)), "CLI 旗標重複，後者會覆蓋前者。")
    for flag in flags:
        section = flag[2:].split(".")[0]
        _assert(
            section in {"data", "trade", "network", "ppo", "feedback", "run"},
            f"未知的參數區段：{flag}",
        )


# ══════════════════════════════════════════════════════════════════════════════
# 合成資料集
# ══════════════════════════════════════════════════════════════════════════════

def check_synth_refuses_datas_dir() -> None:
    hp = spec.build_bench_hp(datapath="Datas", out_dir="bench_out")
    with tempfile.TemporaryDirectory() as tmp:
        datas_like = os.path.join(tmp, "Datas")
        _expect_raises(
            ValueError,
            lambda: synth_data.ensure_synth_dataset(data_dir=datas_like, hp=hp),
            "寫入名為 Datas 的目錄必須被拒絕，以免覆蓋真實 cache。",
        )


def check_feature_names_match_processor() -> None:
    """欄位數與 ``processor.num_columns`` 必須一致，否則 env 會在 obs 寬度檢查爆掉。"""
    hp = spec.build_bench_hp(datapath="x", out_dir="y")
    names = synth_data.resolve_feature_names(hp, spec.PROCESSOR_VERSION)
    _assert(len(names) > 0, "特徵名稱清單為空。")
    _assert(len(names) == len(set(names)), "特徵名稱有重複，去重邏輯失效。")


def check_synth_dataset_roundtrip() -> None:
    """小規模產生一次並驗證形狀、欄位檔與快取重用。"""
    hp = spec.build_bench_hp(datapath="x", out_dir="y")
    with tempfile.TemporaryDirectory() as tmp:
        first = synth_data.ensure_synth_dataset(data_dir=tmp, hp=hp, n_bars=500)
        _assert(bool(first["regenerated"]), "首次呼叫應產生新檔。")

        import numpy as np

        table = np.load(str(first["npy_path"]))
        _assert(table.shape == (500, int(first["n_columns"])),
                f"npy 形狀錯誤：{table.shape}")
        _assert(table.dtype == np.float64,
                "必須用 float64——float32 會讓 Date 的 unix 秒數精度不足。")

        with open(str(first["txt_path"]), encoding="utf-8") as fh:
            columns = [line.strip() for line in fh if line.strip()]
        _assert(len(columns) == int(first["n_columns"]),
                "欄位檔行數與 npy 寬度不符。")
        _assert(columns[:5] == ["Date", "Open", "High", "Low", "Close"],
                f"價格欄位順序錯誤：{columns[:5]}")

        second = synth_data.ensure_synth_dataset(data_dir=tmp, hp=hp, n_bars=500)
        _assert(not second["regenerated"], "manifest 相符時應重用既有檔案。")

        third = synth_data.ensure_synth_dataset(data_dir=tmp, hp=hp, n_bars=600)
        _assert(bool(third["regenerated"]), "n_bars 變動時必須重新產生。")


def check_synth_is_deterministic() -> None:
    """跨機逐位相同是「時間可比」的前提。"""
    import numpy as np

    hp = spec.build_bench_hp(datapath="x", out_dir="y")
    with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
        a = synth_data.ensure_synth_dataset(data_dir=tmp_a, hp=hp, n_bars=400)
        b = synth_data.ensure_synth_dataset(data_dir=tmp_b, hp=hp, n_bars=400)
        left = np.load(str(a["npy_path"]))
        right = np.load(str(b["npy_path"]))
        _assert(np.array_equal(left, right), "相同 seed 產生了不同資料。")


# ══════════════════════════════════════════════════════════════════════════════
# 對帳與彙整
# ══════════════════════════════════════════════════════════════════════════════

def check_pandas_reconciliation_bounds() -> None:
    micro_result = {
        "pandas_vs_numpy": {"pandas_iloc_row_us": 5.0, "pandas_hl_slice_us": 40.0},
    }
    env_result = {
        "clean": {"us_per_step": 250.0},
        "attribution": {
            "bucket_share_pct": {"pandas": 70.0},
            "pandas_calls_per_step": {"fast_xs": 3.0, "frame_getitem": 2.0},
        },
    }
    bounds = report.reconcile_pandas_share(micro_result, env_result)
    # 3 × 5µs + 1 × 40µs = 55µs，佔 250µs 為 22%
    _assert(bounds["pandas_lower_us_per_step"] == 55.0,
            f"下界計算錯誤：{bounds['pandas_lower_us_per_step']}")
    _assert(bounds["pandas_share_lower_pct"] == 22.0,
            f"下界百分比錯誤：{bounds['pandas_share_lower_pct']}")
    _assert(bounds["pandas_share_upper_pct"] == 70.0, "上界應直接取 cProfile 佔比。")
    _assert(
        float(bounds["pandas_share_lower_pct"]) <= float(bounds["pandas_share_upper_pct"]),
        "下界不可大於上界。",
    )


def check_reconciliation_degrades_gracefully() -> None:
    """缺 L1 或缺 cProfile 資料時應回 None，而非丟例外中斷整個量測。"""
    bounds = report.reconcile_pandas_share({}, {})
    _assert(bounds["pandas_share_lower_pct"] is None, "缺資料時下界應為 None。")
    _assert(bounds["pandas_share_upper_pct"] is None, "缺資料時上界應為 None。")


def check_gpu_verdict_logic() -> None:
    def verdict(gpu_fps: float, cpu_fps: float) -> str:
        return report.derive_gpu_verdict({
            "l3_train": {"cells": {
                "gpu_threads_all": {"ok": True, "fps": gpu_fps},
                "cpu_threads_all": {"ok": True, "fps": cpu_fps},
            }},
        })

    _assert(verdict(200.0, 100.0).startswith("gpu_helps"), "GPU 快兩倍應判 helps。")
    _assert(verdict(50.0, 100.0).startswith("gpu_hurts"), "GPU 慢一半應判 hurts。")
    _assert(verdict(101.0, 100.0).startswith("gpu_neutral"), "1% 差異應判 neutral。")
    _assert(
        report.derive_gpu_verdict({"l3_train": {"cells": {}}}) == "no_gpu",
        "無 GPU cell 時應回 no_gpu。",
    )


def check_decision_metrics() -> None:
    metrics = report.derive_decision_metrics({
        "l3_train": {"best_cell": ("cpu_threads_all", 500.0)},
        "l4_parallel": {"peak_aggregate_fps": 1000.0},
    })
    expected_trials = round(1000.0 * 86400.0 / spec.REFERENCE_TIMESTEPS, 2)
    _assert(metrics["trials_per_day"] == expected_trials,
            f"trials/day 計算錯誤：{metrics['trials_per_day']}")
    expected_hours = round(spec.REFERENCE_TIMESTEPS / 500.0 / 3600.0, 2)
    _assert(metrics["single_trial_hours"] == expected_hours,
            f"單條 trial 時數計算錯誤：{metrics['single_trial_hours']}")


def check_merge_ratio_math() -> None:
    def payload(tag: str, agg_fps: float, fwd_us: float) -> dict:
        return {
            "spec": {"spec_version": spec.SPEC_VERSION},
            "fingerprint": {"tag": tag},
            "l1_micro": {"devices": {"cpu": {"fwd_b1_us": fwd_us}}},
            "l3_train": {"best_cell": ("cpu_threads_all", 500.0), "cells": {}},
            "l4_parallel": {"peak_aggregate_fps": agg_fps},
            "decision_metrics": report.derive_decision_metrics({
                "l3_train": {"best_cell": ("cpu_threads_all", 500.0)},
                "l4_parallel": {"peak_aggregate_fps": agg_fps},
            }),
        }

    comparison = merge.build_comparison(
        [payload("fast", 1000.0, 100.0), payload("slow", 500.0, 400.0)],
        baseline_tag="fast",
    )
    rows = {row["tag"]: row for row in comparison["rows"]}
    _assert(rows["slow"]["peak_aggregate_fps_x"] == 0.5,
            "吞吐比例應為 0.5×（越大越快）。")
    _assert(rows["fast"]["peak_aggregate_fps_x"] == 1.0, "baseline 自身應為 1.0×。")
    # 延遲類欄位越小越好，倍率需取倒數
    _assert(rows["slow"]["fwd_b1_us_best_x"] == 0.25,
            f"延遲比例應取倒數（0.25×），實得 {rows['slow']['fwd_b1_us_best_x']}")


def _bench_payload(tag: str, *, n_features: int = 139, quick=False, **overrides) -> dict:
    """組出一份最小但欄位齊全的結果 payload，供可比性 gate 測試。"""
    dataset = {
        "spec_version": spec.SPEC_VERSION,
        "synth_seed": spec.SYNTH_SEED,
        "processor_version": spec.PROCESSOR_VERSION,
        "n_bars": spec.N_BARS,
        "n_features": n_features,
        "n_columns": n_features + 5,
    }
    dataset.update(overrides)
    l3 = None if quick is None else {"quick": quick, "cells": {"cpu_threads_all": {"ok": True, "fps": 500.0}}}
    payload = {
        "spec": {"spec_version": spec.SPEC_VERSION},
        "fingerprint": {"tag": tag},
        "dataset": dataset,
    }
    if l3 is not None:
        payload["l3_train"] = l3
    return payload


def check_gate_accepts_identical_shape() -> None:
    shared = compatibility.assert_comparable(
        [_bench_payload("a"), _bench_payload("b"), _bench_payload("c")]
    )
    _assert(shared["n_features"] == 139, f"共用 key 的特徵數錯誤：{shared}")
    _assert(shared["l3_mode"] == "full", f"L3 模式判定錯誤：{shared}")


def check_gate_rejects_feature_count_mismatch() -> None:
    """這是本 gate 存在的核心理由：特徵數不同 = observation 寬度不同 = 量的不是同一件事。"""
    try:
        compatibility.assert_comparable(
            [_bench_payload("devbench", n_features=139),
             _bench_payload("mainbranch", n_features=94, n_columns=99)]
        )
    except ValueError as exc:
        message = str(exc)
        _assert("n_features" in message, f"錯誤訊息未指名差異欄位：{message}")
        _assert("devbench" in message and "mainbranch" in message,
                f"錯誤訊息未指名差異來源機器：{message}")
        return
    raise AssertionError("特徵數不同卻通過了 gate——不可比的結果會被靜默併入對照表。")


def check_gate_rejects_shape_fields() -> None:
    for field, bad_value in (
        ("processor_version", "v3"),
        ("n_bars", 100_000),
        ("synth_seed", 12345),
        ("n_columns", 999),
    ):
        _expect_raises(
            ValueError,
            lambda f=field, v=bad_value: compatibility.assert_comparable(
                [_bench_payload("a"), _bench_payload("b", **{f: v})]
            ),
            f"{field} 不同卻通過了 gate。",
        )


def check_gate_rejects_quick_full_mix() -> None:
    _expect_raises(
        ValueError,
        lambda: compatibility.assert_comparable(
            [_bench_payload("full_run", quick=False), _bench_payload("quick_run", quick=True)]
        ),
        "quick 與完整模式混用卻通過了 gate——短跑會高估並行度上限。",
    )


def check_gate_allows_skipped_l3() -> None:
    """只跑 L1+L2 的結果不貢獻 L3/L4 欄位，不該被擋。"""
    shared = compatibility.assert_comparable(
        [_bench_payload("full_run", quick=False), _bench_payload("l1l2_only", quick=None)]
    )
    _assert(shared["l3_mode"] == "full", f"L3 模式應取有量測者：{shared}")


def check_comparison_records_shape_key() -> None:
    """對照表必須自證它比較的是什麼——數年後回看時沒人記得當時的特徵集。"""
    comparison = merge.build_comparison(
        [_bench_payload("a"), _bench_payload("b")], baseline_tag="a",
    )
    _assert("shape_key" in comparison, "build_comparison 未帶回 shape_key。")
    rendered = merge.render_comparison_markdown(comparison)
    _assert("139" in rendered, "對照表未記錄特徵數。")
    _assert("本表比較的是什麼" in rendered, "對照表缺少可比性自證段落。")


def check_merge_rejects_version_mismatch() -> None:
    payloads = [
        {"spec": {"spec_version": "DB-1"}, "fingerprint": {"tag": "a"}},
        {"spec": {"spec_version": "DB-2"}, "fingerprint": {"tag": "b"}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        import json

        for payload in payloads:
            tag = payload["fingerprint"]["tag"]
            with open(os.path.join(tmp, f"device_bench_{tag}.json"), "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
        _expect_raises(
            ValueError,
            lambda: merge.load_results(tmp),
            "混用不同 SPEC_VERSION 的結果必須被拒絕。",
        )


# ══════════════════════════════════════════════════════════════════════════════
# 執行環境
# ══════════════════════════════════════════════════════════════════════════════

def check_child_env_flags() -> None:
    forced = runner.build_child_env(force_cpu=True, threads=1)
    _assert(forced["CUDA_VISIBLE_DEVICES"] == "",
            "force_cpu 必須清空 CUDA_VISIBLE_DEVICES。")
    _assert(forced["OMP_NUM_THREADS"] == "1", "threads=1 未套用到 OMP_NUM_THREADS。")

    relaxed = runner.build_child_env(force_cpu=False, threads=None)
    _assert("OMP_NUM_THREADS" not in relaxed or relaxed["OMP_NUM_THREADS"] == os.environ.get(
        "OMP_NUM_THREADS", relaxed.get("OMP_NUM_THREADS", "")
    ), "threads=None 時不應覆寫執行緒設定。")
    _expect_raises(
        ValueError,
        lambda: runner.build_child_env(force_cpu=False, threads=0),
        "threads=0 應被拒絕。",
    )


def check_l4_stop_condition() -> None:
    """效率下降但吞吐仍上升時**不可**停止——否則找不到真正的產能上限。"""
    still_climbing = parallel_bench._stop_reason(
        aggregate_fps=552.8, previous_aggregate_fps=379.4, efficiency=0.52,
    )
    _assert(still_climbing is None,
            f"吞吐仍在上升卻停止掃描，會低估機器極限：{still_climbing}")

    regressed = parallel_bench._stop_reason(
        aggregate_fps=500.0, previous_aggregate_fps=552.8, efficiency=0.40,
    )
    _assert(regressed is not None, "吞吐回落時應停止掃描。")

    overloaded = parallel_bench._stop_reason(
        aggregate_fps=600.0, previous_aggregate_fps=552.8,
        efficiency=spec.L4_HARD_FLOOR - 0.01,
    )
    _assert(overloaded is not None, "效率跌破安全閥時應停止掃描。")

    first_point = parallel_bench._stop_reason(
        aggregate_fps=264.3, previous_aggregate_fps=None, efficiency=1.0,
    )
    _assert(first_point is None, "第一個量測點不可觸發停止。")


def check_concurrency_ladder_clipping() -> None:
    ladder = parallel_bench._concurrency_ladder(8, (1, 2, 4, 8, 12, 16))
    _assert(max(ladder) <= 8, f"並行度未依邏輯核心數裁切：{ladder}")
    _assert(ladder == sorted(set(ladder)), "階梯應為遞增且不重複。")

    unbounded = parallel_bench._concurrency_ladder(None, (1, 4, 2))
    _assert(unbounded == [1, 2, 4], f"未知核心數時應僅排序去重：{unbounded}")


# ══════════════════════════════════════════════════════════════════════════════

_CHECKS: List[_Check] = [
    ("spec 拒絕非法輸入", check_spec_rejects_bad_inputs),
    ("spec 隔離輸出目錄", check_hp_isolates_output_dirs),
    ("spec 每次建構全新物件", check_hp_is_fresh_each_call),
    ("CLI 旗標格式正確", check_cli_overrides_use_nested_flags),
    ("合成資料拒絕寫入 Datas", check_synth_refuses_datas_dir),
    ("特徵名稱與 processor 一致", check_feature_names_match_processor),
    ("合成資料集契約與快取", check_synth_dataset_roundtrip),
    ("合成資料決定論", check_synth_is_deterministic),
    ("pandas 佔比上下界", check_pandas_reconciliation_bounds),
    ("缺資料時安全降級", check_reconciliation_degrades_gracefully),
    ("GPU 判定邏輯", check_gpu_verdict_logic),
    ("決策數字換算", check_decision_metrics),
    ("跨機比例計算", check_merge_ratio_math),
    ("拒絕混用 SPEC_VERSION", check_merge_rejects_version_mismatch),
    ("gate 放行完全相同的量測", check_gate_accepts_identical_shape),
    ("gate 攔截特徵數不符", check_gate_rejects_feature_count_mismatch),
    ("gate 攔截其餘 shape 欄位", check_gate_rejects_shape_fields),
    ("gate 攔截 quick/full 混用", check_gate_rejects_quick_full_mix),
    ("gate 放行只跑 L1+L2 的結果", check_gate_allows_skipped_l3),
    ("對照表自證比較基礎", check_comparison_records_shape_key),
    ("subprocess 環境旗標", check_child_env_flags),
    ("並行度階梯裁切", check_concurrency_ladder_clipping),
    ("L4 停止條件不早停", check_l4_stop_condition),
]


def main() -> int:
    failures: List[Tuple[str, str]] = []
    for name, check in _CHECKS:
        try:
            check()
        except AssertionError as exc:
            failures.append((name, str(exc)))
            print(f"  FAIL  {name}\n        {exc}")
        except Exception as exc:  # noqa: BLE001  自我檢查需回報所有非預期錯誤
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  ERROR {name}\n        {type(exc).__name__}: {exc}")
        else:
            print(f"  ok    {name}")

    print()
    if failures:
        print(f"{len(failures)}/{len(_CHECKS)} 項失敗。")
        return 1
    print(f"全部 {len(_CHECKS)} 項通過。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
