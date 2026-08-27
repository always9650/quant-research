"""L2 env.step 量測 —— 純環境迴圈的速度與成本歸屬。

本層剝掉神經網路，只跑 ``env.step()``：它是 rollout 的下限成本，且完全落在單一
Python 執行緒上，任何 GPU 或多核心都幫不上忙。若這裡就是瓶頸，加機器的邊際效益
會遠低於優化 env 本身。

成本歸屬用 ``cProfile`` 依「函式所屬檔案」分桶，好處是**完全不需要改動 env 程式碼**。
代價是 profiler 本身有 overhead，所以絕對時間取自無 instrumentation 的乾淨迴圈，
profiler 只用來取相對佔比——兩者分開回報，不混用。
"""

from __future__ import annotations

import cProfile
import pstats
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from modules.make_env import make_env
from modules.params import Hyperparameters

_WARMUP_STEPS = 500
_BUCKET_RULES: Tuple[Tuple[str, str], ...] = (
    ("modules/env/", "env_core"),
    ("modules/broker", "broker"),
    ("modules/account", "account"),
    ("modules/feedback/", "feedback"),
    ("modules/action_masks", "action_masks"),
    ("modules/trading_rules", "trading_rules"),
    ("modules/performance_metrics", "performance_metrics"),
    ("modules/", "modules_other"),
    ("pandas/", "pandas"),
    ("numpy/", "numpy"),
)


def build_bench_env(hp: Hyperparameters, datas: Dict[str, Any]):
    """建立單一 benchmark 環境。

    ``drop_column`` 固定為空：合成資料的欄位由 processor 定義動態產生，
    不保證包含特定 profile 想 drop 的欄位（見 ``spec.FIT_MODEL`` 的說明）。
    """
    if not datas:
        raise ValueError("datas 為空——請確認合成資料集已產生且日期切分有涵蓋訓練區間。")
    env_fn = make_env(
        datas=datas,
        mode="train",
        hp=hp,
        trainer=None,
        config={"drop_column": []},
    )
    return env_fn()


def _step_driver(env, core, rng: np.random.Generator) -> None:
    """走一步：從 action mask 中均勻取一個合法動作。

    以 mask 取樣而非固定動作，是為了讓 broker / feedback 的分支被實際走到——
    否則量到的會是一條永遠 hold 的退化路徑。
    """
    mask = np.asarray(core.action_masks(), dtype=bool)
    valid = np.flatnonzero(mask[:3])
    action = int(valid[rng.integers(len(valid))]) if valid.size else 2
    _, _, terminated, truncated, _ = env.step(np.array([action]))
    if terminated or truncated:
        env.reset()


def _run_steps(env, core, rng: np.random.Generator, n_steps: int) -> None:
    for _ in range(n_steps):
        _step_driver(env, core, rng)


def _bucket_for(filename: str) -> str:
    normalized = filename.replace("\\", "/")
    for needle, bucket in _BUCKET_RULES:
        if needle in normalized:
            return bucket
    if "<built-in>" in normalized or normalized == "~":
        return "builtin"
    return "other"


_PANDAS_ENTRY_POINTS: Tuple[Tuple[str, str, str], ...] = (
    ("indexing.py", "__getitem__", "iloc_getitem"),
    ("frame.py", "__getitem__", "frame_getitem"),
    ("series.py", "__getitem__", "series_getitem"),
    ("managers.py", "fast_xs", "fast_xs"),
)


def _profile_attribution(
    env, core, rng: np.random.Generator, n_steps: int, top_n: int = 20,
) -> Dict[str, object]:
    """以 cProfile 取得成本歸屬。

    回報三種資訊，用途各異：

    ``bucket_share_pct``
        依檔案分桶的 tottime 佔比。**這是上界**——cProfile 對每次函式呼叫收固定
        overhead，而 pandas 的呼叫堆疊極深，佔比會被系統性高估。
    ``top_functions``
        逐函式明細，附每步呼叫次數。
    ``pandas_calls_per_step``
        pandas 進入點的每步呼叫次數。搭配 L1 量到的單次成本即可算出**下界**
        （見 ``report.reconcile_pandas_share``），與上界一起框出真實區間。
    """
    profiler = cProfile.Profile()
    profiler.enable()
    _run_steps(env, core, rng, n_steps)
    profiler.disable()

    stats = pstats.Stats(profiler)
    buckets: Dict[str, float] = {}
    entries: List[Tuple[float, str, int]] = []
    entry_calls: Dict[str, int] = {}
    total_tottime = 0.0

    for (filename, lineno, funcname), (ncalls, _, tottime, _, _) in stats.stats.items():
        total_tottime += tottime
        bucket = _bucket_for(filename)
        buckets[bucket] = buckets.get(bucket, 0.0) + tottime
        short_name = filename.replace("\\", "/").split("/")[-1]
        entries.append((tottime, f"{short_name}:{lineno}({funcname})", ncalls))

        if bucket == "pandas":
            for file_needle, func_needle, label in _PANDAS_ENTRY_POINTS:
                if short_name == file_needle and funcname == func_needle:
                    entry_calls[label] = entry_calls.get(label, 0) + ncalls

    if total_tottime <= 0:
        raise RuntimeError("cProfile 未取得任何樣本；n_steps 可能太小。")

    shares = {
        name: round(100.0 * value / total_tottime, 2)
        for name, value in sorted(buckets.items(), key=lambda kv: -kv[1])
    }
    entries.sort(key=lambda item: -item[0])
    top = [
        {
            "function": name,
            "share_pct": round(100.0 * value / total_tottime, 2),
            "calls_per_step": round(ncalls / n_steps, 2),
        }
        for value, name, ncalls in entries[:top_n]
    ]
    return {
        "profile_steps": n_steps,
        "bucket_share_pct": shares,
        "pandas_calls_per_step": {
            label: round(count / n_steps, 2) for label, count in sorted(entry_calls.items())
        },
        "top_functions": top,
    }


def run_env_bench(
    hp: Hyperparameters,
    datas: Dict[str, Any],
    n_steps: int,
    seed: int = 0,
    profile_steps: int | None = None,
) -> Dict[str, object]:
    """量測純 env 迴圈速度並取得成本歸屬。

    Returns
    -------
    dict
        ``clean``  —— 無 instrumentation 的絕對速度（可跨機比較）
        ``attribution`` —— cProfile 相對佔比（同一機器內判斷瓶頸用）
    """
    if n_steps < 1000:
        raise ValueError(f"n_steps ({n_steps}) 太小，量測噪音會蓋過訊號。")

    env = build_bench_env(hp, datas)
    core = env.unwrapped
    if not hasattr(core, "action_masks"):
        raise RuntimeError(
            "環境未提供 action_masks()；MaskablePPO 路徑的量測前提不成立。"
        )

    env.reset()
    rng = np.random.default_rng(seed)
    _run_steps(env, core, rng, _WARMUP_STEPS)

    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    _run_steps(env, core, rng, n_steps)
    elapsed = time.perf_counter() - start

    attribution = _profile_attribution(
        env, core, np.random.default_rng(seed),
        profile_steps if profile_steps else max(2_000, n_steps // 5),
    )

    return {
        "clean": {
            "n_steps": n_steps,
            "elapsed_s": round(elapsed, 4),
            "steps_per_s": round(n_steps / elapsed, 1),
            "us_per_step": round(elapsed * 1e6 / n_steps, 2),
        },
        "attribution": attribution,
    }
