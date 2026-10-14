"""HH-830 (TWD-DAT-004): E1 multi-seed re-measure -- refit noise floor + fixed pool vs old pool.

Exploratory, inner-val 2019-2024 only (already spent). Frozen design: `../design.md` §5-§7.

Group A (research recipe, `early_stopping='auto'`, `max_iter=200`): 3 pools x seeds 0-19, rank + base.
Group B (HH-783 frozen recipe, `early_stopping=False`, 126 trees): 3 pools x seed 0, plus a
determinism check (old pool, seed 0 vs seed 1 `predict_proba`); if not deterministic, B runs 20 seeds.

Nothing in the selector, labels, folds or accounting changes: stacks are built by HH-790's
`build_stack` and scored by its `run_cfg` (both imported). The seed enters only by replacing
`g2_aprime_overfit.make_hgb` with a copy whose sole difference is `random_state=seed`;
shared code is untouched.

    uv run python autoresearch/hh830_e1_seed_noise/tools/e1_seed_sweep.py --group A --pools old
    uv run python autoresearch/hh830_e1_seed_noise/tools/e1_seed_sweep.py --group A --pools full,lock
    uv run python autoresearch/hh830_e1_seed_noise/tools/e1_seed_sweep.py --group B
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.input_pin import verify_file  # noqa: E402
import tools.tw_xsec.common as common  # noqa: E402
import tools.tw_xsec.g2_aprime_overfit as g2a  # noqa: E402
import tools.tw_xsec.g2_probe as g2_probe  # noqa: E402
from tools.tw_xsec.build_exec import to_panels  # noqa: E402
from tools.tw_xsec.folds import folds  # noqa: E402
from tools.tw_xsec.g0_census import align  # noqa: E402
from tools.tw_xsec.g1_baselines import flags  # noqa: E402

_W = os.path.join(ROOT, "autoresearch", "hh775_pool_fix_displacement", "tools", "e1_aprime_displacement.py")
_spec = importlib.util.spec_from_file_location("e1_aprime_displacement", _W)
hh790 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hh790)

CAMPAIGN = "hh830_e1_seed_noise"
CAMPAIGN_ID = "TWD-DAT-004"
SEEDS = range(20)                       # K3: fixed, no extension after the fact
POOLS = {"old": (), "full": tuple(common.POOL_FIXES), "lock": ("lock_same_track",)}
METRIC = "hold_f0_median_ann_pct_k5_innerval (rank, N=100, model arm, @58.5bps)"
K1_REF = os.path.join(ROOT, "autoresearch", "hh775_pool_fix_displacement", "t0", "e1_old.json")
K1_VALUE = 49.56846104716336
K1_TOL = 0.01
FROZEN_HGB = dict(max_depth=3, learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0,
                  max_iter=126, early_stopping=False)   # configs/forward_freeze/e1_xsec_n100k5.yaml
DATAS = os.path.join(ROOT, "Datas")
OUT_DIR = os.path.join(ROOT, "autoresearch", CAMPAIGN, "t0")


def research_hgb(seed: int):
    """`g2a.make_hgb` verbatim except `random_state=seed`."""
    def make_hgb(leaf: int = 100, iters: int = 200, **kw):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_depth=3, max_iter=iters, learning_rate=0.05, min_samples_leaf=leaf,
            l2_regularization=1.0, random_state=seed, **kw)
    return make_hgb


def frozen_hgb(seed: int):
    def make_hgb(*_a, **_k):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**FROZEN_HGB, random_state=seed)
    return make_hgb


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def code_hash() -> dict:
    """Hash of this tool + the imported HH-790 wrapper + shared code it reaches + HEAD."""
    files = [os.path.abspath(__file__), _W] + [
        os.path.join(ROOT, "tools", "tw_xsec", f) for f in
        ("common.py", "g2_aprime_overfit.py", "g2_probe.py", "g2_meta.py", "folds.py")]
    parts = {os.path.relpath(f, ROOT): sha256_file(f) for f in files}
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    blob = json.dumps(parts, sort_keys=True).encode()
    return {"code_hash": hashlib.sha256(blob).hexdigest(), "code_files": parts, "git_head": head}


def load_inputs() -> tuple:
    """HH-790 `main()` input stage, same pins; Datas/ = local mirror (gated by sync_mirror)."""
    exec_path = os.path.join(DATAS, "tw_xsec_exec.pkl")
    us_path = os.path.join(DATAS, "us_daily.pkl")
    manifest = {"tw_xsec_exec.pkl": verify_file(exec_path, "frozen"),
                "us_daily.pkl": verify_file(us_path, "frozen")}
    us_cache = pd.read_pickle(us_path)
    g2_probe.fetch_us_daily = lambda syms, *a_, **k_: us_cache[list(syms)]
    p = common.load_daily_panels(hh790.START, engine=common.get_engine(), end=hh790.END)
    manifest["tw_daily.bars"] = p.meta["content_sha256"]
    exec_df = pd.read_pickle(exec_path)
    assert "px_last" in exec_df.columns
    p, ex = align(p, to_panels(exec_df))
    ex = common.attach_px_last(ex, p, source=exec_df)
    del exec_df
    unb = flags(p, ex)["unbuyable"]
    V_raw = ex["vw15"].shift(-1) / ex["vwpc"] - 1.0
    W_raw = ex["vwpc"] / ex["vw15"] - 1.0
    return p, ex, unb, V_raw, W_raw, manifest


def windows(dev: pd.DatetimeIndex, part: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.concatenate([dev[getattr(fd, part)] for fd in folds(len(dev))]))


def score(d: dict, cfg: str, make, capture: list | None = None) -> dict:
    """HH-790 `run_cfg` with `make_hgb` swapped; optionally captures inner-val scores."""
    orig_make, orig_fp = g2a.make_hgb, hh790.fit_predict
    g2a.make_hgb = make
    if capture is not None:
        def fp(*a, **k):
            out = orig_fp(*a, **k)
            capture.append(out[1].to_numpy())
            return out
        hh790.fit_predict = fp
    try:
        return hh790.run_cfg(d, cfg)
    finally:
        g2a.make_hgb, hh790.fit_predict = orig_make, orig_fp


def write(rec: dict, name: str) -> None:
    with open(os.path.join(OUT_DIR, name), "w") as fh:
        json.dump(rec, fh, indent=1, ensure_ascii=False, default=str)


def done(name: str, ch: str) -> bool:
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path):
        return False
    with open(path) as fh:
        return json.load(fh).get("code_hash") == ch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=["A", "B"], required=True)
    ap.add_argument("--pools", default="old,full,lock")
    ap.add_argument("--b-seeds", type=int, default=1, help="B group seeds (20 only if P4 non-deterministic)")
    a = ap.parse_args()
    pools = a.pools.split(",")
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    ch = code_hash()
    pv = open(os.path.join(ROOT, "PLATFORM_VERSION")).read().strip()
    p, ex, unb, V_raw, W_raw, manifest = load_inputs()
    print(f"inputs loaded {time.time() - t0:.0f}s  tw_daily {manifest['tw_daily.bars'][:16]}..", flush=True)
    ref = json.load(open(K1_REF))
    old_stack = None
    if a.group == "B" or "old" not in pools:
        old_stack, _ = hh790.build_stack(p, ex, unb, V_raw, W_raw, ())
    for pool in pools:
        d, ok = hh790.build_stack(p, ex, unb, V_raw, W_raw, POOLS[pool])
        if pool == "old":
            old_stack = d
        base = {"campaign_id": CAMPAIGN_ID, "campaign_dir": CAMPAIGN, "pool": pool,
                "fixes": list(POOLS[pool]), "metric": METRIC, "N": hh790.N, "k": g2a.K_TRADE,
                "pool_def": hh790.POOL_DEF, "dev_days": len(d["dev"]), "rows_long": int(len(d["long"])),
                "data_manifest_hash": manifest, "platform_version": pv,
                "assumptions": {"tw_daily_end": hh790.END, "tw_daily_start": hh790.START,
                                "us_source": "pinned Datas/us_daily.pkl (pre-HH-670)",
                                "px_last_source": "exec frame"},
                "code_hash": ch["code_hash"], "code_files": ch["code_files"], "git_head": ch["git_head"]}
        if pool != "old":
            base["pool_change"] = {
                part: {"aprime_pool_mask": hh790.change(ok, old_stack["ok"], windows(old_stack["dev"], part)),
                       "N100_members": hh790.change(d["M"], old_stack["M"], windows(old_stack["dev"], part))}
                for part in ("inner_train", "inner_val")}
        if a.group == "A":
            for s in SEEDS:
                name = f"a_{pool}_s{s:02d}.json"
                if done(name, ch["code_hash"]):
                    continue
                t1 = time.time()
                rk = score(d, "rank", research_hgb(s))
                bs = score(d, "base", research_hgb(s))
                rec = {**base, "group": "A", "recipe": "research (early_stopping=auto, max_iter=200)",
                       "seed": s, "value": round(rk["median"], 4), "value_q1": round(rk["q1"], 4),
                       "rank": rk, "base_check": bs, "elapsed_s": round(time.time() - t1, 1),
                       "timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}
                if pool == "old" and s == 0:
                    k1 = {"value_diff": rk["median"] - K1_VALUE,
                          "per_fold_equal": rk["per_fold"] == ref["rank"]["per_fold"],
                          "base_equal": abs(bs["median"] - ref["base_check"]["median"]) < 1e-9}
                    k1["pass"] = abs(k1["value_diff"]) <= K1_TOL and k1["per_fold_equal"]
                    rec["k1"] = k1
                write(rec, name)
                print(f"A {pool:4s} s{s:02d} rank {rk['median']:+7.2f} (Q1 {rk['q1']:+6.1f}) folds "
                      f"{' '.join(f'{x:+.1f}' for x in rk['per_fold'])} n_iter {rk['n_iter']} | "
                      f"base {bs['median']:+6.2f} | {rec['elapsed_s']}s", flush=True)
                if "k1" in rec and not rec["k1"]["pass"]:
                    print(f"K1 STOP: {rec['k1']}", flush=True)
                    sys.exit(3)
        else:
            seeds = range(a.b_seeds)
            for s in seeds:
                name = f"b_{pool}_s{s:02d}.json"
                if done(name, ch["code_hash"]):
                    continue
                cap: list = []
                rk = score(d, "rank", frozen_hgb(s), capture=cap)
                rec = {**base, "group": "B", "recipe": {**FROZEN_HGB, "random_state": s},
                       "seed": s, "value": round(rk["median"], 4), "value_q1": round(rk["q1"], 4),
                       "rank": rk, "timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}
                if pool == "old" and s == 0 and not done("b_determinism.json", ch["code_hash"]):
                    cap1: list = []
                    rk1 = score(d, "rank", frozen_hgb(1), capture=cap1)
                    diff = max(float(np.max(np.abs(x - y))) for x, y in zip(cap, cap1))
                    write({**base, "group": "B", "check": "predict_proba seed0 vs seed1, old pool, 4 inner-val folds",
                           "max_abs_diff": diff, "deterministic": diff == 0.0,
                           "rank_seed0": rk["per_fold"], "rank_seed1": rk1["per_fold"],
                           "timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}, "b_determinism.json")
                    print(f"B determinism: max |p0 - p1| = {diff:.3g}", flush=True)
                write(rec, name)
                print(f"B {pool:4s} s{s:02d} rank {rk['median']:+7.2f} (Q1 {rk['q1']:+6.1f}) folds "
                      f"{' '.join(f'{x:+.1f}' for x in rk['per_fold'])} n_iter {rk['n_iter']}", flush=True)
    print(f"total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
