#!/usr/bin/env python
"""Stage 6b smoke — 構造邏輯合成驗證＋截斷不變性（L-S3-01）＋標籤獨立重算。

spec：PROMPT_stage6b.md §7。執行（repo root）：
  uv run python tools/mcts_oracle/test_s6b_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.mcts_oracle.dh_grid_scan import SIGNALS_DIR  # noqa: E402
from tools.mcts_oracle.dh_ce_probe import load_universe_ts  # noqa: E402
from tools.mcts_oracle.dh_constrained_dp import replay_1x  # noqa: E402
from tools.mcts_oracle.s5_costmult_labels import block_reduce, COST_RT  # noqa: E402
from tools.mcts_oracle.s5_g2_mi_probe import runs_of  # noqa: E402
from tools.mcts_oracle.s6b_labels import (  # noqa: E402
    DW, L_MIN, build_demo_arm, build_exec, build_rule_arm, eval_trigger,
    rule_entries, snap_grid)
from tools.mcts_oracle.s6b_g01_replay import shift  # noqa: E402

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"SMOKE FAIL: {name}"
    PASS += 1
    print(f"  ok  {name}")


# ── 1. 合成構造邏輯（三條件 brute-force）────────────────────────────────────

def synth_checks():
    B = 3 * COST_RT                       # 42 bp
    # 段 A（好）：乾淨上升 60 格、R=60bp、MAE=0
    # 段 B（壞②）：上升但先深逆行 30bp → MAE > κR
    # 段 C（壞①）：R < B
    r = np.zeros(400)
    r[10:70] = 0.0001                     # A: trig@10, +1bp/bar ×60 = 60bp
    r[100:110] = -0.0003                  # B: trig@100, 先 −30bp（MAE=30bp）
    r[110:170] = 0.0002                   # 窗內 +100bp → R=70bp；κR: c30=21<30 壞、c50=35≥30 好
    r[200:260] = 0.000005                 # C: 30bp… → 0.3bp/bar → R=18bp < 42bp
    S = np.concatenate([[0.0], np.cumsum(r)])
    trigs = [(10, 1), (100, 1), (200, 1)]
    lab, recs = build_rule_arm(trigs, S, 400, 60, B, 0.30, mfe=False)
    check("synth he: 3 triggers 處理", len(recs) == 3)
    check("synth he: A good", recs[0][3] and lab[10] == 1 and lab[69] == 1)
    check("synth he: B vio=mae", recs[1][4] == 2 and lab[100] == 3)
    check("synth he: C vio=cost", recs[2][4] == 1 and lab[200] == 3)
    check("synth he: 好段 span=[s,e)", lab[70] == 0 and lab[9] == 0)
    # κ 放寬到 0.5 → B 段 MAE 30 ≤ 0.5×60 → good
    lab2, recs2 = build_rule_arm(trigs, S, 400, 60, B, 0.50, mfe=False)
    check("synth he: κ=0.5 B 段轉 good", recs2[1][3])
    # mfe：極值出場（段 A r 全正 → exit=70=s+W；構造短段測 L_min）
    r3 = np.zeros(100)
    r3[10:15] = 0.002                     # 5 格急升 100bp 後回落
    r3[15:40] = -0.0002
    S3 = np.concatenate([[0.0], np.cumsum(r3)])
    lab3, recs3 = build_rule_arm([(10, 1)], S3, 100, 60, B, 0.30, mfe=True)
    check("synth mfe: 短段 vio=short（exit 5 格 < L_min 9）",
          recs3[0][4] == 3 and lab3[10] == 3)
    # 貪婪無重疊：claim 內觸發跳過
    lab4, recs4 = build_rule_arm([(10, 1), (30, -1), (200, 1)], S, 400, 60,
                                 B, 0.30, mfe=False)
    check("synth 貪婪: span 內觸發跳過", len(recs4) == 2)
    # 尾端丟棄
    lab5, recs5 = build_rule_arm([(390, 1)], S, 400, 60, B, 0.30, mfe=False)
    check("synth 尾端: s+W>n 丟棄", len(recs5) == 0)
    # shift 對稱性
    t = lab.astype(float)
    check("shift: +j/−j 中段互逆",
          np.array_equal(shift(shift(t, 3), -3)[3:-3], t[3:-3]))
    # demo 錨：base 段重分類
    base = np.zeros(400, dtype=np.int8)
    base[10:70] = 1
    base[100:170] = 1
    labd, recsd = build_demo_arm(base, S, B, 0.30)
    check("synth demo: 好段沿 span", recsd[0][3] and (labd[10:70] == 1).all())
    check("synth demo: 壞段 span=原段", recsd[1][4] == 2
          and (labd[100:170] == 3).all())
    # exec 變體
    ex = build_exec([(10, 1), (30, -1), (200, 1)], [True, True, False],
                    400, 60)
    check("synth exec: gate+貪婪", (ex[10:70] == 1).all() and ex[30] == 1
          and (ex[200:260] == 0).all())


# ── 2. 截斷不變性（L-S3-01；rule entries 因果性）────────────────────────────

def truncation_checks():
    ts, r = load_universe_ts("F1", SIGNALS_DIR, "valid")
    n = len(ts)
    full = rule_entries(ts, r)
    rng = np.random.default_rng(63)
    cuts = sorted(rng.integers(int(n * 0.5), int(n * 0.9), size=3))
    for cut in cuts:
        part = rule_entries(ts[:cut], r[:cut])
        margin = cut - 16                 # 尾端 1 根 15min bar 不完整緩衝
        for src in full:
            e_f, d_f, a_f = full[src]
            e_p, d_p, a_p = part[src]
            mf = e_f < margin
            mp = e_p < margin
            same = (np.array_equal(e_f[mf], e_p[mp])
                    and np.array_equal(d_f[mf], d_p[mp])
                    and np.allclose(a_f[mf], a_p[mp]))
            check(f"截斷不變性 {src} cut={cut}", same)


# ── 3. 實資料標籤獨立重算抽查（F1 valid，需先物化）──────────────────────────

def label_checks():
    ts, r = load_universe_ts("F1", SIGNALS_DIR, "valid")
    for delta, (W, dw_name, _) in DW.items():
        ts_g, r_g = block_reduce(r, ts, delta)
        S = np.concatenate([[0.0], np.cumsum(r_g)])
        lab = pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_labels_F1_valid_d{delta}.parquet")
        trig = pd.read_parquet(
            REPO_ROOT / "Datas" / f"s6b_trigs_F1_valid_d{delta}.parquet")
        check(f"d{delta} 標籤值域 ⊆ {{−1,0,1,3}}",
              set(np.unique(lab.drop(columns='ts').to_numpy())) <= {-1, 0, 1, 3})
        rng = np.random.default_rng(64 + delta)
        samp = trig.iloc[rng.choice(len(trig), size=min(400, len(trig)),
                                    replace=False)]
        for row in samp.itertuples():
            src, exit_name, n_s, ktag = row.col.split("_")
            n_mult, kappa = int(n_s[1:]), int(ktag[1:]) / 100.0
            B = n_mult * COST_RT
            mfe = exit_name == "mfe"
            if src == "demo":
                # demo：span=原 S5 段，出場即段末（mfe 段末=極值）
                vD = row.v * (S[row.s + 1:row.e + 1] - S[row.s])
                R, e_act = float(vD[-1]), row.e
                mae = max(0.0, -float(vD.min()))
            else:
                R, e_act, mae = eval_trigger(S, row.s, row.v, W, mfe)
            vio = (1 if R < B - 1e-12 else
                   2 if mae > kappa * R + 1e-12 else
                   3 if e_act - row.s < L_MIN else 0)
            col_arr = lab[row.col].to_numpy(np.int8)
            if row.good:
                ok = vio == 0 and (col_arr[row.s:row.e] == row.v).all()
            else:
                ok = vio == row.vio and (col_arr[row.s:row.e] == 3).all()
            assert ok, f"trig 重算失敗: {row}（重算 vio={vio}）"
        check(f"d{delta} 觸發抽查 {len(samp)} 筆一致", True)
        # 非重疊
        for col in trig["col"].unique()[:8]:
            g = trig[trig["col"] == col].sort_values("s")
            check(f"d{delta} {col} span 非重疊",
                  (g["s"].to_numpy()[1:] >= g["e"].to_numpy()[:-1]).all())
        # 好段 replay 淨值 > 0（每 col 首個好段構造保證）
        col0 = [c for c in lab.columns if c != "ts"][0]
        t0 = np.where(lab[col0].to_numpy(np.int8) == 3, 0,
                      lab[col0].to_numpy(np.int8)).astype(float)
        if (t0 != 0).any():
            check(f"d{delta} {col0} net0 > 0",
                  replay_1x(t0, r_g)["net"] > 0)
    # d15 snap 檢查：block 邊界不早於 exec bar
    full = rule_entries(ts, r)
    e0s = full["donch"][0]
    sg = snap_grid(e0s, 15)
    check("d15 snap: sg×15 ≥ e0", (sg * 15 >= e0s).all())
    # exec 變體 span 檢查
    dfx = pd.read_parquet(REPO_ROOT / "Datas" / "s6b_exec_F1_valid.parquet")
    xcol = [c for c in dfx.columns if c.startswith("x_donch_d1W60")][0]
    tx = dfx[xcol].to_numpy(float)
    lens = [e - s for s, e, _ in runs_of(tx)]
    check("exec d1W60 段長 = 60", all(l == 60 for l in lens))


def main():
    print("[1] 合成構造邏輯")
    synth_checks()
    print("[2] 截斷不變性（L-S3-01）")
    truncation_checks()
    print("[3] 實資料標籤抽查（F1 valid）")
    label_checks()
    print(f"\nSMOKE PASS: {PASS} checks")


if __name__ == "__main__":
    main()
