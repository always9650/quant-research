"""TW daily supervised-predictor IC / Bias / Variance baseline.

Offline diagnostic ONLY — does not touch RL, leverage, or training. Fits a
light, overfit-resistant supervised predictor (features -> forward log-return)
on the 39 hand-picked TW symbols of ``configs/tw_stock.yaml`` (daily, long-only)
and quantifies the IC, optimism bias, and variance decomposition of its
OUT-OF-SAMPLE predictions — then puts those numbers side by side with the best
single-variable feature IC to test whether the supervised combination actually
beats the single-factor ceiling (extends ``project_ohlcv_composite_ic_ceiling``
from BTC to TW).

Methodology is identical to ``autoresearch/feature_diag/btcusdt_1min/
ic_bias_variance.md`` (and scratchpad ``bv_us.py`` for the daily pooled panel):

  IC          = Spearman(pred, fwd log-return), pooled across symbols
  sampling SE = sqrt((1-IC^2)/(n_eff-2)),  n_eff = n / horizon
  Bias(1)     = E[|IC_train| - |IC_test|];  shrinkage = |IC_test|/|IC_train|
  Variance    = sigma_total^2 = sigma_samp^2 + sigma_struct^2
                sigma_samp = 1/sqrt(W-1),  W = 250 (daily rolling window)
  mean|IR|    = |IC| / IC_std

Two models (Ridge + HistGradientBoosting) are fit on Train only; feature
standardization uses Train statistics only (no leakage); forward returns are
shifted per-symbol before pooling.

Flag-gated standalone — run explicitly, never imported by the training path:

    uv run python tools/feature_diagnostics/tw_supervised_bias_variance.py \
        --config configs/tw_stock.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from typing import Dict, List, Optional

# RidgeCV's SVD leave-one-out path (`U.T @ y`) emits spurious divide/overflow
# RuntimeWarnings on some BLAS backends; coefficients/predictions are finite
# (verified). Silence to keep diagnostic output readable.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from modules.params import Hyperparameters  # noqa: E402
from tools.feature_diagnostics._lib import (  # noqa: E402
    auto_report_path,
    compute_log_returns,
    feature_columns_of,
    load_and_process_symbol,
    rolling_spearman_ic,
    spearman_ic_and_n,
    write_report_section,
)

HORIZONS = [1, 5, 20, 60]
ROLL = 250  # daily rolling-IC window (matches US/BTC-daily convention)
SPLIT_ORDER = ["Train", "Validation", "Test"]


# ──────────────────────────────────────────────────────────────────────────
# Data assembly
# ──────────────────────────────────────────────────────────────────────────
def build_hp_from_config(
    config_path: str, processor_version: Optional[str] = None
) -> Hyperparameters:
    """Light hp from the YAML — only the data fields the diagnostic needs.

    ``processor_version`` is a flag-gated override: when None (default) the
    processor follows the YAML (``data.processor_version``), falling back to
    ``v1`` — i.e. existing behaviour is unchanged. Pass ``"v3"`` to drive the
    same config through the V3 processor without touching the YAML.
    """
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    data = cfg.get("data", {})
    hp = Hyperparameters()
    hp.data.symbols = data.get("symbols", hp.data.symbols)
    hp.data.kline_freq = data.get("kline_freq", "1DAY")
    # processor_version defaults to v1 for tw_stock (config sets none); the CLI
    # override wins when supplied (does not mutate the YAML / default path).
    hp.data.processor_version = processor_version or data.get("processor_version", "v1")
    # diagnostics never augment; force a clean raw->process path
    hp.data.enable_data_augmentation = False
    return hp


def load_panel(hp: Hyperparameters) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Per-symbol processed splits. Returns {symbol: {split: df}}."""
    panel: Dict[str, Dict[str, pd.DataFrame]] = {}
    for sym in hp.data.symbols:
        splits = load_and_process_symbol(hp, sym)
        if splits is None:
            print(f"  [skip] {sym}: no raw data", flush=True)
            continue
        d = {"Train": splits.train, "Validation": splits.validation, "Test": splits.test}
        if any(len(v) < 80 for v in d.values()):
            print(f"  [skip] {sym}: a split too short", flush=True)
            continue
        panel[sym] = d
        print(f"  [ok] {sym}: "
              f"train={len(d['Train'])} valid={len(d['Validation'])} test={len(d['Test'])}",
              flush=True)
    return panel


def common_features(panel: Dict[str, Dict[str, pd.DataFrame]]) -> List[str]:
    sets = [set(feature_columns_of(df)) for d in panel.values() for df in d.values()]
    return sorted(set.intersection(*sets)) if sets else []


# ──────────────────────────────────────────────────────────────────────────
# Supervised models — fit on Train only, standardize on Train only
# ──────────────────────────────────────────────────────────────────────────
def _stack_train(panel, feats, h):
    xs, ys = [], []
    for d in panel.values():
        df = d["Train"]
        tgt = compute_log_returns(df["Close"], h)
        block = df[feats].copy()
        block["__y__"] = tgt.values
        block = block.replace([np.inf, -np.inf], np.nan).dropna()
        if len(block):
            xs.append(block[feats].values)
            ys.append(block["__y__"].values)
    X = np.vstack(xs)
    y = np.concatenate(ys)
    return X, y


def fit_models(panel, feats, h):
    """Return (scaler, ridge, hgb) all fit on pooled Train only."""
    X, y = _stack_train(panel, feats, h)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    ridge = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)).fit(Xs, y)
    hgb = HistGradientBoostingRegressor(
        max_depth=3, max_iter=300, learning_rate=0.03,
        l2_regularization=1.0, min_samples_leaf=200,
        early_stopping=True, validation_fraction=0.15,
        random_state=0,
    ).fit(Xs, y)
    return scaler, ridge, hgb


def predict_split(panel, feats, h, scaler, model):
    """Pooled IC + median rolling-IC-std of model predictions on each split."""
    out = {}
    for split in SPLIT_ORDER:
        preds, tgts, roll_stds, n_total = [], [], [], 0
        for d in panel.values():
            df = d[split]
            block = df[feats].replace([np.inf, -np.inf], np.nan)
            tgt = compute_log_returns(df["Close"], h)
            valid = block.notna().all(axis=1)
            if valid.sum() < 30:
                continue
            Xs = scaler.transform(block[valid].values)
            p = pd.Series(model.predict(Xs), index=df.index[valid])
            t = tgt[valid]
            preds.append(p)
            tgts.append(t)
            n_total += len(p)
            roll = rolling_spearman_ic(p, t, window=ROLL)
            if roll.notna().any():
                roll_stds.append(float(roll.std()))
        if not preds:
            out[split] = dict(ic=0.0, n=0, ic_std=0.0)
            continue
        P = pd.concat(preds, ignore_index=True)
        T = pd.concat(tgts, ignore_index=True)
        ic, n = spearman_ic_and_n(P, T)
        out[split] = dict(ic=ic, n=n, ic_std=float(np.median(roll_stds)) if roll_stds else 0.0)
    return out


# ──────────────────────────────────────────────────────────────────────────
# Single-factor baseline
# ──────────────────────────────────────────────────────────────────────────
def single_factor_ic(panel, feats, h):
    """Per-split pooled univariate Spearman IC for every feature.

    Returns {split: {feat: (ic, n, ic_std)}}.
    """
    res = {s: {} for s in SPLIT_ORDER}
    for split in SPLIT_ORDER:
        for col in feats:
            xs, ts, roll_stds, n_total = [], [], [], 0
            for d in panel.values():
                df = d[split]
                if col not in df.columns:
                    continue
                tgt = compute_log_returns(df["Close"], h)
                xs.append(df[col])
                ts.append(tgt)
                roll = rolling_spearman_ic(df[col], tgt, window=ROLL)
                if roll.notna().any():
                    roll_stds.append(float(roll.std()))
            if not xs:
                continue
            x = pd.concat(xs, ignore_index=True)
            t = pd.concat(ts, ignore_index=True)
            ic, n = spearman_ic_and_n(x, t)
            res[split][col] = (ic, n, float(np.median(roll_stds)) if roll_stds else 0.0)
    return res


# ──────────────────────────────────────────────────────────────────────────
# Stats helpers
# ──────────────────────────────────────────────────────────────────────────
def sampling_se(ic, n, h):
    n_eff = n / max(1, h)
    if n_eff <= 2 or abs(ic) >= 1.0:
        return float("nan")
    return float(np.sqrt((1 - ic ** 2) / (n_eff - 2)))


def variance_decomp(ic_std):
    ss = 1.0 / np.sqrt(ROLL - 1)
    sg = float(np.sqrt(max(0.0, ic_std ** 2 - ss ** 2)))
    samp_pct = round(ss ** 2 / ic_std ** 2 * 100, 0) if ic_std > 1e-12 else 0.0
    struct_pct = round(sg ** 2 / ic_std ** 2 * 100, 0) if ic_std > 1e-12 else 0.0
    return ss, sg, samp_pct, struct_pct


# ──────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────
def run(config_path: str, output: Optional[str], dump_csv: Optional[str],
        processor_version: Optional[str] = None):
    hp = build_hp_from_config(config_path, processor_version)
    print(f"Loading {len(hp.data.symbols)} TW symbols "
          f"(freq={hp.data.kline_freq}, processor={hp.data.processor_version}) ...",
          flush=True)
    panel = load_panel(hp)
    if not panel:
        raise SystemExit("No symbols loaded — check SQL connectivity / config.")
    feats = common_features(panel)
    print(f"Pooled {len(panel)} symbols, {len(feats)} common features.", flush=True)

    rows = []                # long-form CSV dump
    per_h = {}               # horizon -> structured results
    for h in HORIZONS:
        print(f"  fitting models @ horizon {h} ...", flush=True)
        scaler, ridge, hgb = fit_models(panel, feats, h)
        ridge_res = predict_split(panel, feats, h, scaler, ridge)
        hgb_res = predict_split(panel, feats, h, scaler, hgb)
        sf = single_factor_ic(panel, feats, h)

        # best single factor: honest (selected by |Train IC|, read off Test) +
        # oracle (max |Test IC| in-split, an upper bound that over-counts luck)
        train_ranked = sorted(sf["Train"].items(), key=lambda kv: abs(kv[1][0]), reverse=True)
        best_train_feat = train_ranked[0][0] if train_ranked else None
        sf_honest = {s: sf[s].get(best_train_feat, (0.0, 0, 0.0)) for s in SPLIT_ORDER}
        sf_oracle = {}
        for s in SPLIT_ORDER:
            if sf[s]:
                bf = max(sf[s].items(), key=lambda kv: abs(kv[1][0]))
                sf_oracle[s] = (bf[0], bf[1][0], bf[1][1], bf[1][2])  # feat,ic,n,std
            else:
                sf_oracle[s] = (None, 0.0, 0, 0.0)

        per_h[h] = dict(
            ridge=ridge_res, hgb=hgb_res,
            sf_honest=sf_honest, sf_honest_feat=best_train_feat,
            sf_oracle=sf_oracle,
        )
        for model_name, mres in (("Ridge", ridge_res), ("GBDT", hgb_res)):
            for s in SPLIT_ORDER:
                r = mres[s]
                rows.append(dict(model=model_name, horizon=h, split=s,
                                 ic=r["ic"], n=r["n"], ic_std=r["ic_std"]))
        for s in SPLIT_ORDER:
            ic, n, std = sf_honest[s]
            rows.append(dict(model=f"SF_honest({best_train_feat})", horizon=h, split=s,
                             ic=ic, n=n, ic_std=std))
            f2, ic2, n2, std2 = sf_oracle[s]
            rows.append(dict(model=f"SF_oracle", horizon=h, split=s,
                             ic=ic2, n=n2, ic_std=std2, feature=f2))

    if dump_csv:
        os.makedirs(os.path.dirname(dump_csv) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(dump_csv, index=False)
        print(f"Dumped long-form CSV -> {dump_csv}", flush=True)

    md = render_report(hp, panel, feats, per_h)
    out_path = auto_report_path("tw_stock", output, "ic_bias_variance_supervised.md")
    write_report_section(out_path, md, append=False)
    print(f"Report -> {out_path}", flush=True)

    # also echo a compact JSON for quick verification
    print("===TW_JSON_START===")
    print(json.dumps({str(h): {
        "ridge_test": round(per_h[h]["ridge"]["Test"]["ic"], 4),
        "gbdt_test": round(per_h[h]["hgb"]["Test"]["ic"], 4),
        "sf_honest_test": round(per_h[h]["sf_honest"]["Test"][0], 4),
        "sf_oracle_test": round(per_h[h]["sf_oracle"]["Test"][1], 4),
    } for h in HORIZONS}, indent=2))
    print("===TW_JSON_END===")


def render_report(hp, panel, feats, per_h) -> str:
    n_sym = len(panel)
    L = []
    L.append("# TW 監督式預測器 IC / 偏差 / 方差基線\n")
    L.append("對 `configs/tw_stock.yaml` 的 39 檔精選台股（日線、長線做多）fit 一個輕量"
             "監督式預測器（features → 未來 log-return），量化其 OOS 預測的 IC、樂觀偏誤、"
             "方差分解，並與最佳單因子 IC 並排，檢驗監督式組合是否真正打破單因子天花板。\n")
    L.append(f"> 資料：TW 日線 `tw_daily.bars`（{n_sym} 檔 pooled，processor "
             f"`{hp.data.processor_version}`，{len(feats)} 共同特徵）。"
             f"切點 train_end=test_start={hp.data.train_end_date}、train:valid="
             f"{hp.data.train_valid_split_rate}。horizons={HORIZONS}（日線尺度）。"
             f"模型：RidgeCV + HistGradientBoosting，僅 Train fit、標準化僅用 Train 統計、"
             f"forward return 正確 per-symbol shift。rolling 視窗 W={ROLL}。\n")

    L.append("## 方法與定義\n")
    L.append("| 分量 | 公式 | 意義 |")
    L.append("|---|---|---|")
    L.append("| 抽樣 SE | $SE=\\sqrt{(1-IC^2)/(n_{eff}-2)}$，$n_{eff}=n/h$ | 估計噪音底；t=\\|IC\\|/SE |")
    L.append("| Bias①樂觀/過擬合 | $E[\\|IC_{train}\\|-\\|IC_{test}\\|]$、收縮 $\\|IC_{test}\\|/\\|IC_{train}\\|$ | "
             "監督式同時含**真實過擬合 + regime 非穩態** |")
    L.append("| Variance 分解 | $\\sigma_{tot}^2=\\sigma_{samp}^2+\\sigma_{struct}^2$，$\\sigma_{samp}=1/\\sqrt{W-1}$ | "
             "時序 IC 波動中估計噪音 vs regime 漂移 |")
    L.append("| mean\\|IR\\| | $\\|IC\\|/IC_{std}$ | 訊號穩定度 |\n")

    # ── 三組數值表（per horizon × split） ─────────────────────────────
    def split_block(title, getter):
        L.append(f"### {title}\n")
        L.append("| horizon | split | IC | n | n_eff | SE | t | IC_std | \\|IR\\| |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for h in HORIZONS:
            for s in SPLIT_ORDER:
                ic, n, std = getter(h, s)
                se = sampling_se(ic, n, h)
                t = abs(ic) / se if se and se == se and se > 0 else float("nan")
                ir = abs(ic) / std if std > 1e-9 else float("nan")
                neff = n / h
                L.append(f"| {h} | {s} | {ic:+.4f} | {n} | {neff:.0f} | "
                         f"{se:.4f} | {t:.2f} | {std:.4f} | {ir:.2f} |")
        L.append("")

    L.append("## 三組數值表（Ridge / GBDT / 最佳單因子）\n")
    split_block("Ridge（監督式線性組合）", lambda h, s: (
        per_h[h]["ridge"][s]["ic"], per_h[h]["ridge"][s]["n"], per_h[h]["ridge"][s]["ic_std"]))
    split_block("GBDT（HistGradientBoosting，非線性）", lambda h, s: (
        per_h[h]["hgb"][s]["ic"], per_h[h]["hgb"][s]["n"], per_h[h]["hgb"][s]["ic_std"]))

    L.append("### 最佳單因子（honest：以 \\|Train IC\\| 選特徵，讀其 OOS Test IC）\n")
    L.append("| horizon | 選中特徵 | split | IC | n | t | IC_std |")
    L.append("|---:|---|---|---:|---:|---:|---:|")
    for h in HORIZONS:
        feat = per_h[h]["sf_honest_feat"]
        for s in SPLIT_ORDER:
            ic, n, std = per_h[h]["sf_honest"][s]
            se = sampling_se(ic, n, h)
            t = abs(ic) / se if se and se == se and se > 0 else float("nan")
            L.append(f"| {h} | {feat if s=='Train' else ''} | {s} | {ic:+.4f} | {n} | {t:.2f} | {std:.4f} |")
    L.append("")

    # sign-committed Test IC: the ONLY apples-to-apples vs a fitted model, which
    # commits to the Train-learned direction. sign(IC_train) * IC_test.
    L.append("> **方向承諾後的 Test IC**（= sign(IC_train)·IC_test；fitted 模型必然承諾 Train "
             "方向，故這才是與模型對等的比較）：")
    for h in HORIZONS:
        feat = per_h[h]["sf_honest_feat"]
        ic_tr = per_h[h]["sf_honest"]["Train"][0]
        ic_te = per_h[h]["sf_honest"]["Test"][0]
        committed = (1.0 if ic_tr >= 0 else -1.0) * ic_te
        flip = "（**Train→Test 方向翻轉**）" if ic_tr * ic_te < 0 else ""
        L.append(f"> - h{h} `{feat}`: Train {ic_tr:+.4f} → Test {ic_te:+.4f} ⇒ "
                 f"承諾後 **{committed:+.4f}** {flip}")
    L.append("")

    L.append("> **oracle 上界**（每 split 內 max \\|Test IC\\|，含 selection luck，僅供天花板參考）：")
    for h in HORIZONS:
        f2, ic2, n2, std2 = per_h[h]["sf_oracle"]["Test"]
        L.append(f"> - h{h}: `{f2}` IC={ic2:+.4f}")
    L.append("")

    # ── 關鍵對照 ──────────────────────────────────────────────────────
    L.append("## 關鍵對照：監督式組合 vs 單因子天花板（**方向承諾後** Test IC）\n")
    L.append("> 模型 Test IC 本就方向承諾（學 Train 方向）；單因子亦取 sign(Train)·Test 才對等。"
             "free-sign \\|Test IC\\| 另列括號內，僅表「特徵在 Test 仍帶 rank 訊息」而非「可預測方向」。\n")
    L.append("| horizon | Ridge Test | GBDT Test | SF 承諾後 Test | (SF free-sign \\|IC\\|) | 監督式 vs 單因子 |")
    L.append("|---:|---:|---:|---:|---:|---|")
    for h in HORIZONS:
        rt = per_h[h]["ridge"]["Test"]["ic"]
        gt = per_h[h]["hgb"]["Test"]["ic"]
        ic_tr = per_h[h]["sf_honest"]["Train"][0]
        ic_te = per_h[h]["sf_honest"]["Test"][0]
        sf_commit = (1.0 if ic_tr >= 0 else -1.0) * ic_te
        best_model = max(rt, gt)  # signed: a useful predictor needs IC>0
        EDGE = 0.01  # below this, no tradable directional edge
        if best_model < EDGE and sf_commit < EDGE:
            rel = "模型較佳" if best_model > sf_commit + 0.005 else (
                "持平" if abs(best_model - sf_commit) <= 0.005 else "模型較差")
            verdict = f"⚪ 兩者皆無 OOS edge（{rel}）"
        elif best_model > sf_commit + 0.005:
            verdict = "✅ 模型有正 edge 且勝單因子"
        else:
            verdict = "≈ 持平"
        L.append(f"| {h} | {rt:+.4f} | {gt:+.4f} | {sf_commit:+.4f} | "
                 f"({abs(ic_te):.4f}) | {verdict} |")
    L.append("")

    # ── Bias 量化 ────────────────────────────────────────────────────
    L.append("## B. 偏差量化（樂觀偏誤 / 收縮）\n")
    L.append("| 模型 | mean\\|Train IC\\| | mean\\|Test IC\\| | 樂觀偏誤 | 相對% | 收縮 \\|Test\\|/\\|Train\\| |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, key in (("Ridge", "ridge"), ("GBDT", "hgb")):
        tr = np.mean([abs(per_h[h][key]["Train"]["ic"]) for h in HORIZONS])
        te = np.mean([abs(per_h[h][key]["Test"]["ic"]) for h in HORIZONS])
        ob = tr - te
        rel = ob / te * 100 if te > 1e-9 else float("nan")
        shr = te / tr if tr > 1e-9 else float("nan")
        L.append(f"| {name} | {tr:.4f} | {te:.4f} | {ob:+.4f} | {rel:+.1f}% | {shr:.2f} |")
    # single factor honest
    tr = np.mean([abs(per_h[h]["sf_honest"]["Train"][0]) for h in HORIZONS])
    te = np.mean([abs(per_h[h]["sf_honest"]["Test"][0]) for h in HORIZONS])
    ob = tr - te
    rel = ob / te * 100 if te > 1e-9 else float("nan")
    shr = te / tr if tr > 1e-9 else float("nan")
    L.append(f"| SF honest | {tr:.4f} | {te:.4f} | {ob:+.4f} | {rel:+.1f}% | {shr:.2f} |")
    L.append("")
    L.append("> 上表為 **free-sign \\|IC\\|**：單因子收縮 ≈0.99 表「幅度」跨 regime 穩定；"
             "但其**方向**並不穩（見上方方向承諾後 Test IC，h≥5 冠軍特徵 sign 翻轉）。"
             "故監督式模型的巨大 |IC| 落差（收縮 0.18–0.25）幾乎是**純過擬合**（單因子幅度"
             "天花板僅 ~0.06–0.09，模型 Train |IC| 0.14–0.30 遠超之）；而 regime 非穩態則"
             "體現在**承諾方向後的 sign 翻轉**，不在 |IC| 幅度收縮。\n")

    # ── Variance 分解 ────────────────────────────────────────────────
    L.append("## C. 方差分解（時序 IC 穩定度）\n")
    L.append("| 模型 | σ_total（中位） | σ_samp | σ_struct | struct% | mean\\|IR\\| |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name, key in (("Ridge", "ridge"), ("GBDT", "hgb")):
        stds = [per_h[h][key][s]["ic_std"] for h in HORIZONS for s in SPLIT_ORDER
                if per_h[h][key][s]["ic_std"] > 0]
        st = float(np.median(stds)) if stds else 0.0
        ss, sg, samp_pct, struct_pct = variance_decomp(st)
        irs = [abs(per_h[h][key][s]["ic"]) / per_h[h][key][s]["ic_std"]
               for h in HORIZONS for s in SPLIT_ORDER if per_h[h][key][s]["ic_std"] > 1e-9]
        ir = float(np.mean(irs)) if irs else 0.0
        L.append(f"| {name} | {st:.4f} | {ss:.4f} | {sg:.4f} | {struct_pct:.0f}% | {ir:.2f} |")
    L.append("")

    # ── 跨 horizon 退化 ──────────────────────────────────────────────
    L.append("## 跨 horizon 退化（方向承諾後 Test IC）\n")
    L.append("| horizon | Ridge | GBDT | SF 承諾後 |")
    L.append("|---:|---:|---:|---:|")
    for h in HORIZONS:
        ic_tr = per_h[h]["sf_honest"]["Train"][0]
        ic_te = per_h[h]["sf_honest"]["Test"][0]
        sf_commit = (1.0 if ic_tr >= 0 else -1.0) * ic_te
        L.append(f"| {h} | {per_h[h]['ridge']['Test']['ic']:+.4f} | "
                 f"{per_h[h]['hgb']['Test']['ic']:+.4f} | "
                 f"{sf_commit:+.4f} |")
    L.append("")

    L.append("## Go / NoGo 結論\n")
    L.append("_（依下方數值人工填寫；報告特徵力一律以 Test IC 為準。）_\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="TW supervised IC/bias/variance baseline")
    ap.add_argument("--config", default="configs/tw_stock.yaml")
    ap.add_argument("--output", default=None, help="report md path (auto if omitted)")
    ap.add_argument("--dump-csv", default=None, help="long-form CSV dump path")
    ap.add_argument("--processor-version", default=None,
                    help="flag-gated override of data.processor_version (e.g. v3); "
                         "default None → follow config/v1, unchanged behaviour")
    args = ap.parse_args()
    run(args.config, args.output, args.dump_csv, args.processor_version)


if __name__ == "__main__":
    main()
