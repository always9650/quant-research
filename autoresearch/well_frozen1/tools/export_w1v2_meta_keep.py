"""匯出 W1v2 meta-keep 三折模型供 ForwardLedger live-forward 載入（HH-234）。

訓練邏輯逐行複製 `tools/well_gen/wf1_run.py:fit_keep_frozen`，唯一的增補是把每折的
model / tau / per-symbol sigma_t 中位數落盤。落盤後重新以 artifact 推一次 keep，
與 `fit_keep_frozen` 的輸出逐列比對，不相符即 exit 1——artifact 與 frozen 讀數
不是同一個東西時，寧可不交。

執行：uv run python autoresearch/well_frozen1/tools/export_w1v2_meta_keep.py --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.universal_probe.tsmom_scan import UNIVERSE9  # noqa: E402
from tools.well_gen.wf1_run import (  # noqa: E402
    FEATS, KEEP_FOLDS, MAKER, build_segments_full, fit_keep_frozen,
)

# W1v2 只讀這 9 檔的 Close（universal.npz 的 pack 成員）。清單跟著 UNIVERSE9 走：
# 另抄一份的話，日後 universe 增減時 scoped hash 的涵蓋範圍會默默對不上實際讀的檔。
UNIVERSE9_ARTIFACTS = [f"universal/{s}_4hour.npy" for s in UNIVERSE9]

# 這支腳本會寫進 --out 的全部東西；--force 只清這些，不碰目錄裡的其他檔案
EXPORT_GLOBS = ("fold*.joblib", "meta.json")


def git_out(*args: str) -> str:
    # 失敗時不能回空字串：`dirty_worktree` 會把「問不到 git」記成「工作樹乾淨」，
    # 而那是一個正面斷言。問不到就不交 meta.json
    p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} 失敗（rc={p.returncode}）：{p.stderr.strip()}")
    return p.stdout.strip()


def prior_export_files(out: Path) -> list[Path]:
    found = [p for g in EXPORT_GLOBS for p in sorted(out.glob(g))]
    if (out / "rejected").is_dir():
        found.append(out / "rejected")
    return found


def scoped_manifest_hash(manifest_path: Path) -> tuple[str, dict[str, str]]:
    """只涵蓋 W1v2 實際讀到的 9 個 artifact：sha256 over 排序後的 `path|sha256`。

    全域 data_manifest_hash 涵蓋 4443 個 artifact，任何無關檔案變動都會讓它改變，
    當不了「這個配方吃了什麼」的身分。
    """
    import yaml
    doc = yaml.safe_load(manifest_path.read_text())
    members = {}
    for entry in doc["artifacts"]:
        for member in entry.get("members") or []:
            members[member["path"]] = member["sha256"]
        members.setdefault(entry["path"], entry["sha256"])
    wanted = sorted(UNIVERSE9_ARTIFACTS)
    missing = [p for p in wanted if p not in members]
    if missing:
        raise SystemExit(
            f"MANIFEST（{manifest_path}）沒有登記這些 artifact：{missing}\n"
            "若是鏡像沒拉到，跑 "
            f"`uv run python tools/data_manifest/sync_mirror.py --ensure "
            f"{' '.join('--only ' + p for p in missing)}`；\n"
            "若 share 本來就沒有這些條目，那是 UNIVERSE9 與 share 不同步，先查資料端再跑。")
    picked = {p: members[p] for p in wanted}
    payload = "\n".join(f"{p}|{s}" for p, s in picked.items())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), picked


def fit_and_export(df: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, list[dict]]:
    """fit_keep_frozen 的同構版本，額外把每折 artifact 落盤。"""
    d = df[df.sig1 != 0].copy()
    prev = d.groupby("sym").sig1.shift(1).fillna(0.0)
    d["y"] = ((d.sig1 * d.seg_fwd - (d.sig1 - prev).abs() * MAKER) > 0).astype(int)
    d["keep"] = np.nan
    folds = []
    for i, (lo, hi) in enumerate(KEEP_FOLDS, start=1):
        tr_m = d.ts < lo
        te_m = (d.ts >= lo) & (d.ts < hi)
        if te_m.sum() == 0:
            continue
        sstar = d[tr_m].groupby("sym").sigma_t.median()
        for part in (tr_m, te_m):
            d.loc[part, "sigma_ratio"] = d.loc[part, "sigma_t"] / d.loc[part, "sym"].map(sstar)
        m = HistGradientBoostingClassifier(random_state=0, max_iter=200)
        m.fit(d.loc[tr_m, FEATS], d.loc[tr_m, "y"])
        tau = float(np.quantile(m.predict_proba(d.loc[tr_m, FEATS])[:, 1], 0.2))
        d.loc[te_m, "keep"] = (m.predict_proba(d.loc[te_m, FEATS])[:, 1] >= tau).astype(float)

        name = f"fold{i}_{lo.date()}_{hi.date()}"
        joblib.dump(m, out / f"{name}.joblib", compress=3)
        folds.append({
            "fold": i, "name": name,
            "train_end": str(lo), "test_start": str(lo), "test_end": str(hi),
            "n_train": int(tr_m.sum()), "n_test": int(te_m.sum()),
            "tau": tau,
            "sigma_star": {k: float(v) for k, v in sstar.sort_index().items()},
            "model_file": f"{name}.joblib",
            "model_sha256": hashlib.sha256((out / f"{name}.joblib").read_bytes()).hexdigest(),
        })
    return df.merge(d[["sym", "ts", "keep"]], on=["sym", "ts"], how="left"), folds


def replay_from_artifacts(df: pd.DataFrame, out: Path, folds: list[dict]) -> pd.DataFrame:
    """只用落盤的 artifact（model + tau + sigma_star）重推 keep——部署端會走的路徑。"""
    d = df[df.sig1 != 0].copy()
    d["keep"] = np.nan
    for spec in folds:
        lo, hi = pd.Timestamp(spec["test_start"]), pd.Timestamp(spec["test_end"])
        te_m = (d.ts >= lo) & (d.ts < hi)
        sstar = pd.Series(spec["sigma_star"])
        d.loc[te_m, "sigma_ratio"] = d.loc[te_m, "sigma_t"] / d.loc[te_m, "sym"].map(sstar)
        m = joblib.load(out / spec["model_file"])
        proba = m.predict_proba(d.loc[te_m, FEATS])[:, 1]
        d.loc[te_m, "keep"] = (proba >= spec["tau"]).astype(float)
    return df.merge(d[["sym", "ts", "keep"]], on=["sym", "ts"], how="left")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--force", action="store_true",
                    help="輸出目錄非空時先清空再寫（預設拒跑）")
    args = ap.parse_args()
    out = args.out
    # 沿用既有目錄會留下孤兒：折界一調整、fold 檔名跟著變，舊的 fold*.joblib 還在原地而
    # meta.json 只列新的，部署端照目錄掃檔就會混進上一版的模型
    stale: list[Path] = []
    if out.is_dir() and any(out.iterdir()):
        if not args.force:
            raise SystemExit(f"輸出目錄非空：{out}（要覆蓋請加 --force）")
        stale = prior_export_files(out)
        if not stale:
            raise SystemExit(
                f"--force 拒跑：{out} 非空，但沒有一樣東西是這支腳本產的"
                f"（{'、'.join(EXPORT_GLOBS)}、rejected/）。\n"
                "`--out` 少打一段路徑（例如指到 saved_models/ 本身）時，這是唯一的攔截點。")

    # 邊界驗證排在訓練與刪舊檔之前：artifact 沒登記時不該先白跑約一分鐘的三折訓練，
    # 更不該把上一次的匯出刪掉之後才 SystemExit
    manifest_hash, picked = scoped_manifest_hash(ROOT / "Datas" / "MANIFEST.yaml")

    dirty = bool(git_out("status", "--porcelain"))
    if dirty:
        print("WARNING: 工作樹 dirty，meta.json 的 repo_head 不等於這次跑的程式碼"
              "（已記 code.dirty_worktree=true）")

    for p in stale:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    out.mkdir(parents=True, exist_ok=True)

    df = build_segments_full()
    exported, folds = fit_and_export(df, out)

    reference = fit_keep_frozen(df)
    replayed = replay_from_artifacts(df, out, folds)
    ok = True
    for tag, cand in (("in-process export", exported), ("artifact replay", replayed)):
        a = reference.keep.to_numpy(dtype=float)
        b = cand.keep.to_numpy(dtype=float)
        same = ((a == b) | (np.isnan(a) & np.isnan(b))).all()
        print(f"{tag} vs fit_keep_frozen: {'IDENTICAL' if same else 'MISMATCH'} "
              f"(n={len(a)}, keep=1 {np.nansum(b):.0f})")
        ok &= bool(same)

    meta = {
        "campaign": "BTC4H-REG-001",
        "recipe": "W1v2 meta-keep (wg2 arm 8)",
        "issue": "HH-234",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "exported_on": platform.node(),
        "feature_order": FEATS,
        "model_class": "sklearn.ensemble.HistGradientBoostingClassifier",
        "model_params": {"random_state": 0, "max_iter": 200},
        "tau_rule": "20th percentile of predict_proba[:,1] on the fold's training set",
        "sigma_ratio_rule": "sigma_t / per-symbol median(sigma_t) over the fold's training set",
        "folds": folds,
        "data": {
            "scoped_data_manifest_hash": manifest_hash,
            "artifacts": picked,
            "note": "sha256 over sorted 'path|sha256' of the 9 artifacts W1v2 reads",
        },
        "versions": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "code": {
            "repo_head": git_out("rev-parse", "HEAD"),
            # 工作樹 dirty 時 repo_head 指的 commit 不含當下跑的那份程式碼，照它 checkout
            # 會重現不出這份 meta.json。沒有這一欄的話，repo_head 會默默說謊、不留痕跡
            "dirty_worktree": dirty,
            "wf1_run_commit": git_out("log", "-1", "--format=%H", "--",
                                      "tools/well_gen/wf1_run.py"),
        },
        "verification": {
            "reproduces_fit_keep_frozen": ok,
            "model_sha256_is": "transit integrity only, not a reproducibility claim",
            "known_nondeterminism": (
                "Re-running this script on the same machine and data yields byte-different "
                "joblib files for some folds while the fitted model is unchanged -- "
                "predict_proba matches to 0.0 and n_iter_ is identical. Any fold may differ; "
                "which ones do is not stable across runs, so a matching hash on one fold is no "
                "evidence of reproducibility either. Compare models by prediction, never by "
                "file hash; the hashes above are for detecting corruption in transit to the "
                "NAS."),
        },
    }
    # 自驗不過就不讓模型留在可載入的位置：整批退到 rejected/ 供診斷，頂層不留 meta.json。
    # 「目錄裡有 meta.json」因此本身就是通過的證明，部署端不必記得去讀 verification 欄或 exit code
    if not ok:
        reject = out / "rejected"
        reject.mkdir(exist_ok=True)
        for spec in folds:
            (out / spec["model_file"]).rename(reject / spec["model_file"])
        (reject / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        print(f"\n自驗未通過，artifact 已退到 {reject}，頂層未寫 meta.json")
        return 1

    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {out}")
    for p in sorted(out.iterdir()):
        print(f"  {p.name}  {p.stat().st_size} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
