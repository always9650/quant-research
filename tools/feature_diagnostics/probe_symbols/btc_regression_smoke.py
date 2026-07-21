"""BTC bit-identical regression smoke for the symbol-generalization layer.

Must pass before any merge touching probe_symbols/ or the probe modules'
override blocks (design: autoresearch/probe_generalization_design.md).

Part A (default path): imports all six probe modules with NO symbol flag
and asserts (1) probe_symbols resolves to the default and loads no spec,
(2) every geometry/path constant equals the btcusdt_1min.yaml template
field-by-field — so the template can never drift from the frozen literals,
(3) the frozen anchor dicts are intact (spot-check literals).

Part B (override path): writes a throwaway spec `_smoketest.yaml` (BTC
values under a fake symbol name), re-imports the chain in a subprocess
with --symbol _smoketest, and asserts the override block rebuilt paths /
geometry from the spec.  No data files are touched — import-time only.

Run from repo root:
    uv run python tools/feature_diagnostics/probe_symbols/btc_regression_smoke.py
"""

import json
import os
import subprocess
import sys

import yaml

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
FD_DIR = os.path.dirname(PKG_DIR)
REPO = os.path.dirname(os.path.dirname(FD_DIR))

DUMP = r"""
import json, sys
import gbdt_3class_probe as g3
import gbdt_hgbparam_probe as h7
import gbdt_hgbparam_v5_probe as h8
import gbdt_topq_probe as t9
import gbdt_execdom_probe as x10
import gbdt_tauheldout_probe as t11
print("DUMP=" + json.dumps({
    "probe_symbol": g3.ps.PROBE_SYMBOL,
    "spec_loaded": g3.ps.SPEC is not None,
    "npy": g3.NPY, "txt": g3.TXT,
    "head_drop": g3.HEAD_DROP, "dev_end": g3.DEV_END,
    "train_len": g3.TRAIN_LEN, "purge": g3.PURGE,
    "test_len": g3.TEST_LEN, "stride": g3.STRIDE,
    "n_folds": len(g3.FOLDS), "utc": g3.UTC_2022,
    "pv_v5_npy": g3.PV_CFG.get("v5", {}).get("npy"),
    "pv_v5_head_drop": g3.PV_CFG.get("v5", {}).get("head_drop"),
    "pv_v5_dev_end": g3.PV_CFG.get("v5", {}).get("dev_end"),
    "n_feat_v3": g3.PV_CFG["v3"]["n_feat"],
    "n_feat_v5": g3.PV_CFG.get("v5", {}).get("n_feat"),
    "inner_train": h7.INNER_TRAIN, "inner_val": h7.INNER_VAL,
    "tail_len": t9.TAIL_LEN, "raw_npy": x10.RAW_NPY,
    "out_h7": h7.OUT_DIR, "out_h8": h8.OUT_DIR, "out_t9": t9.OUT_DIR,
    "out_x10": x10.OUT_DIR, "out_t11": t11.OUT_DIR,
    "pred_dir": x10.PRED_DIR, "r10_frontier": t11.R10_FRONTIER,
    "regen_pvs": sorted(t9.REGEN_PLAN),
    "frozen_c00_test_len": len(h7.FROZEN_C00_TEST),
    "frozen_c00_test_30_0": h7.FROZEN_C00_TEST[(30, 0)],
    "frozen_c00_test_60_3": h7.FROZEN_C00_TEST[(60, 3)],
    "frozen_inner_h60_0": t11.FROZEN_C00_INNER_H60[0],
}))
"""


def import_dump(extra_argv):
    env = dict(os.environ, PYTHONPATH=FD_DIR)
    env.pop("PROBE_SYMBOL", None)
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.argv += %r\n%s" % (extra_argv, DUMP)],
        cwd=REPO, env=env, capture_output=True, text=True)
    assert out.returncode == 0, f"import failed:\n{out.stderr[-3000:]}"
    line = [l for l in out.stdout.splitlines() if l.startswith("DUMP=")][-1]
    return json.loads(line[len("DUMP="):])


def part_a():
    spec = yaml.safe_load(open(os.path.join(PKG_DIR, "btcusdt_1min.yaml")))
    d = import_dump([])
    assert d["probe_symbol"] == "btcusdt_1min" and not d["spec_loaded"], d
    exp = {
        "npy": spec["npy"]["v3"], "txt": spec["txt"]["v3"],
        "head_drop": spec["head_drop"]["v3"],
        "dev_end": spec["dev_end"]["v3"],
        "train_len": spec["train_len"], "purge": spec["purge"],
        "test_len": spec["test_len"], "stride": spec["stride"],
        "n_folds": spec["n_folds"], "utc": spec["dev_end_utc"],
        "pv_v5_npy": spec["npy"]["v5"],
        "pv_v5_head_drop": spec["head_drop"]["v5"],
        "pv_v5_dev_end": spec["dev_end"]["v5"],
        "n_feat_v3": spec["n_feat"]["v3"], "n_feat_v5": spec["n_feat"]["v5"],
        "inner_val": spec["inner_val"],
        "inner_train": (spec["train_len"] - spec["purge"]
                        - spec["inner_val"]),
        "tail_len": spec["tail_len"], "raw_npy": spec["raw_npy"],
        "out_h7": "autoresearch/btcusdt_1min_gbdt_hgbparam",
        "out_t9": "autoresearch/btcusdt_1min_gbdt_topq",
        "out_t11": "autoresearch/btcusdt_1min_gbdt_tau_heldout",
        "regen_pvs": ["v3", "v5"],
        "frozen_c00_test_len": 8,
        "frozen_c00_test_30_0": "+0.14321",
        "frozen_c00_test_60_3": "+0.04598",
        "frozen_inner_h60_0": "+0.12039",
    }
    bad = {k: (d[k], v) for k, v in exp.items() if d[k] != v}
    assert not bad, f"default-path drift vs template/literals: {bad}"
    print(f"[smoke A] default path OK — {len(exp)} fields "
          f"template == module literals, anchors intact")


def part_b():
    spec = yaml.safe_load(open(os.path.join(PKG_DIR, "btcusdt_1min.yaml")))
    spec["symbol"] = "_smoketest"
    tmp = os.path.join(PKG_DIR, "_smoketest.yaml")
    with open(tmp, "w") as fh:
        yaml.safe_dump(spec, fh)
    try:
        d = import_dump(["--symbol", "_smoketest"])
    finally:
        os.remove(tmp)
    assert d["probe_symbol"] == "_smoketest" and d["spec_loaded"], d
    exp = {
        "npy": spec["npy"]["v3"], "head_drop": spec["head_drop"]["v3"],
        "dev_end": spec["dev_end"]["v3"], "stride": spec["stride"],
        "inner_train": 343560, "inner_val": 115000, "tail_len": 115000,
        "out_h7": "autoresearch/_smoketest_gbdt_hgbparam",
        "out_h8": "autoresearch/_smoketest_gbdt_hgbparam_v5",
        "out_t9": "autoresearch/_smoketest_gbdt_topq",
        "out_x10": "autoresearch/_smoketest_gbdt_execdom",
        "out_t11": "autoresearch/_smoketest_gbdt_tau_heldout",
        "pred_dir": "autoresearch/_smoketest_gbdt_topq/preds",
        "r10_frontier":
            "autoresearch/_smoketest_gbdt_execdom/results_frontier.tsv",
        "raw_npy": spec["raw_npy"],
        "regen_pvs": ["v3"],          # minimal chain: v5/junk plans dropped
        "frozen_c00_test_30_0": "+0.14321",   # anchors absent -> BTC dicts
    }
    bad = {k: (d[k], v) for k, v in exp.items() if d[k] != v}
    assert not bad, f"override-path mismatch: {bad}"
    print(f"[smoke B] override path OK — {len(exp)} fields rebuilt from "
          f"spec, minimal v3 chain enforced")


if __name__ == "__main__":
    part_a()
    part_b()
    print("[smoke] PASS — BTC default bit-identical by construction; "
          "override machinery verified")
