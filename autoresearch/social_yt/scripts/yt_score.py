#!/usr/bin/env python
"""主張的 rule_sig / 去重 / 反向與 grounding 抽樣與計分 / chunk 不變性 Jaccard。

    python yt_score.py sig <claims_resolved.jsonl> <out.jsonl>          # 加 rule_sig，印 channel_rules
    python yt_score.py reverse-sample <claims_sig.jsonl> <sample.json> <truth.json> [--n 30 --seed 0]
    python yt_score.py score-reverse <truth.json> <pred.json>
    python yt_score.py grounding-sample <claims_sig.jsonl> <chunks.jsonl> <sample.json> <truth.json> [--n 30 --seed 0]
    python yt_score.py score-grounding <truth.json> <pred.json>
    python yt_score.py jaccard <claims_sig_A.jsonl> <claims_sig_B.jsonl> [--coarse]

--coarse 用 direction|sorted(fields)|action（不含 ops/params）比對；細 sig 的 ops 是自由文字，
跨次執行幾乎不可能逐字相同，y0000 實測細 sig Jaccard=0、coarse=0.156。

rule_sig = direction | sorted(trigger.fields) | action | ops 正規化 | 參數 bucket。
主判準分母 channel_rules = distinct (channel, rule_sig)，只計 claim_kind=rule 且 computable。
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

FIELDS_ENUM = {
    "Open", "High", "Low", "Close", "Prev_Close", "Volume", "Gap", "Day_Return", "Range", "VWAP", "Tick",
    "MA5", "MA10", "MA20", "MA60", "MA120", "MA240", "KD", "RSI", "MACD", "BB", "Bias",
    "Bid_Ask", "Order_Book_5", "Trade_Tape", "Limit_Up", "Limit_Down", "Time_Of_Day", "Support_Resistance",
    "Candle_Pattern", "Volume_Ratio", "Margin_Maint", "Margin_Balance", "Short_Balance", "Borrow_Avail",
    "Foreign_Net", "Trust_Net", "Dealer_Net", "Day_Trade_Ratio", "Event", "TAIEX", "TX_Futures",
    "Pretrade_Match", "Position_PnL", "Fee", "Tax", "Prev_Day_Pattern", "Intraday_High_Low",
}
ACTIONS = {"enter_long", "enter_short", "exit", "stop_loss", "take_profit", "add", "reduce", "avoid", "hold", "wait",
           "cover", "size"}


def _bucket(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)[:12]
    if x == 0:
        return "0"
    mag = 10 ** (len(str(int(abs(x)))) - 1) if abs(x) >= 1 else 0.01
    return f"~{round(x / mag) * mag:g}"


def rule_sig(c: dict) -> str | None:
    if c.get("claim_kind") != "rule":
        return None
    tr = c.get("trigger") or {}
    fields = sorted(f for f in (tr.get("fields") or []) if f in FIELDS_ENUM)
    ops = re.sub(r"\s+", "", (tr.get("ops") or "").lower())
    ops = re.sub(r"[><=]+", lambda m: {"<": "<", ">": ">", "<=": "<", ">=": ">", "==": "=", "=": "="}.get(m[0], m[0]), ops)
    params = ",".join(f"{k}:{_bucket(v)}" for k, v in sorted((tr.get("params") or {}).items()))
    return "|".join([c.get("direction") or "neutral", "+".join(fields), c.get("action") or "", ops[:40], params])


def cmd_sig(a):
    rows = [json.loads(l) for l in open(a.claims) if l.strip()]
    for r in rows:
        r["rule_sig"] = rule_sig(r)
        tr = r.get("trigger") or {}
        r["fields_ok"] = all(f in FIELDS_ENUM for f in (tr.get("fields") or []))
        r["action_ok"] = (r.get("action") in ACTIONS) if r.get("claim_kind") == "rule" else True
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = Counter(r.get("claim_kind") for r in rows)
    rules = [r for r in rows if r.get("claim_kind") == "rule" and r.get("computable")]
    sigs = {(r.get("channel", "?"), r["rule_sig"]) for r in rules if r["rule_sig"]}
    bad_fields = sum(1 for r in rows if not r["fields_ok"])
    bad_action = sum(1 for r in rows if not r["action_ok"])
    reg = sum(1 for r in rows if r.get("needs_regulatory_check"))
    grounded = sum(1 for r in rows if r.get("quote_grounded"))
    print(json.dumps({"raw_claims": len(rows), "kinds": kinds, "rule_computable": len(rules),
                      "channel_rules": len(sigs), "bad_fields": bad_fields, "bad_action": bad_action,
                      "needs_regulatory_check": reg, "quote_grounded": f"{grounded}/{len(rows)}"},
                     ensure_ascii=False))


KEY = lambda c: f"{c['video_id']}#{c['chunk_id']}#{c['claim_no']}"


def cmd_reverse_sample(a):
    rows = [json.loads(l) for l in open(a.claims) if l.strip()]
    pool = [r for r in rows if r.get("claim_kind") == "rule" and r.get("direction") in ("long", "short")]
    random.Random(a.seed).shuffle(pool)
    pool = pool[: a.n]
    sample, truth = [], {}
    for r in pool:
        k = KEY(r)
        truth[k] = r["direction"]
        sample.append({"key": k, "trigger": r.get("trigger"), "action": r.get("action"),
                       "horizon": r.get("horizon"), "rule_text": _blank_dir(r.get("rule_text") or "")})
    json.dump(sample, open(a.sample, "w"), ensure_ascii=False, indent=1)
    json.dump(truth, open(a.truth, "w"), ensure_ascii=False, indent=1)
    print(f"reverse sample n={len(sample)} (pool long/short = {Counter(truth.values())})")


def _blank_dir(s: str) -> str:
    # 反向重建：把 rule_text 裡直接洩漏方向的詞遮掉，只留條件與動作結構
    return re.sub(r"(做多|做空|放空|買進|買入|賣出|回補|看多|看空|多單|空單|進多|進空|空方|多方)", "▢", s)


def cmd_score_reverse(a):
    truth = json.load(open(a.truth)); pred = json.load(open(a.pred))
    hit = sum(1 for k, v in truth.items() if pred.get(k) == v)
    miss = [k for k in truth if k not in pred]
    print(f"reverse agreement = {hit}/{len(truth)} = {hit / max(1, len(truth)):.3f}; missing={len(miss)}")


def cmd_grounding_sample(a):
    rows = [json.loads(l) for l in open(a.claims) if l.strip()]
    chunks = [json.loads(l) for l in open(a.chunks) if l.strip()]
    by_key = {(c["video_id"], c["chunk_id"]): c for c in chunks}
    pool = [r for r in rows if r.get("claim_kind") in ("rule", "exec_info", "regulatory") and r.get("evidence_text")]
    rng = random.Random(a.seed)
    rng.shuffle(pool)
    sample, truth = [], {}
    for r in pool[: a.n]:
        true_c = by_key[(r["video_id"], r["chunk_id"])]
        decoys = [c for c in chunks if c["video_id"] != r["video_id"]]
        d = rng.sample(decoys, 2)
        opts = [("true", true_c), ("d1", d[0]), ("d2", d[1])]
        rng.shuffle(opts)
        labels = ["A", "B", "C"]
        k = KEY(r)
        truth[k] = labels[[o[0] for o in opts].index("true")]
        sample.append({"key": k, "rule_text": r.get("rule_text"), "quote": r.get("quote"),
                       "candidates": {lab: _strip_ids(o[1]["text"]) for lab, o in zip(labels, opts)}})
    json.dump(sample, open(a.sample, "w"), ensure_ascii=False, indent=1)
    json.dump(truth, open(a.truth, "w"), ensure_ascii=False, indent=1)
    print(f"grounding sample n={len(sample)}")


def _strip_ids(text: str) -> str:
    return "\n".join(re.sub(r"^#\d+ \[\d+:\d+\] ", "", l) for l in text.splitlines())


def cmd_score_grounding(a):
    truth = json.load(open(a.truth)); pred = json.load(open(a.pred))
    hit = sum(1 for k, v in truth.items() if pred.get(k) == v)
    print(f"grounding accuracy = {hit}/{len(truth)} = {hit / max(1, len(truth)):.3f}; missing={sum(k not in pred for k in truth)}")


def coarse_sig(r: dict) -> str | None:
    if r.get("claim_kind") != "rule" or not r.get("computable"):
        return None
    tr = r.get("trigger") or {}
    return f"{r.get('direction')}|{'+'.join(sorted(f for f in (tr.get('fields') or []) if f in FIELDS_ENUM))}|{r.get('action')}"


def cmd_jaccard(a):
    def sigs(p):
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if a.coarse:
            return {s for s in map(coarse_sig, rows) if s}
        return {r["rule_sig"] for r in rows if r.get("claim_kind") == "rule" and r.get("computable") and r.get("rule_sig")}
    A, B = sigs(a.a), sigs(a.b)
    j = len(A & B) / max(1, len(A | B))
    print(f"jaccard = {len(A & B)}/{len(A | B)} = {j:.3f}  (|A|={len(A)} |B|={len(B)})")
    for s in sorted(A ^ B):
        print("  ", "A" if s in A else "B", s)


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("sig"); c.add_argument("claims"); c.add_argument("out"); c.set_defaults(fn=cmd_sig)
    c = sp.add_parser("reverse-sample"); c.add_argument("claims"); c.add_argument("sample"); c.add_argument("truth")
    c.add_argument("--n", type=int, default=30); c.add_argument("--seed", type=int, default=0); c.set_defaults(fn=cmd_reverse_sample)
    c = sp.add_parser("score-reverse"); c.add_argument("truth"); c.add_argument("pred"); c.set_defaults(fn=cmd_score_reverse)
    c = sp.add_parser("grounding-sample"); c.add_argument("claims"); c.add_argument("chunks"); c.add_argument("sample"); c.add_argument("truth")
    c.add_argument("--n", type=int, default=30); c.add_argument("--seed", type=int, default=0); c.set_defaults(fn=cmd_grounding_sample)
    c = sp.add_parser("score-grounding"); c.add_argument("truth"); c.add_argument("pred"); c.set_defaults(fn=cmd_score_grounding)
    c = sp.add_parser("jaccard"); c.add_argument("a"); c.add_argument("b"); c.add_argument("--coarse", action="store_true"); c.set_defaults(fn=cmd_jaccard)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
