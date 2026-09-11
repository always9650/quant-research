#!/usr/bin/env python
"""字幕優先管線：census / compare / convert。

    python subs_pipeline.py census  <subs_dir> <catalog.jsonl> --out subs_census.jsonl
    python subs_pipeline.py compare <subs_dir> <transcripts_dir> <video_id>...
    python subs_pipeline.py convert <subs_dir> <catalog.jsonl> <transcripts_dir> --census subs_census.jsonl [--only ids]

字幕來源判定只看 info.json，不看檔名：
  creator_sub : info["subtitles"] 有 zh* key
  auto_sub    : info["automatic_captions"] 有 zh* key 且該軌 url 含 kind=asr（或 key 以 -orig 結尾）
                （automatic_captions 裡的 HLS 版 zh-TW 與 xx-zh-TW 機翻軌都不是 ASR 軌，排除）
  none        : 兩者皆無
需要 opencc（video_generator/.venv-tts 有）。
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

ZH_KEYS = ("zh-Hant", "zh-TW", "zh-Hans", "zh", "zh-HK", "zh-CN")


def _cc():
    import opencc

    return opencc.OpenCC("s2twp")


# ---------- info.json 判定 ----------
def classify(info: dict) -> dict:
    subs = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    creator = [k for k in subs if k.split("-orig")[0] in ZH_KEYS]
    asr = []
    for k, tracks in auto.items():
        base = k[:-5] if k.endswith("-orig") else k
        if base not in ZH_KEYS:
            continue
        if k.endswith("-orig") or any("kind=asr" in (t.get("url") or "") for t in tracks):
            asr.append(k)
    if creator:
        src = "creator_sub"
    elif asr:
        src = "auto_sub"
    else:
        src = "none"
    return {"source_class": src, "creator_langs": creator, "asr_langs": asr,
            "duration": info.get("duration"), "upload_date": info.get("upload_date"),
            "n_chapters": len(info.get("chapters") or [])}


def cmd_census(a):
    subs_dir = Path(a.subs_dir)
    rows = [json.loads(l) for l in open(a.catalog) if l.strip()]
    out = []
    cnt = {"creator_sub": 0, "auto_sub": 0, "none": 0, "missing_info": 0}
    for r in rows:
        f = subs_dir / f"{r['video_id']}.info.json"
        if not f.exists():
            cnt["missing_info"] += 1
            out.append({"video_id": r["video_id"], "source_class": "missing_info"})
            continue
        c = classify(json.load(open(f)))
        srt = sorted(p.name for p in subs_dir.glob(f"{r['video_id']}.*.srt"))
        c.update(video_id=r["video_id"], srt_files=srt)
        cnt[c["source_class"]] += 1
        out.append(c)
    with open(a.out, "w") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(json.dumps(cnt, ensure_ascii=False))


# ---------- srt 解析 ----------
_TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


def _sec(ts: str) -> float:
    h, m, s, ms = _TS.match(ts).groups()
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_srt(path: Path) -> list[dict]:
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8").strip())
    segs = []
    for b in blocks:
        lines = [x for x in b.splitlines() if x.strip()]
        if len(lines) < 2 or "-->" not in lines[1]:
            continue
        st, en = [x.strip() for x in lines[1].split("-->")]
        text = " ".join(lines[2:]).strip()
        text = re.sub(r"<[^>]+>", "", text)
        if text:
            segs.append({"start": _sec(st), "end": _sec(en), "text": text})
    # 自動字幕常有前後重疊/重複行，去掉與前一行完全相同的文字
    dedup = []
    for s in segs:
        if dedup and s["text"] == dedup[-1]["text"]:
            continue
        dedup.append(s)
    return dedup


def pick_srt(subs_dir: Path, vid: str) -> Path | None:
    cands = sorted(subs_dir.glob(f"{vid}.*.srt"))
    if not cands:
        return None
    pref = ["zh-TW", "zh-Hant", "zh", "zh-Hans"]
    cands.sort(key=lambda p: next((i for i, k in enumerate(pref) if f".{k}." in p.name or f".{k}-orig." in p.name), 99))
    return cands[0]


# ---------- transcript md 讀取 ----------
_LINE = re.compile(r"^`\[(\d+):(\d+)\]` (.*)$")


def read_transcript(path: Path) -> list[dict]:
    segs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _LINE.match(line)
        if m:
            segs.append({"start": int(m[1]) * 60 + int(m[2]), "text": m[3]})
    return segs


_PUNCT = re.compile(r"[\s,，。、！？!?:：;；「」『』()（）\-—…~～\"'·]+")


def norm(s: str) -> str:
    return _PUNCT.sub("", s)


TERMS = ["逐筆交易", "資券當沖", "撮合", "內外盤", "沖銷", "現股當沖", "融券", "借券", "證交稅", "手續費",
         "停損", "停利", "支撐", "壓力", "漲停", "跌停", "勝率", "籌碼", "當沖", "隔日沖", "信用戶", "處置股"]


def cmd_compare(a):
    cc = _cc()
    subs_dir, tdir = Path(a.subs_dir), Path(a.transcripts_dir)
    for vid in a.video_ids:
        srt = pick_srt(subs_dir, vid)
        tmd = tdir / f"{vid}.md"
        if not srt or not tmd.exists():
            print(f"{vid}: srt={srt} transcript={tmd.exists()} -> skip")
            continue
        sub_txt = norm(cc.convert(" ".join(s["text"] for s in parse_srt(srt))))
        asr_txt = norm(" ".join(s["text"] for s in read_transcript(tmd)))
        ratio = difflib.SequenceMatcher(None, sub_txt, asr_txt, autojunk=False).ratio()
        # 專有名詞：字幕與 ASR 各自出現次數
        term_rows = []
        for t in TERMS:
            cs, ca = sub_txt.count(t), asr_txt.count(t)
            if cs or ca:
                term_rows.append((t, cs, ca))
        # 數字：抽出所有數字 token（含小數與 %）
        num_re = re.compile(r"\d+(?:\.\d+)?%?")
        ns, na = num_re.findall(sub_txt), num_re.findall(asr_txt)
        from collections import Counter

        cs, ca = Counter(ns), Counter(na)
        inter = sum((cs & ca).values())
        print(f"\n== {vid}  srt={srt.name}  len sub={len(sub_txt)} asr={len(asr_txt)}")
        print(f"char_similarity={ratio:.3f}")
        print(f"numbers: sub={len(ns)} asr={len(na)} common={inter}  "
              f"only_sub={sorted((cs - ca).elements())}  only_asr={sorted((ca - cs).elements())}")
        print("terms (sub, asr):", ", ".join(f"{t}:{s}/{r}" for t, s, r in term_rows))
        if a.diff:
            sm = difflib.SequenceMatcher(None, sub_txt, asr_txt, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "equal" and (i2 - i1 > 1 or j2 - j1 > 1):
                    print(f"  {tag}: sub[{sub_txt[i1:i2]}] asr[{asr_txt[j1:j2]}]")


# ---------- convert ----------
def fmt_dur(sec) -> str:
    sec = int(sec or 0)
    return f"{sec // 60}m{sec % 60:02d}s"


def cmd_convert(a):
    cc = _cc()
    subs_dir, tdir = Path(a.subs_dir), Path(a.transcripts_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    cat = {json.loads(l)["video_id"]: json.loads(l) for l in open(a.catalog) if l.strip()}
    census = {json.loads(l)["video_id"]: json.loads(l) for l in open(a.census) if l.strip()}
    only = set(a.only.split(",")) if a.only else None
    n = 0
    for vid, c in census.items():
        if only and vid not in only:
            continue
        if c["source_class"] not in ("creator_sub", "auto_sub"):
            continue
        if c["source_class"] == "auto_sub" and not a.accept_auto:
            continue
        srt = pick_srt(subs_dir, vid)
        if not srt:
            print(f"{vid}: classified {c['source_class']} but no srt file", file=sys.stderr)
            continue
        out = tdir / f"{vid}.md"
        if out.exists() and not a.force:
            continue
        segs = parse_srt(srt)
        meta = cat[vid]
        lines = [f"# {meta['title']}", "",
                 f"- video_id: `{vid}`",
                 f"- channel: {meta['channel']}",
                 f"- upload_date: {c.get('upload_date', '')[:4]}-{c.get('upload_date', '')[4:6]}-{c.get('upload_date', '')[6:]}",
                 f"- duration: {fmt_dur(c.get('duration'))}",
                 f"- url: {meta['url']}",
                 f"- source: {c['source_class']}",
                 f"- sub_file: {srt.name}, opencc s2twp, {len(segs)} segments",
                 ("- ⚠ 創作者上傳字幕（經 opencc 正規化）；時間碼可回放核對：`{url}&t=<秒>s`"
                  if c["source_class"] == "creator_sub" else
                  "- ⚠ YouTube 自動字幕（經 opencc 正規化），未經人工校對；時間碼可回放核對：`{url}&t=<秒>s`"),
                 "", "---", ""]
        for s in segs:
            m, sec = divmod(int(s["start"]), 60)
            lines.append(f"`[{m:02d}:{sec:02d}]` {cc.convert(s['text'])}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        n += 1
    print(f"wrote {n} transcripts")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("census"); c.add_argument("subs_dir"); c.add_argument("catalog"); c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_census)
    c = sp.add_parser("compare"); c.add_argument("subs_dir"); c.add_argument("transcripts_dir"); c.add_argument("video_ids", nargs="+")
    c.add_argument("--diff", action="store_true"); c.set_defaults(fn=cmd_compare)
    c = sp.add_parser("convert"); c.add_argument("subs_dir"); c.add_argument("catalog"); c.add_argument("transcripts_dir")
    c.add_argument("--census", required=True); c.add_argument("--only"); c.add_argument("--accept-auto", action="store_true")
    c.add_argument("--force", action="store_true"); c.set_defaults(fn=cmd_convert)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
