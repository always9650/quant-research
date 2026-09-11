#!/usr/bin/env python
"""transcript md → T1 chunk 輸入（jsonl），以及主張的時間碼反查。

    python yt_chunks.py build <transcripts_dir> <subs_dir(info.json)> <out.jsonl> --ids a,b,c [--shift]
    python yt_chunks.py resolve <chunks.jsonl> <claims.jsonl> <out.jsonl>   # 由 evidence_seg_ids 反查時間碼
    python yt_chunks.py prep-t2 <chunks.jsonl> <out_t2_input.jsonl> t1_p1.json [t1_p2.json ...]

切法（plan 階段 1）：章節 → 字數上限（MAX_CHARS）→ 重疊 OVERLAP_SEC。
`--shift` 把切點往後偏移半個窗（chunk 不變性檢驗用）。SponsorBlock / 長靜默兩層本批未啟用
（字幕來源沒有靜默資訊；promo 交給 T1 分類）。
每行 segment 形如 `#<seg_id> [mm:ss] text`，模型只准回傳 seg_id。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

MAX_CHARS = 700
OVERLAP_SEC = 20
_LINE = re.compile(r"^`\[(\d+):(\d+)\]` (.*)$")


def read_md(path: Path) -> tuple[dict, list[dict]]:
    meta, segs = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _LINE.match(line)
        if m:
            segs.append({"seg_id": len(segs), "t": int(m[1]) * 60 + int(m[2]), "text": m[3]})
        elif line.startswith("- ") and ":" in line:
            k, v = line[2:].split(":", 1)
            meta[k.strip()] = v.strip().strip("`")
    return meta, segs


def chunk(segs: list[dict], chapters: list[dict], shift: bool) -> list[dict]:
    # 章節邊界（秒）；shift 時每個邊界往後移半個「平均章節長」，並把字數上限起點錯開
    bounds = sorted({c["start_time"] for c in chapters if c.get("start_time")}) if chapters else []
    if shift and bounds:
        gaps = [b - a for a, b in zip([0] + bounds, bounds + [segs[-1]["t"] + 1])]
        half = (sum(gaps) / len(gaps)) / 2
        bounds = [b + half for b in bounds]
    out, cur, cur_chars = [], [], 0
    carry_from = 0
    limit = MAX_CHARS // 2 if shift else MAX_CHARS  # shift 時第一窗先用半窗，之後全窗

    def flush(reason):
        nonlocal cur, cur_chars, limit
        if not cur:
            return
        out.append({"chunk_id": len(out), "seg_ids": [s["seg_id"] for s in cur],
                    "t_start": cur[0]["t"], "t_end": cur[-1]["t"], "cut": reason})
        # overlap：保留最後 OVERLAP_SEC 秒的 segment 作為下一窗開頭
        tail = [s for s in cur if s["t"] >= cur[-1]["t"] - OVERLAP_SEC]
        cur, cur_chars = list(tail), sum(len(s["text"]) for s in tail)
        limit = MAX_CHARS

    bi = 0
    for s in segs:
        while bi < len(bounds) and s["t"] >= bounds[bi]:
            flush("chapter"); bi += 1
        if cur_chars + len(s["text"]) > limit and cur:
            flush("chars")
        cur.append(s); cur_chars += len(s["text"])
    flush("end")
    # 太短的窗（章節開頭只有一兩句）併入下一窗
    merged = []
    for c in out:
        if merged and sum(len(segs[i]["text"]) for i in merged[-1]["seg_ids"]) < 100:
            prev = merged.pop()
            c = {**c, "seg_ids": sorted(set(prev["seg_ids"]) | set(c["seg_ids"])), "t_start": prev["t_start"]}
        merged.append(c)
    out = merged
    # 去掉純 overlap 造成的完全子集窗
    uniq, seen = [], set()
    for c in out:
        key = tuple(c["seg_ids"])
        if key in seen or any(set(c["seg_ids"]) <= set(u["seg_ids"]) for u in uniq):
            continue
        seen.add(key); uniq.append(c)
    for i, c in enumerate(uniq):
        c["chunk_id"] = i
    return uniq


def cmd_build(a):
    tdir, sdir = Path(a.transcripts_dir), Path(a.subs_dir)
    ids = a.ids.split(",")
    n_chunks = n_segs = 0
    with open(a.out, "w") as fh:
        for vid in ids:
            meta, segs = read_md(tdir / f"{vid}.md")
            info_p = sdir / f"{vid}.info.json"
            chapters = json.load(open(info_p)).get("chapters") or [] if info_p.exists() else []
            for c in chunk(segs, chapters, a.shift):
                lines = [f"#{segs[i]['seg_id']} [{segs[i]['t'] // 60:02d}:{segs[i]['t'] % 60:02d}] {segs[i]['text']}"
                         for i in c["seg_ids"]]
                rec = {"video_id": vid, "chunk_id": c["chunk_id"], "title": meta.get("title") or "",
                       "source": meta.get("source", ""), "t_start": c["t_start"], "t_end": c["t_end"],
                       "chapter": next((ch["title"] for ch in reversed(chapters) if ch["start_time"] <= c["t_end"]), None),
                       "seg_ids": c["seg_ids"], "text": "\n".join(lines)}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_chunks += 1
            n_segs += len(segs)
    print(f"videos={len(ids)} segments={n_segs} chunks={n_chunks} shift={a.shift}")


def cmd_resolve(a):
    segs_by_vid: dict[str, dict[int, dict]] = {}
    urls: dict[str, str] = {}
    for l in open(a.chunks):
        c = json.loads(l)
        d = segs_by_vid.setdefault(c["video_id"], {})
        for line in c["text"].splitlines():
            m = re.match(r"^#(\d+) \[(\d+):(\d+)\] (.*)$", line)
            if m:
                d[int(m[1])] = {"t": int(m[2]) * 60 + int(m[3]), "text": m[4]}
    n = bad = 0
    with open(a.out, "w") as fh:
        for l in open(a.claims):
            if not l.strip():
                continue
            cl = json.loads(l)
            segs = segs_by_vid.get(cl["video_id"], {})
            ids = [i for i in (cl.get("evidence_seg_ids") or []) if i in segs]
            if len(ids) != len(cl.get("evidence_seg_ids") or []):
                bad += 1
            if ids:
                ts = [segs[i]["t"] for i in ids]
                cl["t_start"], cl["t_end"] = min(ts), max(ts)
                cl["url_t"] = f"https://www.youtube.com/watch?v={cl['video_id']}&t={max(0, min(ts) - 2)}s"
                cl["evidence_text"] = " / ".join(segs[i]["text"] for i in ids)
                q = cl.get("quote") or ""
                cl["quote_grounded"] = bool(q) and _grounded(q, "".join(segs[i]["text"] for i in ids))
            else:
                cl["t_start"] = cl["t_end"] = None; cl["url_t"] = None; cl["quote_grounded"] = False
            fh.write(json.dumps(cl, ensure_ascii=False) + "\n"); n += 1
    print(f"claims={n} bad_seg_ref={bad}")


T2_KINDS = ("rule", "exec_info", "regulatory")


def cmd_prep_t2(a):
    """合併多份 T1 輸出，只把 rule / exec_info / regulatory 的 chunk 送進 T2；附上 T1 的 kind 與 flags。"""
    t1 = {}
    videos = {}
    for f in a.t1_files:
        d = json.load(open(f))
        for v in d.get("videos", []):
            videos[v["video_id"]] = v
        for c in d.get("chunks", []):
            t1[(c["video_id"], c["chunk_id"])] = c
    chunks = [json.loads(l) for l in open(a.chunks) if l.strip()]
    missing = [(c["video_id"], c["chunk_id"]) for c in chunks if (c["video_id"], c["chunk_id"]) not in t1]
    if missing:
        print(f"WARN T1 覆蓋不完整：缺 {len(missing)} 個 chunk {missing[:5]}")
    from collections import Counter
    kinds = Counter(v["kind"] for v in t1.values())
    n = 0
    with open(a.out, "w") as fh:
        for c in chunks:
            t = t1.get((c["video_id"], c["chunk_id"]))
            if not t or t["kind"] not in T2_KINDS:
                continue
            c = {**c, "t1_kind": t["kind"], "t1_flags": t.get("flags") or [],
                 "has_method": videos.get(c["video_id"], {}).get("has_method")}
            fh.write(json.dumps(c, ensure_ascii=False) + "\n"); n += 1
    print(json.dumps({"t1_chunks": len(t1), "kinds": kinds, "has_method_true": sum(1 for v in videos.values() if v.get("has_method")),
                      "videos": len(videos), "t2_input_chunks": n}, ensure_ascii=False))


def _grounded(quote: str, evidence: str) -> bool:
    """quote 需逐字出現在 evidence（跨 segment 串接後比對）；允許最長共同子串 ≥ 80% 以吸收單一同音字差。"""
    q, e = _norm(quote), _norm(evidence)
    if not q:
        return False
    if q in e:
        return True
    import difflib
    m = difflib.SequenceMatcher(None, q, e, autojunk=False).find_longest_match(0, len(q), 0, len(e))
    return m.size >= 0.8 * len(q)


def _norm(s: str) -> str:
    return re.sub(r"[\s,，。、！？!?:：;；「」『』()（）\-—…~～\"'·]+", "", s)


def main():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("transcripts_dir"); b.add_argument("subs_dir"); b.add_argument("out")
    b.add_argument("--ids", required=True); b.add_argument("--shift", action="store_true"); b.set_defaults(fn=cmd_build)
    r = sp.add_parser("resolve"); r.add_argument("chunks"); r.add_argument("claims"); r.add_argument("out"); r.set_defaults(fn=cmd_resolve)
    t = sp.add_parser("prep-t2"); t.add_argument("chunks"); t.add_argument("out"); t.add_argument("t1_files", nargs="+"); t.set_defaults(fn=cmd_prep_t2)
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
