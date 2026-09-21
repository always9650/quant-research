#!/usr/bin/env python
"""無字幕影片的 ASR fallback：yt-dlp 抓 m4a → ffmpeg 16k wav → whisper large-v3 → opencc → transcript md。

    ~/Documents/video_generator/.venv-tts/bin/python asr_fallback.py \
        <catalog.jsonl> <work_dir(Datas/yt_work)> <transcripts_dir> --ids a,b,c

設定沿用 pilot 裁決（social_yt/reports/pilot_asr.md）：large-v3、language=zh、財經詞 initial_prompt、
condition_on_previous_text=False（防幻覺迴圈）、不開 word_timestamps、opencc s2twp 後處理。
原始 json 存 <work_dir>/asr_lv3/<id>.json（含 text_raw 供稽核）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

YTDLP = str(Path.home() / ".local/bin/yt-dlp")
INITIAL_PROMPT = (
    "台股當沖教學。逐筆交易、撮合、內外盤、五檔、成交明細、資券當沖、現股當沖、先買後賣、先賣後買、融資、融券、借券、"
    "沖銷、禁現沖、試撮、漲停、跌停、處置股、注意股、證交稅、手續費、折扣、交割、T+2、違約交割、停損、停利、支撐、壓力、"
    "勝率、期望值、隔日沖、跳空、爆量、均線、KD、RSI、MACD、布林通道、乖離率、Tick、檔位、零股、盤中零股、集保戶。"
)


def fetch_audio(vid: str, url: str, dl: Path, wav: Path) -> Path:
    m4a = dl / f"{vid}.m4a"
    if not m4a.exists():
        subprocess.run([YTDLP, "-f", "ba[ext=m4a]/ba", "--no-warnings", "-o", str(dl / "%(id)s.%(ext)s"), url], check=True)
        cands = list(dl.glob(f"{vid}.*"))
        cands = [c for c in cands if c.suffix not in (".json", ".srt", ".part")]
        m4a = cands[0]
    w = wav / f"{vid}.wav"
    if not w.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m4a), "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(w)], check=True)
    return w


def fmt_dur(sec) -> str:
    sec = int(sec or 0)
    return f"{sec // 60}m{sec % 60:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalog"); ap.add_argument("work_dir"); ap.add_argument("transcripts_dir")
    ap.add_argument("--ids", required=True); ap.add_argument("--model", default="large-v3")
    a = ap.parse_args()
    work, tdir = Path(a.work_dir), Path(a.transcripts_dir)
    dl, wav, asr = work / "dl", work / "wav", work / "asr_lv3"
    for d in (dl, wav, asr):
        d.mkdir(parents=True, exist_ok=True)
    cat = {json.loads(l)["video_id"]: json.loads(l) for l in open(a.catalog) if l.strip()}
    ids = a.ids.split(",")

    import opencc
    import whisper

    cc = opencc.OpenCC("s2twp")
    model = whisper.load_model(a.model)
    for vid in ids:
        out_md = tdir / f"{vid}.md"
        if out_md.exists():
            print(f"{vid}: transcript exists, skip"); continue
        meta = cat[vid]
        w = fetch_audio(vid, meta["url"], dl, wav)
        js = asr / f"{vid}.json"
        if js.exists():
            res = json.load(open(js))
        else:
            res = model.transcribe(str(w), language="zh", initial_prompt=INITIAL_PROMPT,
                                   condition_on_previous_text=False, fp16=True, verbose=False)
            for s in res["segments"]:
                s["text_raw"] = s["text"]
                s["text"] = cc.convert(s["text"]).strip()
            res = {"text": res["text"], "language": res["language"], "segments": [
                {k: s[k] for k in ("id", "start", "end", "text", "text_raw", "avg_logprob", "no_speech_prob")}
                for s in res["segments"]]}
            json.dump(res, open(js, "w"), ensure_ascii=False)
        info_p = work / "subs" / f"{vid}.info.json"
        info = json.load(open(info_p)) if info_p.exists() else {}
        ud = str(info.get("upload_date", ""))
        segs = [s for s in res["segments"] if s["text"]]
        lines = [f"# {meta['title']}", "", f"- video_id: `{vid}`", f"- channel: {meta['channel']}",
                 f"- upload_date: {ud[:4]}-{ud[4:6]}-{ud[6:]}", f"- duration: {fmt_dur(info.get('duration'))}",
                 f"- url: {meta['url']}", "- source: asr_large_v3",
                 f"- asr: whisper {a.model}, language=zh, opencc s2twp, {len(segs)} segments",
                 "- ⚠ 機器逐字稿，未經人工校對；同音字錯誤（如「當沖/當中」「資券/支券」）可能存在。時間碼可回放核對：`{url}&t=<秒>s`",
                 "", "---", ""]
        for s in segs:
            m, sec = divmod(int(s["start"]), 60)
            lines.append(f"`[{m:02d}:{sec:02d}]` {s['text']}")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{vid}: {len(segs)} segments -> {out_md}")


if __name__ == "__main__":
    main()
