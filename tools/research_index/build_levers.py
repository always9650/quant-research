#!/usr/bin/env python3
"""build_levers.py — 從 lessons.yaml 的 flips_if（空則取 closure.md 的復活條件）生成 autoresearch/levers.md（不手寫）。

翻案條件總表：依「變因」分組，每個變因一節，列出掛了哪些 lesson、使用者控制得了嗎。
條件原文照抄、不改寫；分不進任何變因的列「未分類」，沒有記載條件的 lesson 只列數量與 id。
同一個變因 ≥ LEVER_THRESHOLD 條 lesson → 標「升格候選」（Librarian 開 `[Todo] 讀報告：翻案條件 <變因>`）。

分組規則 = 下方 LEVERS（依序比對，一條條件可掛多個變因）；要調整分組改這張表再重跑。

用法：
  uv run python tools/research_index/build_levers.py            # 寫 autoresearch/levers.md
  uv run python tools/research_index/build_levers.py --check    # levers.md 與 lessons 不一致則 exit 1
"""
from __future__ import annotations

import argparse
import posixpath
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index.lessons import LESSONS_FILE, _load_list  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "autoresearch"
LEVER_THRESHOLD = 3
CLOSURE_COND = re.compile(r"復活條件|復活需|重開條件|可重開條件|翻案條件|重啟條件")

# (變因, 使用者控制得了嗎, 比對條件原文的 regex)
LEVERS: tuple[tuple[str, str, str], ...] = (
    ("新資訊源（on-chain／cross-asset／獨立持出段）", "是（資料源）", r"資訊源|on-chain|cross-asset|獨立持出段"),
    ("成本結構（maker 費率／現貨腿成本／持倉成本 h）", "是（成本結構、交易場所）", r"maker|\bbps\b|成本降|成本結構|<\s*1\s*bp|費率|\bh\s*>|換手成本"),
    ("執行方式（決策時鐘）", "是（執行方式）", r"決策時鐘"),
    ("新的未花過 forward 面", "是（等待資料累積）", r"forward 面|未花過"),
)
UNCLASSIFIED = "未分類（條件已記載，但不屬於上列任何變因）"


NON_FLIPPING = {"Keep", "Converge", "Go", "Refine"}
LESSON_ID = re.compile(r"\bL-[A-Z0-9]+-\d+\b|\b[LR]-[A-Z0-9]+\b")
PARA_MAX = 300


def closure_conditions(root: Path, entry: dict) -> list[str]:
    """closure.md 裡含復活條件字樣的那一句（原文；折行時接下一行）。

    段落若以 `**L-xxx**` 開頭點名某條 lesson，只算給那一條；沒點名的算給整個 campaign 中會被翻案的 lesson
    （verdict 為 NoGo／GateFail 等；Keep／Converge／Go／Refine 是方法學或正面結論，不掛）。
    """
    rel = (entry.get("links") or {}).get("closure")
    path = root.parent / rel if rel else None
    if path is None or not path.is_file() or entry.get("verdict") in NON_FLIPPING:
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("|") or not CLOSURE_COND.search(ln):
            continue
        named = re.match(r"[-\s]*\*\*(L-[A-Z0-9]+-\d+)\*\*", ln)
        if named and named.group(1) != entry["id"]:
            continue
        m = CLOSURE_COND.search(ln)
        start = max(ln.rfind("。", 0, m.start()), ln.rfind("；", 0, m.start()), ln.rfind("- ", 0, m.start())) + 1
        text, j = ln[start:].strip(), i + 1
        # 條件句常跨多行（markdown 折行）：接到句號、空行、標題或表格為止
        while "。" not in text and j < len(lines) and lines[j].strip() and not lines[j].lstrip().startswith(("#", "|")):
            text, j = text + " " + lines[j].strip(), j + 1
        stop = text.find("。")
        para = text[: stop + 1] if 0 <= stop < PARA_MAX else text[:PARA_MAX]
        if para not in out:
            out.append(para)
    return out


def conditions_of(root: Path, entry: dict) -> tuple[str, list[str]]:
    """回傳 (來源, 條件原文們)；flips_if 優先。"""
    if entry.get("flips_if"):
        return "flips_if", [str(entry["flips_if"]).strip()]
    found = closure_conditions(root, entry)
    return ("closure.md", found) if found else ("", [])


def group(texts: list[str]) -> list[str]:
    joined = "\n".join(texts)
    hit = [name for name, _, rx in LEVERS if re.search(rx, joined)]
    return hit or [UNCLASSIFIED]


def build(root: Path) -> str:
    entries, _ = _load_list(root / LESSONS_FILE)
    controllable = {name: ctl for name, ctl, _ in LEVERS}
    by_lever: dict[str, list[tuple[dict, str, list[str]]]] = {}
    without: list[str] = []
    for e in entries:
        source, texts = conditions_of(root, e)
        if not texts:
            without.append(str(e["id"]))
            continue
        for lever in group(texts):
            by_lever.setdefault(lever, []).append((e, source, texts))
    out = [
        "# 翻案條件總表（levers）",
        "",
        "> 由 `tools/research_index/build_levers.py` 從 `lessons.yaml` 的 `flips_if`（空則取 `closure.md` 的復活條件）生成，**不手寫**。",
        f"> 條件原文照抄；同一變因 ≥ {LEVER_THRESHOLD} 條 lesson 標「升格候選」。closure.md 來源的條件是 campaign 層級（同 campaign 的 lesson 共用）。",
        f"> 共 {len(entries)} 條 lesson：{len(entries) - len(without)} 條有記載條件，{len(without)} 條沒有（見末節）。",
        "",
    ]
    order = [n for n, _, _ in LEVERS] + [UNCLASSIFIED]
    for lever in order:
        items = by_lever.get(lever)
        if not items:
            continue
        flag = "　⬆ 升格候選" if len(items) >= LEVER_THRESHOLD and lever != UNCLASSIFIED else ""
        out += [f"## {lever}（{len(items)} 條）{flag}", "", f"使用者控制得了嗎：{controllable.get(lever, '—（需人判讀）')}", ""]
        for e, source, texts in items:
            links = " ".join(f"[{k}]({posixpath.relpath(v, 'autoresearch')})" for k, v in (e.get("links") or {}).items() if k in ("report", "closure"))
            claim = str(e["claim"]).replace("\n", " ")
            claim = claim if len(claim) <= 80 else claim[:80] + "…"
            out += [f"- **{e['id']}**（{e['verdict']}）{claim} {links}"]
            out += [f"  - 條件原文（{source}）：{t}" for t in texts]
        out += [""]
    out += [
        f"## 沒有記載翻案條件（{len(without)} 條）",
        "",
        "不是「不可能翻案」，只是 lesson 與 closure 都沒寫；由 HypothesisLead／作者補，不由 Librarian 推測。",
        "",
        ", ".join(without),
        "",
    ]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = build(args.root)
    target = args.root / "levers.md"
    if args.check:
        if not target.exists() or target.read_text(encoding="utf-8") != text:
            print("levers.md 過期：請重跑 build_levers.py", file=sys.stderr)
            return 1
        return 0
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
