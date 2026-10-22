"""build_levers 單元測試（合成資料）。執行：uv run pytest tools/research_index/test_levers.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index import build_levers  # noqa: E402
from research_index.build_levers import UNCLASSIFIED, build  # noqa: E402


def _root(tmp_path: Path, lessons: str, closure: str = "") -> Path:
    root = tmp_path / "autoresearch"
    (root / "x").mkdir(parents=True)
    (root / "lessons.yaml").write_text(lessons, encoding="utf-8")
    (root / "x" / "closure.md").write_text(closure, encoding="utf-8")
    return root


LESSONS = """\
- {id: L-1, claim: a, verdict: NoGo, links: {closure: autoresearch/x/closure.md}}
- {id: L-2, claim: b, verdict: NoGo, flips_if: "maker 成本降到 7bp", links: {}}
- {id: L-3, claim: c, verdict: NoGo, flips_if: "天氣變好", links: {}}
- {id: L-4, claim: d, verdict: NoGo, links: {}}
"""


def test_build_groups_by_lever(tmp_path):
    text = build(_root(tmp_path, LESSONS, "復活條件 = 換選點資訊源\n其他\n"))
    assert "新資訊源" in text and "L-1" in text
    assert "成本結構" in text and "L-2" in text
    assert UNCLASSIFIED in text and "L-3" in text
    assert "沒有記載翻案條件（1 條）" in text and "L-4" in text
    assert "(x/closure.md)" in text  # 連結相對 autoresearch/


def test_closure_condition_spanning_lines(tmp_path):
    lessons = "- {id: L-1, claim: a, verdict: NoGo, links: {closure: autoresearch/x/closure.md}}\n"
    closure = "復活條件 收緊為:天氣必須變好(門檻:\npredicted IQR ≪ 邊際 IQR),\n或成本 <1bp/RT。\n\n其他\n"
    text = build(_root(tmp_path, lessons, closure))
    assert "或成本 <1bp/RT。" in text
    assert "## 成本結構" in text


def test_closure_condition_starts_after_halfwidth_semicolon(tmp_path):
    lessons = "- {id: L-1, claim: a, verdict: NoGo, links: {closure: autoresearch/x/closure.md}}\n"
    closure = "前句結論;復活條件 = 成本 <1bp/RT。\n"
    text = build(_root(tmp_path, lessons, closure))
    assert "復活條件 = 成本 <1bp/RT。" in text
    assert "前句結論" not in text


def test_named_paragraph_only_counts_for_that_lesson(tmp_path):
    lessons = (
        "- {id: L-A-1, claim: a, verdict: NoGo, links: {closure: autoresearch/x/closure.md}}\n"
        "- {id: L-A-2, claim: b, verdict: NoGo, links: {closure: autoresearch/x/closure.md}}\n"
    )
    text = build(_root(tmp_path, lessons, "- **L-A-2** 復活條件 換新資訊源。\n"))
    body = text.split("沒有記載翻案條件")[0]
    assert "**L-A-2**" in body and "**L-A-1**" not in body


def test_non_flipping_verdict_is_skipped(tmp_path):
    lessons = "- {id: L-1, claim: a, verdict: Keep, links: {closure: autoresearch/x/closure.md}}\n"
    text = build(_root(tmp_path, lessons, "復活條件 換新資訊源。\n"))
    assert "沒有記載翻案條件（1 條）" in text


def test_check_detects_stale_file(tmp_path, monkeypatch):
    root = _root(tmp_path, LESSONS)
    (root / "levers.md").write_text("stale", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(root), "--check"])
    assert build_levers.main() == 1
