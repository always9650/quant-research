#!/usr/bin/env python3
"""lessons.yaml / instrument_fixes.yaml 驗證的單元測試（合成資料，不讀 Datas/、不連 DB）。

執行：
  uv run python tools/research_index/test_lessons.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index.lessons import check_all  # noqa: E402

CAMPAIGN = """\
id: BTC1M-LBL-001
legacy_dir: btcusdt_1min_mcts_oracle
title: t
universe: btc_1m
family: label
stage: confirmatory
status: closed
lessons: [L-A-01]
"""

LESSON_OK = """\
- id: L-A-01
  campaign: BTC1M-LBL-001
  legacy_dir: btcusdt_1min_mcts_oracle
  universe: btc_1m
  family: label
  claim: c
  verdict: NoGo
  class: unclassified
"""


TEMP_ROOTS: list[Path] = []


def _root(files: dict[str, str]) -> Path:
    root = Path(tempfile.mkdtemp(prefix="research_index_test_"))
    TEMP_ROOTS.append(root)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _errors(files: dict[str, str]) -> tuple[str, ...]:
    return check_all(_root(files))[0]


def test_valid_set_has_no_errors():
    errors, notes = check_all(_root({"x/campaign.yaml": CAMPAIGN, "lessons.yaml": LESSON_OK,
                                     "instrument_fixes.yaml": "[]\n"}))
    assert errors == (), errors
    assert notes == (), notes


def test_missing_lessons_file_is_a_note_not_an_error():
    errors, notes = check_all(_root({"x/campaign.yaml": CAMPAIGN.replace("[L-A-01]", "[]")}))
    assert errors == (), errors
    assert any("lessons.yaml" in n for n in notes), notes


def test_top_level_must_be_a_list():
    assert any("list" in e for e in _errors({"lessons.yaml": "id: L-A-01\n"}))


def test_missing_field_bad_class_and_duplicate_id():
    bad = LESSON_OK.replace("  claim: c\n", "").replace("unclassified", "maybe")
    errors = _errors({"x/campaign.yaml": CAMPAIGN, "lessons.yaml": bad + bad})
    assert any("claim" in e for e in errors), errors
    assert any("class" in e and "maybe" in e for e in errors), errors
    assert any("重複" in e for e in errors), errors


def test_cost_conditional_requires_flips_if():
    lesson = LESSON_OK.replace("unclassified", "cost_conditional")
    assert any("flips_if" in e for e in _errors({"x/campaign.yaml": CAMPAIGN, "lessons.yaml": lesson}))


def test_cross_reference_both_directions():
    orphan = LESSON_OK.replace("campaign: BTC1M-LBL-001", "campaign: BTC1M-LBL-999")
    errors = _errors({"x/campaign.yaml": CAMPAIGN.replace("[L-A-01]", "[L-A-01, L-A-02]"),
                      "lessons.yaml": orphan})
    assert any("BTC1M-LBL-999" in e for e in errors), errors
    assert any("L-A-02" in e for e in errors), errors


def test_instrument_fixes_fields_and_lesson_refs():
    fixes = "- fix_commit: 0b5aac7\n  date: 2026-08-18\n  instrument: tools/x.py\n  affected_lessons: [L-Z-99]\n"
    errors = _errors({"x/campaign.yaml": CAMPAIGN, "lessons.yaml": LESSON_OK,
                      "instrument_fixes.yaml": fixes})
    assert any("bug" in e for e in errors), errors
    assert any("L-Z-99" in e for e in errors), errors


def test_fixes_required_fields_checked_without_lessons_file():
    """instrument_fixes.yaml 先於 lessons.yaml 落地時，必填欄仍要驗（只跳過引用比對）。"""
    fixes = "- fix_commit: 0b5aac7\n  date: 2026-08-18\n  affected_lessons: [L-Z-99]\n"
    errors = _errors({"x/campaign.yaml": CAMPAIGN.replace("[L-A-01]", "[]"), "instrument_fixes.yaml": fixes})
    assert any("instrument" in e for e in errors), errors
    assert any("bug" in e for e in errors), errors
    assert not any("L-Z-99" in e for e in errors), errors


def test_campaign_with_schema_errors_still_counts_as_existing():
    """campaign.yaml 有 schema 錯 ≠ 不存在：其 lesson 不該被誤判成孤兒，懸空引用也不該漏檢。"""
    broken = CAMPAIGN.replace("stage: confirmatory", "stage: bogus").replace("[L-A-01]", "[L-A-01, L-A-02]")
    errors = _errors({"x/campaign.yaml": broken, "lessons.yaml": LESSON_OK})
    assert not any("沒有對應的 campaign.yaml" in e for e in errors), errors
    assert any("L-A-02" in e for e in errors), errors


def test_broken_lessons_file_does_not_forge_missing_refs():
    """lessons.yaml 載入失敗時 lesson id 母體不可信，不該把每個 campaign 引用都報成不存在。"""
    errors = _errors({"x/campaign.yaml": CAMPAIGN, "lessons.yaml": "id: L-A-01\n"})
    assert any("list" in e for e in errors), errors
    assert not any("lessons 列了" in e for e in errors), errors


def test_null_ids_do_not_collide():
    """多筆空 id 各自報缺欄，不該互相誤報 id 重複。

    campaign 指向不存在的 id，讓 cross_check 的 orphan 分支也跟著觸發——標籤退化成 `None`
    的路徑有兩條（validate_lessons 與 cross_check），fixture 必須兩條都走到。
    """
    anon = LESSON_OK.replace("- id: L-A-01", "- id:").replace("BTC1M-LBL-001", "BTC1M-LBL-999")
    errors = _errors({"x/campaign.yaml": CAMPAIGN.replace("[L-A-01]", "[]"), "lessons.yaml": anon + anon})
    assert any("缺欄 id" in e for e in errors), errors
    assert any("沒有對應的 campaign.yaml" in e for e in errors), errors
    assert not any("重複" in e for e in errors), errors
    assert not any("None" in e for e in errors), errors


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    try:
        for name, fn in tests:
            try:
                fn()
                print(f"✓ {name}")
            except AssertionError as exc:
                failed += 1
                print(f"✗ {name}: {exc}")
    finally:
        for root in TEMP_ROOTS:
            shutil.rmtree(root, ignore_errors=True)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
