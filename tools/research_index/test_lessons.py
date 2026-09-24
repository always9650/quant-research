#!/usr/bin/env python3
"""lessons.yaml / instrument_fixes.yaml 驗證的單元測試（合成資料，不讀 Datas/、不連 DB）。

執行：
  uv run python tools/research_index/test_lessons.py
"""
from __future__ import annotations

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


def _root(files: dict[str, str]) -> Path:
    root = Path(tempfile.mkdtemp())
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


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"✓ {name}")
        except AssertionError as exc:
            failed += 1
            print(f"✗ {name}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
