#!/usr/bin/env python3
"""build_levers 單元測試（合成資料）。執行：uv run python tools/research_index/test_levers.py"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index.build_levers import UNCLASSIFIED, build  # noqa: E402

LESSONS = """\
- {id: L-1, claim: a, verdict: NoGo, links: {closure: autoresearch/x/closure.md}}
- {id: L-2, claim: b, verdict: NoGo, flips_if: "maker 成本降到 7bp", links: {}}
- {id: L-3, claim: c, verdict: NoGo, flips_if: "天氣變好", links: {}}
- {id: L-4, claim: d, verdict: NoGo, links: {}}
"""


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "autoresearch"
        (root / "x").mkdir(parents=True)
        (root / "lessons.yaml").write_text(LESSONS, encoding="utf-8")
        (root / "x" / "closure.md").write_text("復活條件 = 換選點資訊源\n其他\n", encoding="utf-8")
        text = build(root)
    assert "新資訊源" in text and "L-1" in text
    assert "成本結構" in text and "L-2" in text
    assert UNCLASSIFIED in text and "L-3" in text
    assert "沒有記載翻案條件（1 條）" in text and "L-4" in text
    print("ok")


if __name__ == "__main__":
    main()
