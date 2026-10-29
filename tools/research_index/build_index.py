#!/usr/bin/env python3
"""build_index.py — 從 autoresearch/*/campaign.yaml 生成 autoresearch/index.md（不手寫）。

用法：
  uv run python tools/research_index/build_index.py            # 寫 autoresearch/index.md
  uv run python tools/research_index/build_index.py --check    # 只驗證 campaign.yaml（含 data_artifacts、consumers）、lessons.yaml、instrument_fixes.yaml，不寫；有錯誤 exit 1
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index.common import Campaign, check_consumers, check_data_artifacts, load_campaigns  # noqa: E402
from research_index.lessons import check_all as check_lessons  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "autoresearch"
COLUMNS = ("id", "stage", "status", "verdict", "title", "lessons", "consumers", "closed", "legacy_dir")


def _row(c: Campaign) -> str:
    lessons = ", ".join(c.get("lessons") or []) or "—"
    consumers = ", ".join(c.get("consumers") or []) or "—"
    link = f"[{c.get('legacy_dir')}]({c.get('legacy_dir')}/)"
    cells = (c.id, c.get("stage", "—"), c.get("status", "—"), c.get("verdict") or "—",
             str(c.get("title", "")).replace("|", "／"), lessons, consumers, str(c.get("closed") or "—"), link)
    return "| " + " | ".join(cells) + " |"


def _section(title: str, rows: list[Campaign]) -> list[str]:
    if not rows:
        return []
    header = "| " + " | ".join(COLUMNS) + " |\n|" + "---|" * len(COLUMNS)
    return [f"### {title}（{len(rows)}）", "", header, *(_row(c) for c in rows), ""]


def render(campaigns: list[Campaign]) -> str:
    valid = [c for c in campaigns if not c.errors]
    by_universe: dict[str, list[Campaign]] = {}
    for c in sorted(valid, key=lambda c: c.id):
        by_universe = {**by_universe, c.get("universe"): [*by_universe.get(c.get("universe"), []), c]}
    lines = [
        "# 研究索引（自動生成，勿手改）",
        "",
        f"> 由 `tools/research_index/build_index.py` 於 {date.today()} 從 {len(valid)} 份 `campaign.yaml` 生成。"
        " 座標系見 `schemas/campaign.schema.yaml`；lesson 明細見 `lessons.yaml`；代號見 `GLOSSARY.md`。",
        "",
        "## 依 universe",
        "",
    ]
    for universe, rows in sorted(by_universe.items()):
        lines = [*lines, *_section(universe, rows)]
    active = [c for c in valid if c.get("status") in ("active", "paused")]
    lines = [*lines, "## 進行中 / 暫停", "", *(_section("active + paused", active) or ["（無）", ""])]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="只驗證，不寫檔")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()

    campaigns = load_campaigns(args.root)
    bad = [c for c in campaigns if c.errors]
    for c in bad:
        print(f"✗ {c.path.relative_to(args.root)}: " + "; ".join(c.errors), file=sys.stderr)
    artifact_errors, artifact_notes = check_data_artifacts(campaigns)
    for line in (*(f"✗ {e}" for e in artifact_errors), *(f"· {n}" for n in artifact_notes)):
        print(line, file=sys.stderr)
    consumer_errors = check_consumers(campaigns)
    for e in consumer_errors:
        print(f"✗ {e}", file=sys.stderr)
    print(f"campaign.yaml：{len(campaigns)} 份，{len(bad)} 份有錯；data_artifacts {len(artifact_errors)} 項錯誤；"
          f"consumers {len(consumer_errors)} 項錯誤", file=sys.stderr)
    lesson_errors, notes = check_lessons(args.root, campaigns)
    for line in (*(f"✗ {e}" for e in lesson_errors), *(f"· {n}" for n in notes)):
        print(line, file=sys.stderr)
    print(f"lessons / instrument_fixes：{len(lesson_errors)} 項錯誤", file=sys.stderr)
    failed = bool(bad or artifact_errors or consumer_errors or lesson_errors)
    if args.check:
        return 1 if failed else 0
    out = args.root / "index.md"
    out.write_text(render(campaigns), encoding="utf-8")
    print(f"寫入 {out}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
