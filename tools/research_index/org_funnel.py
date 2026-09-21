#!/usr/bin/env python3
"""org_funnel.py — 季度 org review 的資料：各角色／universe 的漏斗（Librarian 專用）。

漏斗定義（campaign 層級）：提出（全部）→ exploratory → confirmatory → forward → live。
一個 campaign 的「到達階段」= 其 stage 欄；status=closed 且 verdict 非 Go/Keep/Converge 者計入「在該階段止步」。

用法：
  uv run python tools/research_index/org_funnel.py [--since YYYY-MM-DD] [--md]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index.common import STAGES, Campaign, load_campaigns  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "autoresearch"
POSITIVE = {"Go", "Keep", "Converge"}


def _opened(c: Campaign) -> date | None:
    value = c.get("opened")
    return value if isinstance(value, date) else None


def funnel(campaigns: list[Campaign], key: str) -> dict[str, Counter]:
    """回傳 {group: Counter(stage→到達數)}；到達 = stage 索引 ≥ 該階段。"""
    table: dict[str, Counter] = {}
    for c in campaigns:
        group = str(c.get(key) or "—")
        reached = STAGES.index(c.get("stage")) if c.get("stage") in STAGES else -1
        counter = table.get(group, Counter())
        counter = counter + Counter({s: 1 for i, s in enumerate(STAGES) if i <= reached})
        table = {**table, group: counter + Counter({"total": 1})}
    return table


def render_md(campaigns: list[Campaign], since: date | None) -> str:
    scope = [c for c in campaigns if not c.errors and (since is None or (_opened(c) or date.min) >= since)]
    lines = [f"## 研究漏斗（{'自 ' + str(since) if since else '全部'}；{len(scope)} 個 campaign）", ""]
    for key, label in (("owner", "依 owner／角色"), ("universe", "依 universe"), ("family", "依 family")):
        lines = [*lines, f"### {label}", "", "| group | total | " + " | ".join(STAGES) + " |", "|---|---|" + "---|" * len(STAGES)]
        for group, counter in sorted(funnel(scope, key).items()):
            lines = [*lines, f"| {group} | {counter['total']} | " + " | ".join(str(counter[s]) for s in STAGES) + " |"]
        lines = [*lines, ""]
    stalled = [c for c in scope if c.get("status") in ("active", "paused")]
    lines = [*lines, f"### 進行中 / 暫停（{len(stalled)}）", "", *(f"- {c.id} `{c.get('status')}` {c.get('title')}" for c in stalled), ""]
    positive = [c for c in scope if c.get("verdict") in POSITIVE]
    lines = [*lines, f"### 正向裁決（{len(positive)}）", "", *(f"- {c.id} {c.get('verdict')}：{c.get('verdict_one_liner', '')}" for c in positive), ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", type=date.fromisoformat, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    campaigns = load_campaigns(args.root)
    sys.stdout.write(render_md(campaigns, args.since))
    return 0


if __name__ == "__main__":
    sys.exit(main())
