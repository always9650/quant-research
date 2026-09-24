"""lessons.yaml / instrument_fixes.yaml 讀取與驗證（build_index --check 使用）。

欄位定義見 autoresearch/schemas/lessons.schema.yaml 與 principles/platform_version.md §3。
只驗結構與交叉引用，不驗 verdict / universe 字彙（Pass 1 是機械抽取，不做判斷）。
"""
from __future__ import annotations

from pathlib import Path

import yaml

from research_index.common import FAMILIES, load_campaigns

LESSONS_FILE = "lessons.yaml"
FIXES_FILE = "instrument_fixes.yaml"
REQUIRED = ("id", "campaign", "legacy_dir", "universe", "family", "claim", "verdict", "class")
CLASSES = ("instrument_dependent", "grid_bounded", "cost_conditional", "unclassified")
FIX_REQUIRED = ("fix_commit", "date", "instrument", "bug")


def _load_list(path: Path) -> tuple[list, tuple[str, ...]]:
    """讀一個頂層為 list 的 YAML；檔案不存在回 ([], ())，由呼叫端決定是否算錯。"""
    if not path.exists():
        return [], ()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [], (f"{path.name}: YAML 解析失敗：{exc}",)
    if data is None:
        return [], ()
    if not isinstance(data, list):
        return [], (f"{path.name}: 頂層必須是 list",)
    return data, ()


def _validate_lesson(entry) -> tuple[str, ...]:
    if not isinstance(entry, dict):
        return ("條目不是 mapping",)
    errors = tuple(f"缺欄 {k}" for k in REQUIRED if not entry.get(k))
    if entry.get("class") and entry["class"] not in CLASSES:
        errors = (*errors, f"class 非法：{entry['class']}")
    if entry.get("family") and entry["family"] not in FAMILIES:
        errors = (*errors, f"family 非法：{entry['family']}")
    if entry.get("class") == "cost_conditional" and not entry.get("flips_if"):
        errors = (*errors, "cost_conditional 必填 flips_if")
    return errors


def validate_lessons(entries: list) -> tuple[str, ...]:
    errors: tuple[str, ...] = ()
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        label = entry.get("id", f"#{i}") if isinstance(entry, dict) else f"#{i}"
        errors = (*errors, *(f"{LESSONS_FILE} {label}: {e}" for e in _validate_lesson(entry)))
        if label in seen:
            errors = (*errors, f"{LESSONS_FILE} {label}: id 重複")
        seen = seen | {label}
    return errors


def validate_fixes(entries: list, lesson_ids: set[str]) -> tuple[str, ...]:
    errors: tuple[str, ...] = ()
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors = (*errors, f"{FIXES_FILE} #{i}: 條目不是 mapping")
            continue
        label = entry.get("fix_commit") or f"#{i}"
        errors = (*errors, *(f"{FIXES_FILE} {label}: 缺欄 {k}" for k in FIX_REQUIRED if not entry.get(k)))
        unknown = [lid for lid in entry.get("affected_lessons") or [] if lid not in lesson_ids]
        errors = (*errors, *(f"{FIXES_FILE} {label}: affected_lessons 引用不存在的 {lid}" for lid in unknown))
    return errors


def cross_check(campaign_lessons: dict[str, list], lessons: list) -> tuple[str, ...]:
    """lesson.campaign 必須是既有 campaign id；campaign.yaml 的 lessons 必須都在 lessons.yaml。"""
    lesson_ids = {e.get("id") for e in lessons if isinstance(e, dict)}
    orphans = tuple(
        f"{LESSONS_FILE} {e.get('id')}: campaign {e.get('campaign')} 沒有對應的 campaign.yaml"
        for e in lessons
        if isinstance(e, dict) and e.get("campaign") and e["campaign"] not in campaign_lessons
    )
    missing = tuple(
        f"campaign {cid}: lessons 列了 {lid}，但 {LESSONS_FILE} 沒有"
        for cid, lids in sorted(campaign_lessons.items())
        for lid in lids or []
        if lid not in lesson_ids
    )
    return (*orphans, *missing)


def check_all(root: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """回傳 (errors, notes)。lessons.yaml 不存在只是 note（Pass 1 前的正常狀態），不算錯。"""
    lessons, errors = _load_list(root / LESSONS_FILE)
    fixes, fix_errors = _load_list(root / FIXES_FILE)
    notes = () if (root / LESSONS_FILE).exists() else (f"{LESSONS_FILE} 不存在（Pass 1 尚未完成），略過 lesson 驗證",)
    if notes:
        return (*errors, *fix_errors), notes
    campaign_lessons = {c.id: c.get("lessons") or [] for c in load_campaigns(root) if not c.errors}
    lesson_ids = {e.get("id") for e in lessons if isinstance(e, dict)}
    errors = (*errors, *fix_errors, *validate_lessons(lessons),
              *validate_fixes(fixes, lesson_ids), *cross_check(campaign_lessons, lessons))
    return errors, notes
