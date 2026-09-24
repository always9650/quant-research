"""lessons.yaml / instrument_fixes.yaml 讀取與驗證（build_index --check 使用）。

欄位定義見 autoresearch/schemas/lessons.schema.yaml 與 principles/platform_version.md §3。
只驗結構與交叉引用，不驗 verdict / universe 字彙（Pass 1 是機械抽取，不做判斷）。
"""
from __future__ import annotations

from pathlib import Path

import yaml

from research_index.common import FAMILIES, Campaign, load_campaigns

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


def _validate_lesson(entry: dict) -> tuple[str, ...]:
    errors = tuple(f"缺欄 {k}" for k in REQUIRED if not entry.get(k))
    if entry.get("class") and entry["class"] not in CLASSES:
        errors = (*errors, f"class 非法：{entry['class']}")
    if entry.get("family") and entry["family"] not in FAMILIES:
        errors = (*errors, f"family 非法：{entry['family']}")
    if entry.get("class") == "cost_conditional" and not entry.get("flips_if"):
        errors = (*errors, "cost_conditional 必填 flips_if")
    return errors


def _lesson_ids(entries: list) -> set:
    return {e["id"] for e in entries if isinstance(e, dict) and e.get("id")}


def _label(entry: dict, i: int) -> str:
    """訊息用的 lesson 標籤；id 為空值時退回索引，避免印出 `None`。"""
    return str(entry["id"]) if entry.get("id") else f"#{i}"


def validate_lessons(entries: list) -> tuple[str, ...]:
    errors: tuple[str, ...] = ()
    seen: set = set()
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors = (*errors, f"{LESSONS_FILE} #{i}: 條目不是 mapping")
            continue
        lid = entry.get("id")
        label = _label(entry, i)
        errors = (*errors, *(f"{LESSONS_FILE} {label}: {e}" for e in _validate_lesson(entry)))
        if lid and lid in seen:
            errors = (*errors, f"{LESSONS_FILE} {label}: id 重複")
        seen = seen | ({lid} if lid else set())
    return errors


def validate_fixes(entries: list, lesson_ids: set | None) -> tuple[str, ...]:
    """lesson_ids 為 None＝lesson id 母體不可信（lessons.yaml 不存在或載入失敗）：
    必填欄照驗，只跳過 affected_lessons 的引用比對。"""
    errors: tuple[str, ...] = ()
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors = (*errors, f"{FIXES_FILE} #{i}: 條目不是 mapping")
            continue
        label = entry.get("fix_commit") or f"#{i}"
        errors = (*errors, *(f"{FIXES_FILE} {label}: 缺欄 {k}" for k in FIX_REQUIRED if not entry.get(k)))
        if lesson_ids is None:
            continue
        unknown = [lid for lid in entry.get("affected_lessons") or [] if lid not in lesson_ids]
        errors = (*errors, *(f"{FIXES_FILE} {label}: affected_lessons 引用不存在的 {lid}" for lid in unknown))
    return errors


def cross_check(campaigns: list[Campaign], lessons: list, lessons_trusted: bool) -> tuple[str, ...]:
    """lesson.campaign 必須是既有 campaign id；campaign.yaml 的 lessons 必須都在 lessons.yaml。

    campaign.yaml 自身有 schema 錯誤不改變「這個 campaign 存在」的事實，所以兩個方向都納入有錯的
    campaign：濾掉它們會讓其 lesson 被誤報成孤兒，其懸空 lesson 引用也跟著漏檢。
    """
    campaign_ids = {c.get("id") for c in campaigns if c.get("id")}
    orphans = tuple(
        f"{LESSONS_FILE} {_label(e, i)}: campaign {e.get('campaign')} 沒有對應的 campaign.yaml"
        for i, e in enumerate(lessons)
        if isinstance(e, dict) and e.get("campaign") and e["campaign"] not in campaign_ids
    )
    if not lessons_trusted:
        return orphans
    lesson_ids = _lesson_ids(lessons)
    missing = tuple(
        f"campaign {c.get('id')}: lessons 列了 {lid}，但 {LESSONS_FILE} 沒有"
        for c in sorted(campaigns, key=lambda c: str(c.get("id")))
        if c.get("id")
        for lid in c.get("lessons") or []
        if lid not in lesson_ids
    )
    return (*orphans, *missing)


def check_all(root: Path, campaigns: list[Campaign] | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """回傳 (errors, notes)。lessons.yaml 不存在只是 note（Pass 1 前的正常狀態），不算錯。

    campaigns 由呼叫端傳入可免去重讀一次 */campaign.yaml；未傳則自行載入。
    """
    lessons, lesson_errors = _load_list(root / LESSONS_FILE)
    fixes, fix_errors = _load_list(root / FIXES_FILE)
    has_lessons = (root / LESSONS_FILE).exists()
    trusted = has_lessons and not lesson_errors
    notes = () if has_lessons else (
        f"{LESSONS_FILE} 不存在（Pass 1 尚未完成）：略過 lesson 驗證與 affected_lessons 引用比對，"
        f"{FIXES_FILE} 必填欄仍驗",
    )
    # instrument_fixes.yaml 由儀器修正 PR 觸發，與 Pass 1 是兩條時間線：先落地也要驗必填欄。
    errors = (*lesson_errors, *fix_errors, *validate_fixes(fixes, _lesson_ids(lessons) if trusted else None))
    if not has_lessons:
        return errors, notes
    if campaigns is None:
        campaigns = load_campaigns(root)
    return (*errors, *validate_lessons(lessons), *cross_check(campaigns, lessons, trusted)), notes
