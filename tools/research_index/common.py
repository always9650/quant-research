"""campaign.yaml 讀取與驗證（build_index / org_funnel 共用）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

REQUIRED = ("id", "legacy_dir", "title", "universe", "family", "stage", "status")
STAGES = ("exploratory", "confirmatory", "forward", "live")
STATUSES = ("planned", "active", "paused", "closed")
FAMILIES = ("representation", "label", "horizon", "regime", "microstructure", "event", "macro",
            "execution", "portfolio", "instrument", "data", "reward", "network", "ppo")


@dataclass(frozen=True)
class Campaign:
    path: Path
    data: dict
    errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def id(self) -> str:
        return str(self.data.get("id", "?"))

    def get(self, key: str, default=None):
        return self.data.get(key, default)


def _validate(data: dict) -> tuple[str, ...]:
    errors = [f"缺欄 {k}" for k in REQUIRED if not data.get(k)]
    if data.get("stage") not in STAGES:
        errors = [*errors, f"stage 非法：{data.get('stage')}"]
    if data.get("status") not in STATUSES:
        errors = [*errors, f"status 非法：{data.get('status')}"]
    if data.get("family") not in FAMILIES:
        errors = [*errors, f"family 非法：{data.get('family')}"]
    return tuple(errors)


DATA_ARTIFACTS_SINCE = "2026-10-15"
"""這天起開的 campaign 缺 `data_artifacts` 即報錯（HH-889）。規則 2026-10-14 隨 HH-923 落地，
當天與之前開、仍未結案的 campaign 只出 note：沒有證據不得回填猜測值（data_contracts.md §4.3）。"""
DATA_ARTIFACTS_UNRECORDED = "未記錄"


def _data_artifacts_error(value) -> str | None:
    if value == DATA_ARTIFACTS_UNRECORDED:
        return None
    if not isinstance(value, list) or not value:
        return f"data_artifacts 必須是非空清單或「{DATA_ARTIFACTS_UNRECORDED}」，拿到 {value!r}"
    for i, item in enumerate(value):
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            return f"data_artifacts[{i}] 必須是含 path、sha256 的 mapping"
    return None


def check_data_artifacts(campaigns: list[Campaign]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """回傳 (errors, notes)：有寫就驗格式；缺欄時，`opened` ≥ DATA_ARTIFACTS_SINCE 是錯誤，其餘未結案的是 note。"""
    errors: list[str] = []
    notes: list[str] = []
    for c in campaigns:
        if "data_artifacts" in c.data:
            err = _data_artifacts_error(c.get("data_artifacts"))
            if err:
                errors.append(f"{c.id}: {err}")
        elif str(c.get("opened") or "") >= DATA_ARTIFACTS_SINCE:
            errors.append(f"{c.id}: 缺 data_artifacts（{DATA_ARTIFACTS_SINCE} 起開的 campaign 必填，data_contracts.md §4.3）")
        elif c.get("closed") is None:
            notes.append(f"{c.id}: 未結案但缺 data_artifacts（2026-10-14 起必填）；有證據就補，沒有就寫「{DATA_ARTIFACTS_UNRECORDED}」")
    return tuple(errors), tuple(notes)


CONSUMERS_SINCE = "2026-10-30"
"""這天起開的 campaign 缺 `consumers` 即報錯（HH-1637：研究 → 參數接線第 1 步）。之前開的不追溯；
沒有下游就寫 `consumers: []`，不省略——省略與「沒人用」分不開。"""


def _consumers_error(value) -> str | None:
    if not isinstance(value, list):
        return f"consumers 必須是 agent 名清單（沒有下游寫 []），拿到 {value!r}"
    for i, name in enumerate(value):
        if not isinstance(name, str) or not name.strip() or "," in name:
            return f"consumers[{i}] 必須是單一 agent 名（非空字串、不含逗號），拿到 {name!r}"
    return None


def check_consumers(campaigns: list[Campaign]) -> tuple[str, ...]:
    """有寫就驗格式；缺欄且 `opened` ≥ CONSUMERS_SINCE 是錯誤，之前開的不報。"""
    errors: list[str] = []
    for c in campaigns:
        if "consumers" in c.data:
            err = _consumers_error(c.get("consumers"))
            if err:
                errors.append(f"{c.id}: {err}")
        elif str(c.get("opened") or "") >= CONSUMERS_SINCE:
            errors.append(f"{c.id}: 缺 consumers（{CONSUMERS_SINCE} 起開的 campaign 必填，_common.md §12.5）")
    return tuple(errors)


def load_campaigns(root: Path) -> list[Campaign]:
    """讀 root 下所有 */campaign.yaml（不含 schemas/）；解析失敗也回傳一筆帶 errors 的 Campaign。"""
    found = sorted(p for p in root.glob("*/campaign.yaml") if p.parent.name != "schemas")
    campaigns: list[Campaign] = []
    for path in found:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            campaigns = [*campaigns, Campaign(path, {}, (f"YAML 解析失敗：{exc}",))]
            continue
        if not isinstance(data, dict):
            campaigns = [*campaigns, Campaign(path, {}, ("頂層不是 mapping",))]
            continue
        campaigns = [*campaigns, Campaign(path, data, _validate(data))]
    return campaigns
