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
