import argparse
import datetime  # noqa: F401  (kept: was a module-level name before the split)
import os
import sys
import typing
from dataclasses import dataclass, field, fields
from typing import Optional, Literal, List, Tuple  # noqa: F401  (kept, as above)

if __package__ in (None, ""):
    # `python modules/params.py` runs this file as a script; make the repo root
    # importable so the sibling `modules.params_*` imports below resolve.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Config sections live in sibling modules; re-exported so existing imports keep working.
from modules.params_data import (  # noqa: E402
    DataConfig,
)
from modules.params_trade import (  # noqa: E402
    TradeConfig,
    NetworkConfig,
    PPOConfig,
)
from modules.params_run import (  # noqa: E402
    FeedbackConfig,
    RunConfig,
)


# ── 各 section 的 (prefix, class) 對應表 ──────────────────────────────────────
SECTION_MAP: List[tuple] = [
    ('data',     DataConfig),
    ('trade',    TradeConfig),
    ('network',  NetworkConfig),
    ('ppo',      PPOConfig),
    ('feedback', FeedbackConfig),
    ('run',      RunConfig),
]
SECTION_NAMES: Tuple[str, ...] = tuple(prefix for prefix, _ in SECTION_MAP)


def _build_field_owners() -> dict:
    """field name → tuple of sections that declare it (more than one = ambiguous flat name)."""
    owners: dict = {}
    for prefix, config_cls in SECTION_MAP:
        for f in fields(config_cls):
            owners.setdefault(f.name, []).append(prefix)
    return {name: tuple(secs) for name, secs in owners.items()}


_FIELD_OWNERS = _build_field_owners()


def field_section(name: str) -> str:
    """Return the one section that owns field ``name`` (e.g. ``'learning_rate'`` → ``'ppo'``).

    Raises AttributeError when no section declares it or when several do -- a flat name must
    resolve to exactly one place, otherwise reads and writes could hit different fields.
    """
    owners = _FIELD_OWNERS.get(name, ())
    if not owners:
        raise AttributeError(f"'Hyperparameters' 沒有欄位 '{name}'（不屬於任何 section）")
    if len(owners) > 1:
        raise AttributeError(f"欄位名稱 '{name}' 有歧義：同時屬於 {owners}，請用 hp.<section>.{name}")
    return owners[0]


@dataclass
class Hyperparameters:
    """所有超參數的複合容器。

    支援兩種存取方式：
      - 新式：hp.trade.leverage, hp.network.env_mode
      - 舊式（向下相容）：hp.leverage, hp.env_mode（透過 __getattr__ 代理）
    """
    data:     DataConfig     = field(default_factory=DataConfig)
    trade:    TradeConfig    = field(default_factory=TradeConfig)
    network:  NetworkConfig  = field(default_factory=NetworkConfig)
    ppo:      PPOConfig      = field(default_factory=PPOConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    run:      RunConfig      = field(default_factory=RunConfig)

    def __post_init__(self):
        # 從 env_mode 自動推導 trading_direction（longShort 系列 → long_short）
        if "longShort" in self.network.env_mode:
            self.trade.trading_direction = "long_short"
    def __getattr__(self, name: str):
        """向下相容：hp.learning_rate 代理至 hp.ppo.learning_rate。

        只在一般 attribute lookup 找不到時才觸發。
        """
        for attr in SECTION_NAMES:
            sub = self.__dict__.get(attr)
            if sub is not None and name in vars(sub):
                return getattr(sub, name)
        raise AttributeError(f"'Hyperparameters' 沒有屬性 '{name}'")

    def __setattr__(self, name: str, value) -> None:
        """與 __getattr__ 對稱：hp.learning_rate = x 寫進 hp.ppo.learning_rate。

        沒有這個方法時，扁平寫入會在 Hyperparameters 上長出影子屬性：扁平讀取拿到新值，
        hp.ppo.learning_rate（以及 from_args／_params_to_namespace 這類逐 section 讀取）仍是舊值。
        不屬於任何 section 或名稱有歧義的欄位直接 raise，不靜默新增屬性。
        """
        if name in SECTION_NAMES:
            object.__setattr__(self, name, value)
            return
        setattr(getattr(self, field_section(name)), name, value)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Hyperparameters":
        """從 argparse.Namespace 建構 Hyperparameters。

        arg_parser.py 使用 dest='{section}__{field}' 格式（雙底線）。
        """
        namespace = vars(args)
        built = {}
        for prefix, config_cls in SECTION_MAP:
            type_hints = typing.get_type_hints(config_cls)
            kwargs = {}
            for f in fields(config_cls):
                dest = f"{prefix}__{f.name}"
                if dest not in namespace:
                    continue
                val = namespace[dest]
                if val is None:
                    kwargs[f.name] = val
                    continue
                # list → tuple 轉換（適用 Tuple 型別欄位）
                ftype = type_hints.get(f.name)
                origin = typing.get_origin(ftype) if ftype else None
                if origin is tuple and isinstance(val, list):
                    val = tuple(val)
                kwargs[f.name] = val
            built[prefix] = config_cls(**kwargs)
        return cls(**built)


if __name__ == "__main__":
    hp = Hyperparameters()
    # 新式存取
    print(f"env_mode:  {hp.network.env_mode}")
    print(f"leverage:  {hp.trade.leverage}")
    # 舊式存取（向下相容）
    print(f"env_mode (compat):  {hp.env_mode}")
    print(f"leverage (compat):  {hp.leverage}")
