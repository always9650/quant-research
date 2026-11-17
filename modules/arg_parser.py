"""arg_parser.py

CLI 參數自動從各 sub-dataclass 的 fields 產生。
格式：--{section}.{field_name}，dest='{section}__{field_name}'（雙底線）。

Hyperparameters.from_args(args) 負責將 Namespace 重建為 Hyperparameters。
"""
import argparse
import dataclasses
import typing
from typing import Literal

from modules.params import (
    SECTION_MAP,
    DataConfig, TradeConfig, NetworkConfig,
    PPOConfig, FeedbackConfig, RunConfig,
    Hyperparameters,
)


def _str_to_bool(v: str) -> bool:
    return str(v).lower() in ('true', '1', 'yes')


def _unwrap_optional(ftype):
    """Optional[X] → X；其他型別原樣返回。"""
    origin = typing.get_origin(ftype)
    if origin is typing.Union:
        args = typing.get_args(ftype)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return ftype


def _add_field_arg(parser: argparse.ArgumentParser, prefix: str,
                   f: dataclasses.Field, type_hints: dict) -> None:
    """將單一 dataclass field 加入 parser。dict 欄位跳過（太複雜，CLI 不支援）。"""
    name = f.name
    arg_flag = f"--{prefix}.{name}"
    dest = f"{prefix}__{name}"

    # 取得預設值
    if f.default is not dataclasses.MISSING:
        default = f.default
    elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        default = f.default_factory()
    else:
        default = None

    description = f.metadata.get("說明", "")
    # argparse 把 help 當 `%` 樣板展開；說明與預設值都是純文字，字面 % 一律跳脫
    help_str = f"{description} (預設: {default})".replace("%", "%%")

    ftype = type_hints.get(name)
    if ftype is None:
        return

    # 解開 Optional
    is_optional = (typing.get_origin(ftype) is typing.Union and
                   type(None) in typing.get_args(ftype))
    ftype = _unwrap_optional(ftype)
    origin = typing.get_origin(ftype)
    type_args = typing.get_args(ftype)

    # dict → 跳過（CLI 不支援巢狀 dict）
    if ftype is dict or origin is dict:
        return

    # bool
    if ftype is bool:
        parser.add_argument(arg_flag, type=_str_to_bool, default=default,
                            dest=dest, metavar='BOOL', help=help_str)
        return

    # Literal → str + choices
    if origin is Literal:
        choices = [str(a) for a in type_args]
        parser.add_argument(arg_flag, type=str, default=default,
                            dest=dest, choices=choices, help=help_str)
        return

    # List[X] → nargs='+'
    if origin is list:
        elem_type = type_args[0] if type_args else str
        parser.add_argument(arg_flag, nargs='+', type=elem_type,
                            default=default, dest=dest, help=help_str)
        return

    # Tuple[X, ...] → nargs='+' （from_args 會轉回 tuple）
    if origin is tuple:
        elem_type = type_args[0] if (type_args and type_args[0] is not ...) else int
        default_as_list = list(default) if default is not None else None
        parser.add_argument(arg_flag, nargs='+', type=elem_type,
                            default=default_as_list, dest=dest, help=help_str)
        return

    # Optional[str] / Optional[int] 等純量
    actual_type = ftype if ftype is not type(None) else str
    parser.add_argument(arg_flag, type=actual_type, default=default,
                        dest=dest, help=help_str)


def parse_args() -> argparse.Namespace:
    # ── Pre-parse：在建立完整 parser 前先取得 --config ────────────────────────
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument('--config', type=str, default=None)
    _pre_args, _ = _pre.parse_known_args()

    parser = argparse.ArgumentParser(
        description="RLHF Quant 量化交易系統。"
                    " 參數格式：--{section}.{field}，例如 --trade.leverage 2.0。"
                    " 亦可使用 --config path/to/config.yaml 載入預設值，CLI 參數優先。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--config', type=str, default=None, metavar='PATH',
        help='YAML 配置檔路徑。各區段對應 params.py 的 section 名稱（data/trade/network/ppo/feedback/run）。'
             ' CLI 參數優先，可覆蓋配置檔中的值。',
    )

    for prefix, config_cls in SECTION_MAP:
        type_hints = typing.get_type_hints(config_cls)
        group = parser.add_argument_group(f"[{prefix}] {config_cls.__name__}")
        for f in dataclasses.fields(config_cls):
            _add_field_arg(group, prefix, f, type_hints)

    # ── 載入 YAML 並設為 parser 預設值（CLI 參數可覆蓋）────────────────────
    if _pre_args.config is not None:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("請安裝 PyYAML：pip install pyyaml") from exc

        with open(_pre_args.config, 'r', encoding='utf-8') as fh:
            config_dict = yaml.safe_load(fh) or {}

        yaml_defaults: dict = {}
        for section, values in config_dict.items():
            if isinstance(values, dict):
                for key, value in values.items():
                    yaml_defaults[f"{section}__{key}"] = value

        parser.set_defaults(**yaml_defaults)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    hp = Hyperparameters.from_args(args)
    print(f"env_mode:        {hp.network.env_mode}")
    print(f"trading_direction: {hp.trade.trading_direction}")
    print(f"leverage_levels: {hp.trade.leverage_levels}")
    print(f"m_target:        {hp.network.m_target}")
    print(f"feedback_type:   {hp.feedback.feedback_type}")
    print(f"mode:            {hp.run.mode}")
