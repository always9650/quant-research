"""arg_parser 的 --help 必須能格式化。

argparse 把 help 字串當成 `%` 格式樣板（`%(default)s` 等）；params.py 的「說明」
metadata 有字面 `%`（例如「10%），」），未跳脫時 `main.py --help` 會丟
`ValueError: unsupported format character`。
"""
import argparse
import dataclasses
import sys
import typing
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
sys.path.insert(0, str(REPO_ROOT))

from modules import arg_parser  # noqa: E402


@dataclasses.dataclass
class _PercentConfig:
    ratio: float = dataclasses.field(
        default=0.1, metadata={"說明": "佔典型報酬的 10%），波幅 ~0.3-0.5%。"})
    label: str = dataclasses.field(
        default="5%", metadata={"說明": "預設值本身含百分號"})


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    hints = typing.get_type_hints(_PercentConfig)
    for f in dataclasses.fields(_PercentConfig):
        arg_parser._add_field_arg(parser, "x", f, hints)
    return parser


def test_literal_percent_in_description_renders():
    text = _build_parser().format_help()
    assert "10%）" in text
    assert "0.3-0.5%" in text


def test_literal_percent_in_default_renders():
    text = _build_parser().format_help()
    assert "(預設: 5%)" in text


def test_main_help_exits_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["main.py", "--help"])
    with pytest.raises(SystemExit) as exc:
        arg_parser.parse_args()
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--config" in out
    assert "--trade.leverage" in out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
