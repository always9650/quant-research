#!/usr/bin/env python3
"""common.check_data_artifacts／check_consumers 的單元測試（合成 Campaign，不讀檔）。

執行：
  uv run python tools/research_index/test_common.py
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_index.common import Campaign, check_consumers, check_data_artifacts  # noqa: E402

ROW = {"path": "tw_tristate_pools.pkl", "sha256": "0a32d57b"}


def _campaign(**data) -> Campaign:
    return Campaign(Path("x/campaign.yaml"), {"id": "TWD-DAT-099", **data})


def test_missing_after_cutoff_is_error():
    errors, notes = check_data_artifacts([_campaign(opened=dt.date(2026, 10, 15), closed=None)])
    assert len(errors) == 1 and "缺 data_artifacts" in errors[0] and not notes, (errors, notes)


def test_missing_before_cutoff_open_is_note_closed_is_silent():
    errors, notes = check_data_artifacts([
        _campaign(opened=dt.date(2026, 10, 14), closed=None),
        _campaign(opened="2026-09-01", closed=dt.date(2026, 10, 1)),
    ])
    assert not errors and len(notes) == 1, (errors, notes)


def test_present_values_validated():
    ok = [_campaign(opened="2026-10-20", data_artifacts=[ROW]),
          _campaign(opened="2026-10-20", data_artifacts="未記錄")]
    assert check_data_artifacts(ok) == ((), ())
    bad = [_campaign(opened="2026-09-01", closed="2026-09-02", data_artifacts=[]),
           _campaign(opened="2026-09-01", closed="2026-09-02", data_artifacts="unknown"),
           _campaign(opened="2026-10-20", data_artifacts=[{"path": "a.pkl"}])]
    errors, _ = check_data_artifacts(bad)
    assert len(errors) == 3 and "data_artifacts[0]" in errors[2], errors


def test_consumers_missing_after_cutoff_is_error_before_is_silent():
    errors = check_consumers([_campaign(opened=dt.date(2026, 10, 30)), _campaign(opened="2026-10-29")])
    assert len(errors) == 1 and "缺 consumers" in errors[0], errors


def test_consumers_present_values_validated():
    ok = [_campaign(opened="2026-10-30", consumers=[]),
          _campaign(opened="2026-09-01", consumers=["交易端", "ModelServer"])]
    assert check_consumers(ok) == ()
    bad = [_campaign(opened="2026-10-30", consumers="交易端"),
           _campaign(opened="2026-10-30", consumers=["交易端,ModelServer"]),
           _campaign(opened="2026-10-30", consumers=[""])]
    errors = check_consumers(bad)
    assert len(errors) == 3 and "consumers[0]" in errors[1], errors


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"✓ {name}")
        except AssertionError as exc:
            failed += 1
            print(f"✗ {name}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
