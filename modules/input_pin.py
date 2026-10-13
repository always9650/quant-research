"""Input pins: make a frozen reading fail loudly when its input moved (HH-775 finding #12).

`tw_daily.bars` carries `price_basis` NULL = unknown for almost every historical
row (HH-132). The day the user runs NetGetStocks `scripts/rebuild_tw_daily_raw.py`,
the `close` column -- and therefore every pool built on it -- changes with no
commit in this repo. `end=` bounds the right edge of a read but not its contents,
and `code_hash` pins code, not data. Two pins close that gap:

  * **file pin** -- sha256 of a cache file (`Datas/*.pkl`), checked before it is
    read. `FROZEN_E_GROUP_SHA256` holds the values the E-group readings were
    produced from (recomputed 2026-10-13 on the `research-datas` share, 20/20 equal
    to the 2026-09-22 `_inventory/` manifest; hub forward-register draft §11.3).
  * **content pin** -- sha256 over the rows a DB read returned
    (`tools.tw_xsec.common.load_daily_panels(..., expect_content_sha256=)`), so a
    re-run against a rebuilt `tw_daily` raises instead of silently reading a
    different pool.

Every pin is opt-in: callers that pass nothing behave exactly as before.
"""
from __future__ import annotations

import hashlib
import os

import pandas as pd

# basename -> sha256, E-group golden inputs (hub forward-register draft §11.3).
FROZEN_E_GROUP_SHA256 = {
    "tw_xsec_exec.pkl": "9b6f5b19a223280c8742614353257063018e746161ca368f84de6adde8803a5f",
    "tw_xsec_exec_20260904_studyA.pkl": "8bff4730657272170e35a2d826badbd441a2ea8577e8d47775102152ef35d051",
    "tw_xsec_v5_daily.pkl": "6ce9b3fa0127bce51fbcd957ed57fab1e244574ab91c2b7f0ce5050fe7198934",
    "us_daily.pkl": "ebadd24270853c8dd3d0efdea2a90696f11219aa0cd4f1de8646e415c78458da",
    "tw_strong_move_panels.pkl": "47848904e4dcbd9c077a18a2ad12b493258573bc325dea50bd85d65a4b7a80b0",
    "tw_strong_move_intraday.pkl": "8b8693776295410705556e00006467ba584bf38a09f014d953c72e04a1be914f",
    "tw_min_close_panel.pkl": "a0f70b2e25cadad7b22a6781e113765c0581d1ffc56dbccf085a9818c1f304ff",
    "tw_tristate_exec.pkl": "e2df2eadcc40182c13747c8f783266d994c1ccfabadf366e5adfd61a02b29a24",
    "tw_tristate_pools.pkl": "0a32d57b0ed438bf623082839a33fe9da30c98545a5c45c9df06c0dd41730e60",
    "tw_tristate_panels.pkl": "fd2315a9704e1e5a50918a8faaf4b143a0c29c0e116203a4275639e063bae3c3",
    "tw_tristate_t001_masks.pkl": "d9927f26ca04bcd35e60746337207ac394398edeadb9f69f2737c2dc9f79ef34",
    "tw_tristate_leader.pkl": "441b7ff2d44e49751b3c77385bc3014f5c244157467c216aa6c98e46c683d375",
    "tw_us_prevnight.pkl": "ed5310f388bfb3806c248d7bda9a3df279f01edfe987abe2e69204a9a29a1576",
    "tw_hd_HD002_scores.pkl": "e92ceca5e3e926bca5fbd1fe36365660e22e2265b93b691a543a3ef491a050df",
    "tw_hd_HD011_scores.pkl": "1d3182a943ef951a28070420b15e5e0b015b97a62cb2bcbefc9ae8b9d97f311b",
    "tw_hd_features_1300.pkl": "7beb57cf83852539fb0fe03c37dc77608164b2860747fba13cd4d03b292549a2",
    "tw_operator_short_exec_dev.pkl": "d20e95b2487a9b59019b075bc1a339223eb7eee2d740b6827e92b6156da0cda8",
    "tw_operator_short_exec_spent2025.pkl": "662ad3f762a75d349f2d423e2ae212ba8527c99ef6409c545b94d8ef2b9de77a",
    "tw_daytrade_borrow_fee.pkl": "7ce872898141bc94fe67bf40ab479f6751432fec3db1ff91bcfeed874dbe9d43",
    "tw_industry.pkl": "061e455099edb12ba7df44642a83cb378549a007dc3d904642d8e53fb2207177",
}

# A prefix shorter than this pins nothing worth the name.
MIN_PIN_HEX = 12


class InputPinError(RuntimeError):
    """The input a pinned reading depends on is not the one it was frozen on."""


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _match(actual: str, expected: str, what: str) -> None:
    exp = expected.strip().lower()
    if len(exp) < MIN_PIN_HEX:
        raise ValueError(f"{what}: pin {expected!r} is shorter than {MIN_PIN_HEX} hex chars")
    if not actual.startswith(exp):
        raise InputPinError(f"{what}: sha256 {actual[:16]}... != pinned {exp[:16]}...")


def verify_file(path: str, expected: str | None) -> str:
    """Return the file's sha256; raise `InputPinError` if `expected` (full or prefix) differs.

    `expected="frozen"` looks the basename up in `FROZEN_E_GROUP_SHA256`."""
    actual = file_sha256(path)
    if expected is None:
        return actual
    if expected == "frozen":
        name = os.path.basename(path)
        if name not in FROZEN_E_GROUP_SHA256:
            raise KeyError(f"{name} has no entry in FROZEN_E_GROUP_SHA256")
        expected = FROZEN_E_GROUP_SHA256[name]
    _match(actual, expected, path)
    return actual


def frame_sha256(df: pd.DataFrame, sort_by: list[str]) -> str:
    """Order-independent content hash of a long frame (row order from SQL is not stable).

    Built on `pd.util.hash_pandas_object`, whose output is not promised stable across pandas
    releases: a content pin is only comparable under the pandas version (uv.lock) that produced it.
    A pin mismatch right after a pandas upgrade means "re-pin", not "the data changed".
    """
    d = df.sort_values(sort_by, kind="mergesort").reset_index(drop=True)
    h = hashlib.sha256()
    h.update(",".join(map(str, d.columns)).encode())
    h.update(pd.util.hash_pandas_object(d, index=False).values.tobytes())
    return h.hexdigest()


def verify_content(actual: str, expected: str | None, what: str) -> None:
    if expected is not None:
        _match(actual, expected, what)
