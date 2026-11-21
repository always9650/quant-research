"""NetGetStocks Postgres 連線：平台模組與研究工具共用的 engine 工廠。

連線設定只從環境變數／repo 根目錄 `.env` 讀，五個都必填：`psql_ip`、`psql_port`、`psql_user`、
`psql_psword`、`psql_db`。缺任一即 raise 並列出缺的變數名，不回退到任何預設主機或預設資料庫名
（1.14.10 前 `psql_db` 預設為內部資料庫名）。

URL 一律由 `build_db_url()` 以 `sqlalchemy.engine.URL.create` 逐欄組成：密碼含 `@ : / %`
也不需要跳脫；`modules/load_data.py` 經 `make_engine()` 共用同一條路徑，兩處不會漂移。

原本住在 `tools/tw_xsec/common.py`，`modules/us_daily.py` 因此反向依賴 `tools/`；
HH-705 移到這裡，`tools.tw_xsec.common.get_engine` 保留為 re-export。
"""
from __future__ import annotations

import os
from typing import Mapping, Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine

DRIVERNAME = "postgresql+psycopg2"
REQUIRED_ENV = ("psql_ip", "psql_port", "psql_user", "psql_psword", "psql_db")


def missing_env(settings: Mapping[str, Optional[str]]) -> list[str]:
    """Names in REQUIRED_ENV whose value is unset or empty in `settings`, in REQUIRED_ENV order."""
    return [name for name in REQUIRED_ENV if not settings.get(name)]


def build_db_url(host: str, port, user: str, password: str, database: str) -> URL:
    """Postgres URL built field by field, so `@ : / %` in the password need no escaping."""
    try:
        port_num = int(port)
    except (TypeError, ValueError) as e:
        raise ValueError(f"psql_port must be an integer, got {port!r}") from e
    if not database:
        raise ValueError("database name is required: set psql_db in .env or the environment")
    return URL.create(DRIVERNAME, username=user, password=password,
                      host=host, port=port_num, database=database)


def make_engine(host: str, port, user: str, password: str,
                database: str, **engine_kw) -> Engine:
    """The single place that turns connection settings into an engine."""
    return create_engine(build_db_url(host, port, user, password, database), **engine_kw)


def get_engine() -> Engine:
    load_dotenv()
    settings = {name: os.getenv(name) for name in REQUIRED_ENV}
    missing = missing_env(settings)
    if missing:
        raise RuntimeError(
            f"DB credentials missing: {', '.join(missing)}. "
            f"Provide {'/'.join(REQUIRED_ENV)} via .env or the environment."
        )
    return make_engine(settings["psql_ip"], settings["psql_port"], settings["psql_user"],
                       settings["psql_psword"], settings["psql_db"])
