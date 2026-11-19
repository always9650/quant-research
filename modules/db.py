"""NetGetStocks Postgres 連線：平台模組與研究工具共用的 engine 工廠。

憑證只從環境變數／repo 根目錄 `.env` 讀（`psql_ip`、`psql_port`、`psql_user`、`psql_psword`，
`psql_db` 預設 `netget_stocks`）；缺任一必要值即 raise，不回退到任何預設主機。

URL 一律由 `build_db_url()` 以 `sqlalchemy.engine.URL.create` 逐欄組成：密碼含 `@ : / %`
也不需要跳脫；`modules/load_data.py` 經 `make_engine()` 共用同一條路徑，兩處不會漂移。

原本住在 `tools/tw_xsec/common.py`，`modules/us_daily.py` 因此反向依賴 `tools/`；
HH-705 移到這裡，`tools.tw_xsec.common.get_engine` 保留為 re-export。
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine

DEFAULT_DB = "netget_stocks"
DRIVERNAME = "postgresql+psycopg2"


def build_db_url(host: str, port, user: str, password: str, database: str = DEFAULT_DB) -> URL:
    """Postgres URL built field by field, so `@ : / %` in the password need no escaping."""
    try:
        port_num = int(port)
    except (TypeError, ValueError) as e:
        raise ValueError(f"psql_port must be an integer, got {port!r}") from e
    return URL.create(DRIVERNAME, username=user, password=password,
                      host=host, port=port_num, database=database)


def make_engine(host: str, port, user: str, password: str,
                database: str = DEFAULT_DB, **engine_kw) -> Engine:
    """The single place that turns connection settings into an engine."""
    return create_engine(build_db_url(host, port, user, password, database), **engine_kw)


def get_engine() -> Engine:
    load_dotenv()
    ip, port = os.getenv("psql_ip"), os.getenv("psql_port")
    user, pw = os.getenv("psql_user"), os.getenv("psql_psword")
    db = os.getenv("psql_db") or DEFAULT_DB
    if not all((ip, port, user, pw)):
        raise RuntimeError(
            "DB credentials missing. Provide psql_ip/psql_port/psql_user/psql_psword "
            "via .env or the environment."
        )
    return make_engine(ip, port, user, pw, db)
