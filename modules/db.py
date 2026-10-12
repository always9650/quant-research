"""NetGetStocks Postgres 連線：平台模組與研究工具共用的 engine 工廠。

憑證只從環境變數／repo 根目錄 `.env` 讀（`psql_ip`、`psql_port`、`psql_user`、`psql_psword`，
`psql_db` 預設 `netget_stocks`）；缺任一必要值即 raise，不回退到任何預設主機。

原本住在 `tools/tw_xsec/common.py`，`modules/us_daily.py` 因此反向依賴 `tools/`；
HH-705 移到這裡，`tools.tw_xsec.common.get_engine` 保留為 re-export。
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy import create_engine


def get_engine():
    load_dotenv()
    ip, port = os.getenv("psql_ip"), os.getenv("psql_port")
    user, pw = os.getenv("psql_user"), os.getenv("psql_psword")
    db = os.getenv("psql_db") or "netget_stocks"
    if not all((ip, port, user, pw)):
        raise RuntimeError(
            "DB credentials missing. Provide psql_ip/psql_port/psql_user/psql_psword "
            "via .env or the environment."
        )
    return create_engine(f"postgresql+psycopg2://{user}:{pw}@{ip}:{port}/{db}")
