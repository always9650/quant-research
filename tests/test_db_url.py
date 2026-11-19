"""DB 連線 URL 的組法（不連 DB：只建 URL／engine 物件，不 connect）。

鎖住 `docs/data_sources.md`「資料來源」的連線規則：URL 由 `modules/db.py` 的 `build_db_url()`
逐欄組成，`load_data.py` 共用同一條路徑；環境變數名稱不變。
"""
from types import SimpleNamespace

import pytest
from sqlalchemy.engine import make_url

from modules import db, load_data

TRICKY_PASSWORD = "p@ss:w/rd%40#?"


def test_password_with_url_delimiters_round_trips():
    """密碼含 `@ : / % # ?` 不需跳脫：渲染後再解析，各欄位不變。"""
    url = db.build_db_url("db.example", "5432", "alice", TRICKY_PASSWORD, "warehouse")
    parsed = make_url(url.render_as_string(hide_password=False))
    assert parsed.password == TRICKY_PASSWORD
    assert (parsed.host, parsed.port, parsed.username, parsed.database) == (
        "db.example", 5432, "alice", "warehouse")
    assert parsed.drivername == db.DRIVERNAME


@pytest.mark.parametrize("port", ["", "54x2", None])
def test_non_integer_port_fails_fast(port):
    """psql_port 不是整數時以 ValueError 指出欄位名，而不是拼出一條壞 URL。"""
    with pytest.raises(ValueError, match="psql_port"):
        db.build_db_url("h", port, "u", "p")


def test_make_engine_does_not_connect():
    """make_engine 只建 engine（lazy），密碼原樣保留在 URL 物件中。"""
    engine = db.make_engine("h", 5432, "u", TRICKY_PASSWORD, echo=False)
    assert engine.url.password == TRICKY_PASSWORD
    engine.dispose()


def test_get_engine_reads_same_env_names(monkeypatch):
    """環境變數名稱沿用 psql_ip／psql_port／psql_user／psql_psword／psql_db（正式環境在用）。"""
    monkeypatch.setattr(db, "load_dotenv", lambda: None)
    for k, v in {"psql_ip": "h", "psql_port": "6543", "psql_user": "u",
                 "psql_psword": TRICKY_PASSWORD, "psql_db": "d"}.items():
        monkeypatch.setenv(k, v)
    engine = db.get_engine()
    assert (engine.url.host, engine.url.port, engine.url.database) == ("h", 6543, "d")
    assert engine.url.password == TRICKY_PASSWORD
    engine.dispose()


def test_get_engine_missing_credentials_raises(monkeypatch):
    """缺任一必要值即 raise，不回退到預設主機。"""
    monkeypatch.setattr(db, "load_dotenv", lambda: None)
    for k in ("psql_ip", "psql_port", "psql_user", "psql_psword"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="credentials missing"):
        db.get_engine()


def test_load_data_connect_db_goes_through_db_module(monkeypatch):
    """DataLoader._connect_db 呼叫 modules.db.make_engine，兩處不再各自拼字串。"""
    calls = []
    monkeypatch.setattr(load_data, "make_engine",
                        lambda *a, **k: calls.append((a, k)) or "engine")
    fake = SimpleNamespace(IP="h", PORT="5432", USER="u", PSWORD=TRICKY_PASSWORD, DB="d")
    assert load_data.DataLoader._connect_db(fake) == "engine"
    assert calls == [(("h", "5432", "u", TRICKY_PASSWORD, "d"), {"echo": False})]

    fake_missing = SimpleNamespace(IP="h", PORT=None, USER="u", PSWORD="p", DB="d")
    with pytest.raises(ValueError):
        load_data.DataLoader._connect_db(fake_missing)
