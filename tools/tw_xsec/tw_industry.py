"""Industry codes for TW symbols, and the categorical map onto US series.

design.md §5.2.3 lists three legal channels for US data in the selector's X.
Channel 1 is the categorical industry map: a semiconductor name gets last
night's SOXX, an Apple-chain name gets AAPL, everyone else gets SPY. It is a
MAP, not an estimated beta -- §6.5 C already showed per-stock betas to the US
are estimation noise (split-half rho +0.097), so nothing here is fitted.

Sources (official, free, no key):
    TWSE  https://openapi.twse.com.tw/v1/opendata/t187ap03_L      listed
    TPEx  https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O   OTC
Both return the exchange's own 產業別 code. Cached to Datas/tw_industry.pkl.

The Apple-chain (蘋概) set is a hand-curated static list of names that Taiwan
media and Apple's own supplier list have carried for years. It is written down
with hindsight, which is a mild look-ahead on the SET (not on any price); the
junk arm in g2_meta_ind.py permutes the map across symbols to price that.

    uv run python tools/tw_xsec/tw_industry.py
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd
import requests

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.path.join(PROJECT_ROOT, "Datas", "tw_industry.pkl")

TWSE_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
TPEX_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"

# TWSE/TPEx 產業別 codes (shared numbering)
IND_NAME = {
    "01": "水泥", "02": "食品", "03": "塑膠", "04": "紡織", "05": "電機機械", "06": "電器電纜",
    "08": "玻璃陶瓷", "09": "造紙", "10": "鋼鐵", "11": "橡膠", "12": "汽車", "14": "建材營造",
    "15": "航運", "16": "觀光", "17": "金融保險", "18": "貿易百貨", "20": "其他", "21": "化學",
    "22": "生技醫療", "23": "油電燃氣", "24": "半導體", "25": "電腦及週邊", "26": "光電",
    "27": "通信網路", "28": "電子零組件", "29": "電子通路", "30": "資訊服務", "31": "其他電子",
    "32": "文化創意", "33": "農業科技", "34": "電子商務", "35": "綠能環保", "36": "數位雲端",
    "37": "運動休閒", "38": "居家生活",
}
ELECTRONICS = {"25", "26", "27", "28", "29", "30", "31"}

# 蘋概 -- hand-curated, static. See module docstring for the caveat.
APPLE_CHAIN = {
    "2330", "2317", "3008", "2382", "4938", "2354", "2474", "3406", "6269", "4958",
    "2313", "3044", "2392", "6176", "2327", "3673", "6153", "2383", "8046", "3037",
    "2449", "2301", "2385", "6213", "3533", "4915", "3231", "3711", "3105", "6121",
    "3211", "2439", "4966", "6290", "3023",
}


def fetch() -> pd.DataFrame:
    L = pd.DataFrame(requests.get(TWSE_URL, timeout=60).json())
    L = L[["公司代號", "公司簡稱", "產業別"]]
    L.columns = ["sym", "name", "ind"]
    L["mkt"] = "TWSE"
    O = pd.DataFrame(requests.get(TPEX_URL, timeout=60).json())
    O = O[["SecuritiesCompanyCode", "CompanyAbbreviation", "SecuritiesIndustryCode"]]
    O.columns = ["sym", "name", "ind"]
    O["mkt"] = "TPEx"
    df = pd.concat([L, O], ignore_index=True)
    df["sym"] = df.sym.astype(str).str.strip()
    df["ind"] = df.ind.astype(str).str.strip().str.zfill(2)
    df["ind_name"] = df.ind.map(IND_NAME).fillna("未知")
    return df.drop_duplicates("sym").set_index("sym")


def load(cache: str = CACHE) -> pd.DataFrame:
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    df = fetch()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    df.to_pickle(cache)
    return df


def us_map(symbols, ind: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per symbol: industry code, group, mapped US series, Apple-chain flag.

    group  semi  -> SOXX      (24)
           elec  -> AAPL      (25-31, Apple-chain names regardless of code)
           fin   -> SPY       (17)   -- no sector ETF in the cache; SPY stands in
           other -> SPY
    ETFs and anything the exchanges do not list get group 'other'.
    """
    ind = load() if ind is None else ind
    rows = []
    for s in symbols:
        code = ind.ind.get(s, "")
        apple = s in APPLE_CHAIN
        if apple or code in ELECTRONICS and code != "24":
            grp, us = "elec", "AAPL"
        elif code == "24":
            grp, us = "semi", "SOXX"
        elif code == "17":
            grp, us = "fin", "SPY"
        else:
            grp, us = "other", "SPY"
        if code == "24" and apple:      # 2330 / 3711 etc.: semiconductor wins for the map
            grp, us = "semi", "SOXX"
        rows.append(dict(sym=s, ind=code or "--", ind_name=IND_NAME.get(code, "未列"),
                         group=grp, us=us, apple=apple))
    return pd.DataFrame(rows).set_index("sym")


if __name__ == "__main__":
    df = load()
    print(f"{len(df)} companies cached at {CACHE}")
    ex = pd.read_pickle(os.path.join(PROJECT_ROOT, "Datas", "tw_xsec_exec.pkl"))
    m = us_map(sorted(ex.sym.unique()), df)
    print(m.group.value_counts().to_string())
    print(m.us.value_counts().to_string())
    print(f"apple-chain flagged: {int(m.apple.sum())}")
    print(m[m.ind == "--"].index.tolist())
