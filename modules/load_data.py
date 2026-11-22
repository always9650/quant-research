import os
import pandas as pd
import numpy as np
from dataclasses import dataclass
from dotenv import load_dotenv

from sqlalchemy.engine.base import Engine
from sqlalchemy import text
from typing import Dict, Optional, List, Tuple
from collections import Counter
from modules.db import make_engine, missing_env
from modules.params import Hyperparameters
from modules.tw_price_basis import ACCEPT_RAW_OR_UNKNOWN, enforce_basis, select_list


@dataclass(frozen=True)
class LoadedData:
    """統一的資料容器，同時容納 single-target DataFrame 與 multi-target npy 資料。"""
    train_datas: Dict[str, pd.DataFrame]
    valid_datas: Dict[str, pd.DataFrame]
    test_datas: Dict[str, pd.DataFrame]
    npy_train: Optional[np.ndarray] = None   # shape (N, T_train, F) for multi-target
    npy_valid: Optional[np.ndarray] = None   # shape (N, T_valid, F)
    npy_test: Optional[np.ndarray] = None    # shape (N, T_test, F)
    symbols: Optional[List[str]] = None


def parse_date(date_str):
    try:
        return pd.to_datetime(date_str, unit='ms')
    except ValueError:
        try:
            return pd.to_datetime(date_str)
        except ValueError:
            return pd.NaT

class DataLoader:
    """
    負責從數據源載入原始市場數據。
    """

    def __init__(self, hyperparameters: Hyperparameters):
        load_dotenv()
        self.hp = hyperparameters
        self.IP = os.getenv('psql_ip')
        self.PORT = os.getenv('psql_port')
        self.USER = os.getenv('psql_user')
        self.PSWORD = os.getenv('psql_psword')
        # 四個資料源共用同一個 DB，以 schema 區分；DB 名稱必填（psql_db），沒有預設值
        self.DB = os.getenv('psql_db')
        self.engine: Optional[Engine] = None
        self.train_end_date = hyperparameters.train_end_date
        self.window_sizes = hyperparameters.window_sizes
        self.test_start_date = hyperparameters.test_start_date
        self.kline_freq = hyperparameters.kline_freq
        self.datapath = hyperparameters.datapath
        self.env_mode: str = (
            hyperparameters.network.env_mode
            if hasattr(hyperparameters, 'network')
            else 'single_long'
        )

        # npy columns 懶加載：_load_from_npy() 第一次呼叫時載入
        self._npy_columns: Optional[List[str]] = None

    def _load_multi_target_npy(self, symbols: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """載入 MultiTargetEnv 所需的 (N, T, F) npy 並依日期切分為 train/valid/test。

        自動掃描 datapath 中的 *_symbols.txt，找到包含 requested symbols 的群組檔案。
        回傳 (npy_train, npy_valid, npy_test, symbols)，shape 分別為 (N, T_*, F)。
        需要伴隨的 *_dates.npy 檔案（shape (T,)，unix timestamps in seconds）。
        """
        sym_path, npy_path, date_path = self._find_multi_target_group(symbols)

        # C6: mmap 載入 — 整張 (N, T, F)（可達數 GB）留在磁碟惰性分頁，不複製進 RAM。
        # _split_npy_by_date 的 boolean indexing 會各自把 train/valid/test 切片
        # materialize 成獨立的 in-RAM 副本（不再依賴此 memmap），故峰值記憶體從
        # 「全檔 + astype 副本 + 切片」(~2×) 降為「切片」(~1×)。float32 轉型延後到
        # 切片後逐段做，astype(copy=False) 在 dtype 已相符時零成本。
        npy_mm = np.load(npy_path, mmap_mode='r')           # (N, T, F) memory-mapped
        dates  = np.load(date_path)                          # (T,) unix seconds
        with open(sym_path) as f:
            group_symbols = f.read().splitlines()

        npy_train, npy_valid, npy_test = self._split_npy_by_date(npy_mm, dates)
        npy_train = npy_train.astype(np.float32, copy=False)
        npy_valid = npy_valid.astype(np.float32, copy=False)
        npy_test  = npy_test.astype(np.float32, copy=False)
        return npy_train, npy_valid, npy_test, group_symbols

    def _find_multi_target_group(self, symbols: List[str]) -> Tuple[str, str, str]:
        """掃描 datapath 找到包含 symbols 的 npy 群組，回傳 (sym_path, npy_path, date_path)。"""
        if not os.path.isdir(self.datapath):
            raise FileNotFoundError(f"datapath '{self.datapath}' 不存在。")

        for filename in os.listdir(self.datapath):
            if not filename.endswith('_symbols.txt'):
                continue
            sym_path = os.path.join(self.datapath, filename)
            with open(sym_path) as f:
                available = f.read().splitlines()
            if any(s in available for s in symbols):
                base = filename.replace('_symbols.txt', '')
                npy_path  = os.path.join(self.datapath, f'{base}.npy')
                date_path = os.path.join(self.datapath, f'{base}_dates.npy')
                for path in (npy_path, date_path):
                    if not os.path.exists(path):
                        raise FileNotFoundError(
                            f"MultiTargetEnv 找到 {sym_path} 但缺少對應檔案 {path}。"
                        )
                return sym_path, npy_path, date_path

        raise FileNotFoundError(
            f"在 '{self.datapath}' 中找不到包含 {symbols[:3]} 的 *_symbols.txt。"
            "請先執行資料前處理。"
        )

    def _split_npy_by_date(
        self,
        npy_array: np.ndarray,
        dates: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """先依時間切 train_full / test，再從 train_full 內依 train_valid_split_rate
        切時間順序的 train / valid（三段互斥，不重疊）。

          - train_full : dates <  train_end_date
          - test       : dates >= test_start_date
          - train      : train_full[:int(T_full * rate)]
          - valid      : train_full[int(T_full * rate):]
        """
        timestamps = pd.to_datetime(dates, unit='s')
        train_end  = pd.to_datetime(self.train_end_date)
        test_start = pd.to_datetime(self.test_start_date)
        rate       = self.hp.train_valid_split_rate

        train_full_mask = timestamps < train_end
        test_mask       = timestamps >= test_start

        train_full_arr = npy_array[:, train_full_mask, :]
        test_arr       = npy_array[:, test_mask, :]

        n_train = int(train_full_arr.shape[1] * rate)
        # B9: purge the last `fixed_purge_bars` of train so train-end↔valid-start has a
        # leakage gap (mirrors W1's wf_purge_bars for walk-forward). Default 0 = no change.
        purge = self._resolve_fixed_purge()
        train_end_idx = max(1, n_train - purge)
        return (
            train_full_arr[:, :train_end_idx, :],
            train_full_arr[:, n_train:, :],
            test_arr,
        )

    def _resolve_fixed_purge(self) -> int:
        """Resolve fixed_purge_bars: 0 = none, -1 = auto max(window_sizes), >0 = literal."""
        p = int(getattr(self.hp, "fixed_purge_bars", 0))
        if p == -1:
            ws = getattr(self.hp, "window_sizes", None) or [0]
            return max(ws)
        return max(0, p)

    def _connect_db(self) -> Engine:
        """建立與資料庫的連接（單一 DB，名稱取自 `psql_db`；四資料源以 schema 區分）。"""
        missing = missing_env({'psql_ip': self.IP, 'psql_port': self.PORT, 'psql_user': self.USER,
                               'psql_psword': self.PSWORD, 'psql_db': self.DB})
        if missing:
            raise ValueError(
                f"數據庫連接參數未完整配置，缺少：{', '.join(missing)}（.env 或環境變數）。")
        return make_engine(self.IP, self.PORT, self.USER, self.PSWORD, self.DB, echo=False)

    def _get_engine(self) -> Engine:
        """單一 DB engine，懶加載 + 快取。"""
        if self.engine is None:
            self.engine = self._connect_db()
        return self.engine

    def get_tw_daily_kline(self, engine: Engine, symbol: str,
                           accept_basis=ACCEPT_RAW_OR_UNKNOWN) -> pd.DataFrame:
        """從 `tw_daily.bars` 寬表取單一標的日線（symbol 為欄位，走主鍵）。

        OHLC 的口徑由 `price_basis` 決定，**不是** 必然的原始價（見
        `modules/tw_price_basis.py`）。預設 `accept_basis` 收 `'raw'` 與 `NULL`
        （口徑不明）、擋掉 `'adjusted'`：

          * 收 `NULL` 是因為使用者還沒在正式環境跑重建，擋掉它等於整條台股日線訓練
            線即刻斷掉；但它**不代表這些列是原始價**，分布記在
            `df.attrs['price_basis']`，要確認口徑的呼叫端傳 `ACCEPT_RAW_ONLY`
          * 擋掉 `'adjusted'` 是因為下游（`back_adjust_ohlcv`、還原係數）都假設拿到
            的是原始價；已還原的序列再被還原一次是靜默的雙重還原。這種列出現時
            `enforce_basis` 會 raise，**不是**把它們逐列丟掉——丟掉會把一條挖了洞的
            混口徑序列寫進 canonical npy，之後的 npy-first 永遠沿用那份殘缺 cache

        回傳欄位與 1.5.1 相同（`price_basis` 只用來過濾、不往下傳），所以
        `load_stocks()` 的 `keep_cols` 與既有 npy cache 的欄位清單都不受影響。
        """
        query = text(
            'SELECT date AS "Date", open AS "Open", high AS "High", '
            'low AS "Low", close AS "Close", volume AS "Volume", '
            f'{select_list(engine, with_adj_close=False)} '
            'FROM tw_daily.bars WHERE symbol = :symbol ORDER BY date'
        )
        df = pd.read_sql(query, engine, params={'symbol': symbol})
        return enforce_basis(df, accept=accept_basis,
                             site='load_data.get_tw_daily_kline')

    def get_tw_stock_min_kline(self, engine: Engine, symbol: str) -> pd.DataFrame:
        """從 `tw_min.klines` 寬表取單一標的 1 分 K（symbol 為欄位，走主鍵）。"""
        query = text(
            'SELECT ts AS "Date", open AS "Open", high AS "High", '
            'low AS "Low", close AS "Close", volume AS "Volume" '
            'FROM tw_min.klines WHERE symbol = :symbol ORDER BY ts'
        )
        return pd.read_sql(query, engine, params={'symbol': symbol})

    def get_crypto_n_kline(self, engine: Engine, symbol: str, freq: str) -> pd.DataFrame:
        """從 `crypto.klines` 寬表取單一幣種 K 線；非 1MIN 以 epoch floor 重採樣。"""
        freqs = {'1MIN': 60, "5MIN": 5*60, "15MIN": 15*60,
                 "1HOUR": 60*60, "1DAY": 24*60*60, "1WEEK": 7*24*60*60}
        if freq not in freqs:
            raise ValueError(f"不支援的 crypto kline_freq='{freq}'。")

        if freq == "1MIN":
            # crypto.klines 原生即 1 分 K，免重採樣
            query = text(
                'SELECT ts AS "Date", open AS "Open", high AS "High", '
                'low AS "Low", close AS "Close", volume AS "Volume" '
                'FROM crypto.klines WHERE symbol = :symbol ORDER BY ts'
            )
            return pd.read_sql(query, engine, params={'symbol': symbol})

        sec = freqs[freq]
        query = text(
            'WITH grouped_data AS ( '
            '    SELECT '
            '        floor(extract(epoch FROM ts) / :sec) AS bucket, '
            '        FIRST_VALUE(open) OVER w AS period_open, '
            '        high, low, '
            '        LAST_VALUE(close) OVER ( '
            '            PARTITION BY floor(extract(epoch FROM ts) / :sec) '
            '            ORDER BY ts '
            '            RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING '
            '        ) AS period_close, '
            '        volume '
            '    FROM crypto.klines '
            '    WHERE symbol = :symbol '
            '    WINDOW w AS ( '
            '        PARTITION BY floor(extract(epoch FROM ts) / :sec) ORDER BY ts '
            '    ) '
            ') '
            'SELECT '
            '    to_timestamp(bucket * :sec) AS "Date", '
            '    period_open               AS "Open", '
            '    MAX(high)                 AS "High", '
            '    MIN(low)                  AS "Low", '
            '    period_close              AS "Close", '
            '    SUM(volume)               AS "Volume" '
            'FROM grouped_data '
            'GROUP BY bucket, period_open, period_close '
            'ORDER BY bucket'
        )
        return pd.read_sql(query, engine, params={'sec': sec, 'symbol': symbol})

    def _load_npy_columns(self) -> List[str]:
        """懶加載 npy 欄位定義（後備：當 per-file `{stem}.txt` 不存在時使用）。"""
        if self._npy_columns is not None:
            return self._npy_columns
        col_path = os.path.join(self.datapath, 'processed_columns.txt')
        try:
            with open(col_path, 'r') as f:
                self._npy_columns = [line.strip() for line in f.readlines() if line.strip()]
        except FileNotFoundError:
            raise FileNotFoundError(
                f"找不到 '{col_path}'，無法載入 npy 資料。請確認已執行資料前處理。"
            )
        return self._npy_columns

    def _search_roots(self) -> List[str]:
        """datapath 與其一層子資料夾。"""
        roots = [self.datapath]
        try:
            for entry in os.scandir(self.datapath):
                if entry.is_dir():
                    roots.append(entry.path)
        except OSError:
            pass
        return roots

    def _load_npy_columns_for(self, stem: str) -> List[str]:
        """優先讀 per-file `{stem}.txt`；找不到則 fallback `processed_columns.txt`。"""
        for root in self._search_roots():
            path = os.path.join(root, f"{stem}.txt")
            if os.path.exists(path):
                with open(path, 'r') as f:
                    return [line.strip() for line in f.readlines() if line.strip()]
        return self._load_npy_columns()

    def _resolve_npy_suffix(self, force_raw: bool) -> str:
        """依 hp 與 force_raw 決定 cache 檔名 suffix。

        force_raw=True + enable_data_volume=True → '_OHLCV'
        force_raw=True                            → '_raw'
        enable_data_process=True                  → '_raw'   (env runtime 自行處理)
        processor_version='v3_mtf'                → '_v3_mtf' (Step 3.5 V3 + MTF broadcast cache)
        processor_version='v3'                    → '_v3'    (Step 3.5 V3 cache)
        processor_version='v2'                    → '_v2'    (Step 3.5 V2 cache)
        其他                                       → ''       (V1 processed cache)
        """
        data_cfg = getattr(self.hp, 'data', None)
        if force_raw:
            enable_volume = getattr(data_cfg, "enable_data_volume", False)
            return "_OHLCV" if enable_volume else "_raw"
        if getattr(data_cfg, 'enable_data_process', False):
            return "_raw"
        version = getattr(data_cfg, 'processor_version', 'v1')
        if version == 'v5':
            return "_v5"
        if version == 'v4':
            return "_v4"
        if version == 'v3_mtf':
            return "_v3_mtf"
        if version == 'v3':
            return "_v3"
        if version == 'v2':
            return "_v2"
        return ""

    def _load_from_npy(
        self, symbol: str, force_raw: bool = False
    ) -> Optional[pd.DataFrame]:
        """精確匹配 `{symbol}_{kline_freq}{suffix}.npy`。

        suffix 由 `_resolve_npy_suffix(force_raw)` 決定。回傳 None 代表無對應 cache，
        呼叫端會 fallback 到 SQL 路徑。
        """
        suffix = self._resolve_npy_suffix(force_raw)
        stem = f"{symbol.upper()}_{self.kline_freq.lower()}{suffix}"
        target_npy = f"{stem.lower()}.npy"

        for root in self._search_roots():
            try:
                for filename in os.listdir(root):
                    if filename.lower() != target_npy:
                        continue
                    file_path = os.path.join(root, filename)
                    npy_columns = self._load_npy_columns_for(
                        os.path.splitext(filename)[0]
                    )
                    data = np.load(file_path, allow_pickle=True)
                    df = pd.DataFrame(data, columns=npy_columns)
                    if 'Date' in df.columns:
                        s = df['Date']
                        if pd.api.types.is_numeric_dtype(s):
                            df['Date'] = pd.to_datetime(s, unit='s')
                        elif not pd.api.types.is_datetime64_any_dtype(s):
                            df['Date'] = pd.to_datetime(s)
                    return df
            except OSError:
                continue

        return None

    def load_stocks(self, symbols: list, force_raw: bool = False):
        """npy-first：先嘗試從 Datas/ 找 npy，找不到才走 SQL。

        force_raw=True 時：強制讀 `_raw.npy`（給 process2npy 與 Layer 1 診斷用），
        即使 hp 配置指向 v1/v2 cache 也忽略。
        """
        for symbol in symbols:
            df = self._load_from_npy(symbol, force_raw=force_raw)
            from_npy = df is not None

            if not from_npy:
                symbol_lower = symbol.lower()

                if os.path.exists(symbol_lower):  # csv 相容
                    df = pd.read_csv(symbol_lower)
                elif symbol_lower.endswith("usdt"):
                    df = self.get_crypto_n_kline(self._get_engine(), symbol_lower, self.kline_freq)
                elif self.kline_freq == "1DAY":
                    df = self.get_tw_daily_kline(self._get_engine(), symbol_lower)
                elif self.kline_freq == "1MIN":
                    # 去交易所後綴：tw_min.klines 用裸代號。先剝 .two 再剝 .tw，
                    # 用 anchored suffix 避免舊 `.replace(".tw","")` 把 `xxxx.two`
                    # 誤刪成 `xxxxo`（影響全部 572 檔上櫃股）。
                    if symbol_lower.endswith(".two"):
                        min_symbol = symbol_lower[:-4]
                    elif symbol_lower.endswith(".tw"):
                        min_symbol = symbol_lower[:-3]
                    else:
                        min_symbol = symbol_lower
                    df = self.get_tw_stock_min_kline(self._get_engine(), min_symbol)
                else:
                    raise ValueError(
                        f"台股僅支援 kline_freq='1DAY' 或 '1MIN'，不支援 '{self.kline_freq}'。"
                    )

            if df is None:
                continue

            if 'ts' in df.columns:
                df.rename(columns={'ts': 'Date'}, inplace=True)
            elif "open_time" in df.columns:
                df.rename(columns={'open_time': 'Date', 'Hight': 'High', 'Base asset volume': "Volume"}, inplace=True)

            if not from_npy:
                df['Date'] = df['Date'].apply(parse_date)
                # 新版 ts 為 TIMESTAMPTZ → 轉為 tz-naive，避免後續與 naive 日期比較報錯
                date_dt = pd.to_datetime(df['Date'])
                if getattr(date_dt.dt, "tz", None) is not None:
                    date_dt = date_dt.dt.tz_localize(None)
                df['Date'] = date_dt
                keep_cols = ['Date', 'Open', 'High', 'Low', 'Close']
                if getattr(getattr(self.hp, 'data', None), 'enable_data_volume', False):
                    keep_cols.append('Volume')
                extra = [c for c in df.columns if c not in keep_cols]
                if extra:
                    df = df.drop(columns=extra)

            yield df, symbol

    def prepare_all_data(self, symbols) -> LoadedData:
        """統一的資料載入入口。

        - single-target 模式：載入 DataFrame，切分 train/valid/test。
        - multi-target 模式：載入 3D npy，依日期切分 train/valid/test。
        """
        is_multi = self.env_mode.startswith('multi')

        if is_multi:
            npy_train, npy_valid, npy_test, npy_symbols = self._load_multi_target_npy(symbols)
            print("Multi-target npy 資料已載入並切分完成。")
            return LoadedData(
                train_datas={},
                valid_datas={},
                test_datas={},
                npy_train=npy_train,
                npy_valid=npy_valid,
                npy_test=npy_test,
                symbols=npy_symbols,
            )

        # Single-target：先按時間切 train_full / test，再從 train_full 內按
        # train_valid_split_rate 切時間順序的 train / valid（三段互斥，不重疊）。
        all_stock_files = {symbol: df for df, symbol in self.load_stocks(symbols)}
        all_symbols = list(all_stock_files.keys())

        train_datas, valid_datas, test_datas = {}, {}, {}
        train_end_date  = pd.to_datetime(self.train_end_date)
        test_start_date = pd.to_datetime(self.test_start_date)
        rate            = self.hp.train_valid_split_rate

        for symbol in all_symbols:
            df = all_stock_files[symbol]
            if df is None or df.empty:
                print(f"警告: 股票 {symbol} 數據為空，已跳過。")
                continue

            df = df.sort_values("Date").reset_index(drop=True)

            train_full = df[df["Date"] < train_end_date]
            test_df    = df[df["Date"] >= test_start_date]

            train_size = int(len(train_full) * rate)
            train_df = train_full.iloc[:train_size].reset_index(drop=True)
            valid_df = train_full.iloc[train_size:].reset_index(drop=True)
            test_df  = test_df.reset_index(drop=True)

            if not train_df.empty:
                train_datas[symbol] = train_df
            if not valid_df.empty:
                valid_datas[symbol] = valid_df
            if not test_df.empty:
                test_datas[symbol] = test_df

        print("所有股票數據已載入和處理完成。")
        return LoadedData(
            train_datas=train_datas,
            valid_datas=valid_datas,
            test_datas=test_datas,
        )


def split_df_by_date(df: pd.DataFrame, start=None, end=None, column_name='date') -> pd.DataFrame:
    """
    Splits a DataFrame by date range.
    """
    if isinstance(start, str):
        start = pd.to_datetime(start)
    if isinstance(end, str):
        end = pd.to_datetime(end)

    if start and end:
        df_split = df[(df[column_name] >= start) & (df[column_name] <= end)]
    elif start:
        df_split = df[df[column_name] > start]
    else:
        df_split = df[df[column_name] < end]
    
    return df_split

def split_df_by_rate(df: pd.DataFrame, rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    total_size = df.shape[0]
    train_size = int(total_size*rate)
    df_train = df.iloc[:train_size]
    df_test = df.iloc[train_size:]

    return df_train , df_test

def split_train_valid_test_data(
    df: pd.DataFrame,
    train_end_date: str,
    test_start_date: str,
    train_valid_split_rate: float,
    fixed_purge_bars: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    將數據按時間切為訓練 / 驗證 / 測試集（三段互斥，不重疊）。

    切分規則：
      1. train_full = df[Date <  train_end_date]
      2. test       = df[Date >= test_start_date]
      3. train      = train_full[:int(T_full * train_valid_split_rate)]
      4. valid      = train_full[int(T_full * train_valid_split_rate):]

    Args:
        df: 原始數據，必須包含 'Date' 欄位。
        train_end_date: 訓練資料的結束日期（不含）。
        test_start_date: 測試資料的開始日期（含）。
        train_valid_split_rate: train_full 中 train 段比例（剩餘為 valid）。

    Returns:
        (train_df, valid_df, test_df)
    """
    train_end_date  = pd.to_datetime(train_end_date)
    test_start_date = pd.to_datetime(test_start_date)

    df = df.sort_values("Date").reset_index(drop=True)
    train_full = df[df["Date"] < train_end_date]
    df_test    = df[df["Date"] >= test_start_date].reset_index(drop=True)

    train_size = int(len(train_full) * train_valid_split_rate)
    # B9: purge last `fixed_purge_bars` of train (train-end↔valid-start leakage gap); 0 = no change.
    purge = max(0, int(fixed_purge_bars))
    train_end_idx = max(1, train_size - purge)
    df_train = train_full.iloc[:train_end_idx].reset_index(drop=True)
    df_valid = train_full.iloc[train_size:].reset_index(drop=True)

    return df_train, df_valid, df_test

# ── W1: Rolling walk-forward fold 幾何 ─────────────────────────────────────────

# kline_freq ≥ 1Day 視為「資料量不足」→ 不做 walk-forward（維持 fixed split）。
_DAILY_OR_ABOVE_FREQS = {"1DAY", "1WEEK"}


def is_intraday_freq(kline_freq: str) -> bool:
    """intraday（< 1Day）→ True，可做 walk-forward；1Day/1Week → False。"""
    return str(kline_freq).upper() not in _DAILY_OR_ABOVE_FREQS


def generate_walkforward_folds(
    dev_df: pd.DataFrame,
    n_folds: int,
    train_valid_rate: float,
    purge_bars: int,
    min_window: int = 1,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """在「開發集」（pre-train_end_date）上產生 Rolling walk-forward 的 K 個
    (train_df, valid_df) fold。

    幾何（固定長度滑動，valid 不重疊鋪滿）：
      令 L=len(dev), rate=train_valid_rate, tv = rate/(1-rate)
      V = floor(L / (K + tv))      每 fold valid 長度
      T = floor(tv * V)            每 fold train 長度（train:valid = rate:(1-rate)）
      fold i：train=[iV, iV+T)，valid=[iV+T, iV+T+V)
      purge：把 train 尾端砍 purge_bars 列（在 train-end 與 valid-start 間留 gap，
             防 rolling 特徵跨界洩漏），valid 窗不變。

    Raises:
        ValueError: 當 L 太小 / K 太大，使 V 或 purge 後的有效 train < min_window。
    """
    L = len(dev_df)
    if n_folds < 1:
        raise ValueError(f"wf_n_folds 必須 ≥ 1，收到 {n_folds}。")
    if not (0.0 < train_valid_rate < 1.0):
        raise ValueError(f"train_valid_rate 必須在 (0,1)，收到 {train_valid_rate}。")

    tv = train_valid_rate / (1.0 - train_valid_rate)
    V = int(L // (n_folds + tv))
    T = int(tv * V)
    purge = max(0, int(purge_bars))

    if V < min_window or (T - purge) < min_window:
        raise ValueError(
            f"walk-forward 切分失敗：L={L}, K={n_folds}, rate={train_valid_rate} → "
            f"V={V}, T={T}, purge={purge}，valid 或 purge 後 train < min_window={min_window}。"
            f"請降低 wf_n_folds 或確認開發集資料量。"
        )

    folds: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(n_folds):
        tr_start = i * V
        tr_end = tr_start + T
        va_start = tr_end
        va_end = min(va_start + V, L)
        tr_eff_end = max(tr_start + min_window, tr_end - purge)  # purge gap

        train_df = dev_df.iloc[tr_start:tr_eff_end].reset_index(drop=True)
        valid_df = dev_df.iloc[va_start:va_end].reset_index(drop=True)
        folds.append((train_df, valid_df))

    return folds


def infer_common_freq(dfs):
    """
    推斷多個 DataFrame 的共通時間頻率（最常見時間間隔）。
    """
    all_deltas = []
    for df in dfs:
        df = df.sort_values('Date')
        delta = df['Date'].diff().dropna()
        all_deltas.extend(delta)

    counter = Counter(all_deltas)
    most_common = counter.most_common(1)[0][0]
    return pd.tseries.frequencies.to_offset(most_common).freqstr

def padding_by_date(dfs):
    for df in dfs:
        df['Date'] = pd.to_datetime(df['Date'])

    freq = infer_common_freq(dfs)

    start_date = max(df['Date'].min() for df in dfs)
    end_date = min(df['Date'].max() for df in dfs)

    if start_date >= end_date:
        raise ValueError("No overlapping datetime range across DataFrames.")

    common_dates = pd.date_range(start=start_date, end=end_date, freq=freq)

    padded_arrays = []
    for df in dfs:
        df = df.sort_values('Date')
        df = df.groupby('Date').first().copy()
        df = df.reindex(common_dates)
        df.index.name = 'Date'
        df = df.reset_index()

        df.ffill(inplace=True)
        if 'Volatility' in df.columns:
            df['Volatility'].fillna(0)
        df.fillna(0, inplace=True)
        padded_arrays.append(df.values)

    data_padding = np.stack(padded_arrays)

    return data_padding

# 範例使用
if __name__ == "__main__":
    from modules.params import Hyperparameters # 導入 Hyperparameters
    hp = Hyperparameters()  # 模擬超參數
    data_loader = DataLoader(hyperparameters=hp)
    
    symbols_to_load = ["2330TW", "BTCUSDT", "mock_file.csv"]
    for df, symbol in data_loader.load_stocks(symbols_to_load):
        print(f"\n載入的 {symbol} 數據:")
        print(df.head())

    # 測試 split_train_valid_test_data
    print("\n--- 測試 split_train_valid_test_data ---")
    # 創建一個模擬的 OHLCV DataFrame
    data = {
        'Date': pd.to_datetime(pd.date_range(start='2021-01-01', periods=100, freq='D')),
        'Open': np.random.rand(100) * 100 + 100,
        'High': np.random.rand(100) * 10 + 195,
        'Low': np.random.rand(100) * 10 + 180,
        'Close': np.random.rand(100) * 15 + 185,
        'Volume': np.random.randint(1000, 5000, 100)
    }
    df_raw = pd.DataFrame(data)

    train_df, valid_df, test_df = split_train_valid_test_data(
        df_raw,
        train_end_date='2021-03-01',
        test_start_date='2021-03-01',
        train_valid_split_rate=0.7,
    )
    print(f"訓練數據形狀: {train_df.shape}")
    print(f"驗證數據形狀: {valid_df.shape}")
    print(f"測試數據形狀: {test_df.shape}")
