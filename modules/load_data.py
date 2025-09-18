import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from sqlalchemy.engine.base import Engine
from sqlalchemy import create_engine, inspect
from typing import Dict, Any, Optional
from collections import Counter

def parse_date(date_str):
    try:
        # 嘗試解析為 Unix Timestamp（毫秒）
        return pd.to_datetime(date_str, unit='ms')
    except ValueError:
        try:
            # 嘗試解析為字串格式的日期時間
            return pd.to_datetime(date_str)
        except ValueError:
            # 如果都無法解析，返回 NaT
            return pd.NaT

class DataLoader:
    """
    負責從數據源載入原始市場數據。

    此類別提供連接數據庫、執行查詢和載入數據的方法。
    目前為抽象實現，需根據實際數據庫類型進行調整。
    """

    def __init__(self, crypto_freq: str = "1DAY"):
        """
        初始化數據載入器。
        """
        load_dotenv()
        self.IP = os.getenv('psql_ip')
        self.PORT = os.getenv('psql_port')
        self.USER = os.getenv('psql_user')
        self.PSWORD = os.getenv('psql_psword')
        self.engine = None
        self.crypto_freq = crypto_freq
        self.engines_name = ['stock_tw_daily', 'stocksTW_min_shioaji', 'cryptocoin', 'stock_us_daily']
        self.table_name_to_engine_map: Dict[str, str] = {}
        self._initialize_table_names()

    def _connect_db(self, dataset: str) -> Engine:
        """
        建立與數據庫的連接。

        Returns:
            Engine: SQLAlchemy 引擎對象。
        """
        return create_engine(
            f'postgresql://{self.USER}:{self.PSWORD}@{self.IP}:{self.PORT}/{dataset}', echo=False)

    def _get_engine(self, symbol: str) -> Optional[Engine]:
        if symbol in self.table_name_to_engine_map:
            engine_name = self.table_name_to_engine_map[symbol]
            engine = self._connect_db(engine_name)
        elif os.path.exists(symbol):
            engine = None
        else:
            raise ValueError(f"Symbol '{symbol}' 不正確或未在任何資料庫中找到。")
        return engine

    def _initialize_table_names(self):
        """
        初始化從資料庫記錄所有 table name，並映射到所屬的 engine。
        """
        for engine_name in self.engines_name:
            try:
                engine = self._connect_db(engine_name)
                inspector = inspect(engine)
                table_names = inspector.get_table_names()
                for table_name in table_names:
                    self.table_name_to_engine_map[table_name] = engine_name
            except Exception as e:
                print(f"無法連接到資料庫 '{engine_name}' 或獲取表名: {e}")

    def get_stock_OHLC(self, engine: Engine, stock: str) -> pd.DataFrame:
        """Fetches stock price from dataset. """
        query = f'SELECT * FROM public."{stock}"'
        df = pd.read_sql(query, engine)
        return df

    def get_crypto_n_kline(self, engine: Engine, stock: str, freq: str) -> pd.DataFrame:
        """Fetches stock price from dataset. """
        freqs = {'1MIN': 1*60, "5MIN": 5*60,"15MIN": 15*60, "1HOUR": 60*60, "1DAY": 24*60*60, "1WEEK": 7*24*60*60, }

        query = f'WITH grouped_data AS ( \
                    SELECT  \
                        FLOOR("Open_time" / ({freqs[freq]}*1000)) * ({freqs[freq]}*1000) AS Open_time, \
                        FIRST_VALUE("Open") OVER ( \
                            PARTITION BY FLOOR("Open_time" / ({freqs[freq]}*1000))  \
                            ORDER BY "Open_time" \
                        ) AS period_open, \
                        "Hight", \
                        "Low", \
                        LAST_VALUE("Close") OVER ( \
                            PARTITION BY FLOOR("Open_time" / ({freqs[freq]}*1000))  \
                            ORDER BY "Open_time" \
                            RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING \
                        ) AS period_close, \
                        "Volume" \
                    FROM public."{stock}" \
                ) \
                SELECT   \
                    Open_time,  \
                    period_open AS "Open", \
                    MAX("Hight") AS "Hight",  \
                    MIN("Low") AS "Low", \
                    period_close AS "Close", \
                    SUM("Volume") AS "Volume" \
                FROM grouped_data \
                GROUP BY Open_time, period_open, period_close \
                ORDER BY Open_time;'

        df = pd.read_sql(query, engine)
        return df

    def load_stocks(self, symbols: list):
        for symbol in symbols:
            symbol = symbol.lower()
            engine = self._get_engine(symbol)

            if symbol.endswith("usdt"):
                df = self.get_crypto_n_kline(engine, symbol, self.crypto_freq)
            elif os.path.exists(symbol):
                df = pd.read_csv(symbol)
            else:
                df = self.get_stock_OHLC(engine, symbol)
            
            if 'ts' in df.columns:
                df.rename(columns={'ts': 'Date'}, inplace=True)
            elif "open_time" in df.columns:
                df.rename(columns={'open_time': 'Date', 'Hight': 'High', 'Base asset volume':"Volume"}, inplace=True)
            df['Date'] = df['Date'].apply(parse_date)
            if "Volume" in df.columns:
                df = df.drop("Volume", axis='columns')
            yield df, symbol

def split_df_by_date(df: pd.DataFrame, start=None, end=None, column_name='date') -> pd.DataFrame:
    """
    Splits a DataFrame by date range.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        start (str or datetime.date): Start date.
        end (str or datetime.date): End date.

    Returns:
        pd.DataFrame: DataFrame split by date range.
    """
    # Ensure dates are in datetime format
    if isinstance(start, str):
        start = pd.to_datetime(start)
    if isinstance(end, str):
        end = pd.to_datetime(end)

    # Split DataFrame by date range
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

def split_train_valid_test_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_train = split_df_by_date(df, end='2022-01-01', column_name="Date")
    df_test = split_df_by_date(df, start='2022-01-01', column_name="Date")
    df_train, df_valid = split_df_by_rate(df_train, 0.7)
    return df_train, df_valid, df_test

def infer_common_freq(dfs):
    """
    推斷多個 DataFrame 的共通時間頻率（最常見時間間隔）。
    """
    all_deltas = []
    for df in dfs:
        df = df.sort_values('Date')
        delta = df['Date'].diff().dropna()
        all_deltas.extend(delta)

    # 統計最常見的時間間隔
    counter = Counter(all_deltas)
    most_common = counter.most_common(1)[0][0]
    return pd.tseries.frequencies.to_offset(most_common).freqstr

def padding_by_date(dfs):
    # 確保 datetime 格式
    for df in dfs:
        df['Date'] = pd.to_datetime(df['Date'])

    # 推斷最合適的 freq
    freq = infer_common_freq(dfs)

    # 計算共同可用的日期範圍
    start_date = max(df['Date'].min() for df in dfs)
    end_date = min(df['Date'].max() for df in dfs)

    if start_date >= end_date:
        raise ValueError("No overlapping datetime range across DataFrames.")

    common_dates = pd.date_range(start=start_date, end=end_date, freq=freq)

    padded_arrays = []
    for df in dfs:
        df = df.sort_values('Date')
        df = df.groupby('Date').first().copy()  # <- 解決重複 index 問題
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

# 範例使用 (需要根據實際數據庫配置和數據庫驅動進行修改)
if __name__ == "__main__":

    print("--- 測試 DataLoader ---")
    # 為了測試，這裡假設 crypto_freq 為 "1DAY"
    data_loader = DataLoader(crypto_freq="1DAY")
    
    symbols_to_load = ["2330TW", "BTCUSDT", "mock_file.csv"]
    for df, symbol in data_loader.load_stocks(symbols_to_load):
        print(f"\n載入的 {symbol} 數據:")
        print(df.head())
