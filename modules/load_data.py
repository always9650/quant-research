import os
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from dotenv import load_dotenv

from sqlalchemy.engine.base import Engine
from sqlalchemy import create_engine, inspect
from typing import Dict, Any, Optional, List, Tuple
from collections import Counter
from modules.params import Hyperparameters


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


def load_multi_target_npy(hp) -> Tuple[np.ndarray, List[str]]:
    """載入 MultiTargetEnv 所需的 (N, T, F) npy 及 symbols 列表。

    由 make_env.py 呼叫，將 I/O 職責集中於資料層。
    """
    asset_type = getattr(hp.trade, 'asset_type', 'tw_stock') if hasattr(hp, 'trade') else 'tw_stock'
    datapath = getattr(hp.data, 'datapath', 'Datas/') if hasattr(hp, 'data') else 'Datas/'

    if asset_type == 'tw_stock':
        npy_path = os.path.join(datapath, 'tw_stocks.npy')
        sym_path = os.path.join(datapath, 'tw_stocks_symbols.txt')
    else:
        npy_path = os.path.join(datapath, 'crypto_forex.npy')
        sym_path = os.path.join(datapath, 'crypto_forex_symbols.txt')

    if not os.path.exists(npy_path):
        raise FileNotFoundError(
            f"MultiTargetEnv 需要預先處理好的 .npy 檔案，"
            f"但找不到 {npy_path}。請先執行資料前處理。"
        )
    if not os.path.exists(sym_path):
        raise FileNotFoundError(f"找不到 symbol 列表檔 {sym_path}。")

    npy_array = np.load(npy_path).astype(np.float32)
    with open(sym_path) as f:
        symbols = f.read().splitlines()

    return npy_array, symbols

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
        """
        初始化數據載入器。
        Args:
            hyperparameters (Hyperparameters): 超參數實例，包含數據庫連接資訊和 crypto_freq。
        """
        load_dotenv()
        self.IP = os.getenv('psql_ip')
        self.PORT = os.getenv('psql_port')
        self.USER = os.getenv('psql_user')
        self.PSWORD = os.getenv('psql_psword')
        self.engine = None
        self.train_end_date = hyperparameters.train_end_date
        self.window_sizes = hyperparameters.window_sizes
        self.test_start_date = hyperparameters.test_start_date
        self.crypto_freq = hyperparameters.crypto_freq
        self.data_from = hyperparameters.data_from
        self.datapath = hyperparameters.datapath
        self.env_mode: str = (
            hyperparameters.network.env_mode
            if hasattr(hyperparameters, 'network')
            else 'single_long'
        )
        self.asset_type: str = (
            hyperparameters.trade.asset_type
            if hasattr(hyperparameters, 'trade')
            else 'tw_stock'
        )
        self.npy_columns = []
        
        if self.data_from == 'npy':
            try:
                with open(os.path.join(self.datapath, 'processed_columns.txt'), 'r') as f:
                    self.npy_columns = [line.strip() for line in f.readlines()]
            except FileNotFoundError:
                print(f"警告: 'processed_columns.txt' not found in {self.datapath}. npy loading might fail.")

        if self.data_from == 'SQL':
            self.engines_name = ['stock_tw_daily', 'stocksTW_min_shioaji', 'cryptocoin', 'stock_us_daily']
            self.table_name_to_engine_map: Dict[str, str] = {}
            self._initialize_table_names()

    def _load_multi_target_npy(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """載入 MultiTargetEnv 所需的 (N, T, F) npy 並依日期切分為 train/valid/test。

        回傳 (npy_train, npy_valid, npy_test, symbols)，shape 分別為 (N, T_*, F)。
        需要伴隨的 *_dates.npy 檔案（shape (T,)，unix timestamps in seconds）。
        """
        if self.asset_type == 'tw_stock':
            npy_path  = os.path.join(self.datapath, 'tw_stocks.npy')
            sym_path  = os.path.join(self.datapath, 'tw_stocks_symbols.txt')
            date_path = os.path.join(self.datapath, 'tw_stocks_dates.npy')
        else:
            npy_path  = os.path.join(self.datapath, 'crypto_forex.npy')
            sym_path  = os.path.join(self.datapath, 'crypto_forex_symbols.txt')
            date_path = os.path.join(self.datapath, 'crypto_forex_dates.npy')

        for path in (npy_path, sym_path, date_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"MultiTargetEnv 需要預先處理好的檔案，但找不到 {path}。"
                    "請先執行資料前處理。"
                )

        npy_array = np.load(npy_path).astype(np.float32)   # (N, T, F)
        dates     = np.load(date_path)                      # (T,) unix seconds
        with open(sym_path) as f:
            symbols = f.read().splitlines()

        npy_train, npy_valid, npy_test = self._split_npy_by_date(npy_array, dates)
        return npy_train, npy_valid, npy_test, symbols

    def _split_npy_by_date(
        self,
        npy_array: np.ndarray,
        dates: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """依 train_end_date / test_start_date 將 (N, T, F) array 切分為三段。

        切分邏輯與 prepare_all_data 的 single-target 切分保持一致：
          - train : dates < train_end_date
          - valid : valid_start_date <= dates < test_start_date  (含 warmup)
          - test  : dates >= test_start_date
        """
        timestamps = pd.to_datetime(dates, unit='s')

        train_end    = pd.to_datetime(self.train_end_date)
        test_start   = pd.to_datetime(self.test_start_date)
        warmup       = pd.Timedelta(days=2 * max(self.window_sizes))
        valid_start  = pd.to_datetime('2020-08-20') - warmup

        train_mask = timestamps < train_end
        valid_mask = (timestamps >= valid_start) & (timestamps < test_start)
        test_mask  = timestamps >= test_start

        return (
            npy_array[:, train_mask, :],
            npy_array[:, valid_mask, :],
            npy_array[:, test_mask,  :],
        )

    def _connect_db(self, dataset: str) -> Engine:
        """
        建立與數據庫的連接。
        """
        if not all([self.IP, self.PORT, self.USER, self.PSWORD]):
            raise ValueError("數據庫連接參數 (IP, PORT, USER, PSWORD) 未完整配置。")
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
                print(f"警告: 無法連接到資料庫 '{engine_name}' 或獲取表名: {e}")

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

    def _load_from_npy(self, symbol: str) -> Optional[pd.DataFrame]:
        """從 .npy 檔案載入數據。"""
        symbol_lower = symbol.lower()
        try:
            for filename in os.listdir(self.datapath):
                is_symbol = symbol_lower in filename.lower()
                is_freq = self.crypto_freq.lower() in filename.lower()
                is_extension = filename.endswith('.npy')
                if is_symbol and is_freq and is_extension:
                    file_path = os.path.join(self.datapath, filename)
                    data = np.load(file_path, allow_pickle=True)
                    if not self.npy_columns:
                        raise ValueError("NPY欄位名稱未載入，請檢查 'processed_columns.txt'。")

                    df = pd.DataFrame(data, columns=self.npy_columns)
                    
                    # 將Unix時間戳（秒）轉換為datetime
                    if 'Date' in df.columns:
                        df['Date'] = pd.to_datetime(df['Date'], unit='s')
                    
                    return df
            print(f"警告: 在 '{self.datapath}' 中找不到 '{symbol}' 的 .npy 檔案。")
            return None
        except Exception as e:
            print(f"錯誤: 讀取 '{symbol}' 的 .npy 檔案時發生錯誤: {e}")
            return None

    def load_stocks(self, symbols: list):
        for symbol in symbols:
            df = None
            if self.data_from == 'npy':
                df = self._load_from_npy(symbol)
            
            elif self.data_from == 'SQL':
                symbol_lower = symbol.lower()
                engine = self._get_engine(symbol_lower)

                if symbol_lower.endswith("usdt"):
                    df = self.get_crypto_n_kline(engine, symbol_lower, self.crypto_freq)
                elif os.path.exists(symbol_lower): # 保持對 csv 的兼容
                    df = pd.read_csv(symbol_lower)
                else:
                    df = self.get_stock_OHLC(engine, symbol_lower)
            
            if df is None:
                continue

            if 'ts' in df.columns:
                df.rename(columns={'ts': 'Date'}, inplace=True)
            elif "open_time" in df.columns:
                df.rename(columns={'open_time': 'Date', 'Hight': 'High', 'Base asset volume':"Volume"}, inplace=True)
            
            # 如果是從SQL來的，Date欄位需要特別處理
            if self.data_from == 'SQL':
                df['Date'] = df['Date'].apply(parse_date)

            if "Volume" in df.columns:
                if 'Volume' not in ['Open', 'High', 'Low', 'Close']: # 額外保護
                    df = df.drop("Volume", axis='columns')
            yield df, symbol

    def prepare_all_data(self, symbols) -> LoadedData:
        """統一的資料載入入口。

        - single-target 模式：載入 DataFrame，切分 train/valid/test。
        - multi-target 模式：載入 3D npy，依日期切分 train/valid/test。
        """
        is_multi = self.env_mode.startswith('multi')

        if is_multi:
            npy_train, npy_valid, npy_test, npy_symbols = self._load_multi_target_npy()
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

        # Single-target：保持原有 DataFrame 載入邏輯
        all_stock_files = {symbol: df for df, symbol in self.load_stocks(symbols)}
        all_symbols = list(all_stock_files.keys())

        train_datas, valid_datas, test_datas = {}, {}, {}
        train_end_date   = pd.to_datetime(self.train_end_date)
        warmup_period    = pd.Timedelta(days=2 * max(self.window_sizes))
        valid_start_date = pd.to_datetime('2020-08-20') - warmup_period
        test_start_date  = pd.to_datetime(self.test_start_date)

        for symbol in all_symbols:
            df = all_stock_files[symbol]
            if df is None or df.empty:
                print(f"警告: 股票 {symbol} 數據為空，已跳過。")
                continue

            train_df = split_df_by_date(df, end=train_end_date, column_name="Date")
            valid_df = split_df_by_date(df, start=valid_start_date, end=test_start_date, column_name="Date")
            test_df  = split_df_by_date(df, start=test_start_date, column_name="Date")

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

def split_train_valid_test_data(df: pd.DataFrame, train_start_date: str, train_end_date: str, test_start_date: str, test_end_date: str, train_valid_split_rate: float, slide_window: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    將數據分割為訓練、驗證和測試集。

    Args:
        df (pd.DataFrame): 原始數據，必須包含 'Date' 列。
        train_start_date (str): 訓練數據的開始日期。
        train_end_date (str): 訓練數據的結束日期（也是驗證數據的結束日期）。
        test_start_date (str): 測試數據的開始日期。
        test_end_date (str): 測試數據的結束日期。
        train_valid_split_rate (float): 訓練數據中訓練部分的比例（剩餘部分為驗證）。
        slide_window (int): 滑動窗口大小，用於 valid 和 test 數據的前推天數。

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: 訓練、驗證、測試數據。
    """
    # 1. 訓練數據的完整範圍（從 train_start_date 到 train_end_date）
    df_train_full = split_df_by_date(df, start=train_start_date, end=train_end_date, column_name="Date")
    # 2. 將訓練數據按比例分割為訓練和驗證（內部驗證）
    train_size = int(len(df_train_full) * train_valid_split_rate)
    df_train = df_train_full.iloc[:train_size]
    df_valid_internal = df_train_full.iloc[train_size:]  # 內部驗證，用於調整超參數

    # 3. 計算驗證數據的實際範圍（往前推移 slide_window）
    #    注意：這裡的驗證數據是用於評估模型在訓練期間的最後一段時間
    valid_start_date_adjusted = pd.to_datetime(train_end_date) - pd.Timedelta(days=slide_window)
    valid_start_date_adjusted = max(valid_start_date_adjusted, df['Date'].min())
    df_valid = split_df_by_date(df, start=valid_start_date_adjusted, end=train_end_date, column_name="Date")

    # 4. 計算測試數據的實際範圍（往前推移 slide_window）
    test_start_date_adjusted = pd.to_datetime(test_start_date) - pd.Timedelta(days=slide_window)
    test_start_date_adjusted = max(test_start_date_adjusted, df['Date'].min())
    df_test = split_df_by_date(df, start=test_start_date_adjusted, end=test_end_date, column_name="Date")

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
    hp = Hyperparameters(crypto_freq="1DAY", psql_ip="localhost", psql_port="5432", psql_user="user", psql_psword="password") # 模擬超參數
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

    train_df, valid_df, test_df = split_train_valid_test_data(df_raw, '2022-01-01', '2022-01-01', 0.7)
    print(f"訓練數據形狀: {train_df.shape}")
    print(f"驗證數據形狀: {valid_df.shape}")
    print(f"測試數據形狀: {test_df.shape}")
