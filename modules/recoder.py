import os
import csv
from datetime import datetime
from typing import Any, Dict, Optional, List, Literal
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.logger import KVWriter
from modules.params import Hyperparameters
import pandas as pd

class Recoder:
    """
    用於記錄訓練過程中的數據和狀態的類別。
    支援將資訊輸出到 TensorBoard、CSV 檔案和標準輸出。
    """
    def __init__(self, hyperparameters: Hyperparameters):
        """
        初始化 Recoder。

        Args:
            hyperparameters (Hyperparameters): 超參數實例，包含日誌目錄和是否啟用 TensorBoard。
        """
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.hyperparameters = hyperparameters
        self.enable_tensorboard = True # 預設啟用 TensorBoard
        self.csv_path = os.path.join(hyperparameters.log_dir, f"{timestamp}_log.csv")
        self.csv_file = None
        self.csv_writer = None
        self.log_dir = os.path.join(hyperparameters.tensorboard_log_dir, f"{timestamp}")
        self.is_exist_tbpath = False
        self.is_exist_csvpath = False

    def log_scaler(self, tag: str, scalar_value: float, global_step: Optional[int] = None, write_type: Literal["scalar", "scalars"] = "scalar", tag_scalar_dict: Optional[dict] = None):
        """
        記錄數值數據到 TensorBoard。

        Args:
            tag (str): 數據的標籤 (例如 'Loss/train', 'Reward/episode')。
            scalar_value (float): 要記錄的單一數值 (僅當 write_type='scalar' 時使用)。
            global_step (int, optional): 全局步數。
            write_type (Literal["scalar", "scalars"]): 寫入類型，'scalar' 記錄單一數值，'scalars' 記錄多個數值。
            tag_scalar_dict (dict, optional): 包含多個標籤和數值的字典 (僅當 write_type='scalars' 時使用)。
        """
        if self.enable_tensorboard and not self.is_exist_tbpath:
            os.makedirs(self.log_dir, exist_ok=True)
            self.is_exist_tbpath = True
            self.writer = SummaryWriter(log_dir=self.log_dir)
            print(f"TensorBoard 日誌將寫入到: {os.path.abspath(self.log_dir)}")

        if self.enable_tensorboard:
            if write_type == "scalar":
                self.writer.add_scalar(tag, scalar_value, global_step)
            elif write_type == "scalars" and tag_scalar_dict is not None:
                self.writer.add_scalars(tag, tag_scalar_dict, global_step)

    def log_histogram(self, tag: str, values: Any, global_step: Optional[int] = None):
        """
        記錄直方圖數據到 TensorBoard。

        Args:
            tag (str): 數據的標籤。
            values (Any): 要記錄的數值序列 (例如 list, np.array)。
            global_step (int, optional): 全局步數。
        """
        if self.enable_tensorboard and not self.is_exist_tbpath:
            os.makedirs(self.log_dir, exist_ok=True)
            self.is_exist_tbpath = True
            self.writer = SummaryWriter(log_dir=self.log_dir)
            print(f"TensorBoard 日誌將寫入到: {os.path.abspath(self.log_dir)}")

        if self.enable_tensorboard:
            self.writer.add_histogram(tag, values, global_step)

    def log_text(self, message: str, level: str = "INFO"):
        """
        記錄文字訊息到標準輸出。
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")

    def log_csv(self, data_row: List[Any], header: Optional[List[str]] = None):
        """
        記錄一行數據到 CSV 檔案。
        """
        if self.csv_path and not self.is_exist_csvpath:
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            self.is_exist_csvpath = True
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            print(f"CSV 數據將寫入到: {os.path.abspath(self.csv_path)}")

        if self.csv_writer:
            if header and self.csv_file.tell() == 0:
                self.csv_writer.writerow(header)
            self.csv_writer.writerow(data_row)
            self.csv_file.flush()

    def close(self):
        """
        關閉所有記錄器。
        """
        if self.enable_tensorboard and self.is_exist_tbpath:
            self.writer.close()
            print("TensorBoard writer 已關閉。")
        if self.csv_file and self.is_exist_csvpath:
            self.csv_file.close()
            print("CSV 檔案已關閉。")

    def log_dataframe(self, df: pd.DataFrame, name: Optional[str] = None):
        """
        記錄 pandas DataFrame 到 CSV 檔案。

        Args:
            df (pd.DataFrame): 要記錄的 DataFrame。
            name (Optional[str]): 檔案名稱的識別符。如果為 None，則使用 'default'。
        """
        if not isinstance(df, pd.DataFrame):
            self.log_text("警告: log_dataframe 函數需要一個 pandas DataFrame 作為輸入。", level="WARNING")
            return

        file_name = f"trade_log_{name or 'default'}.csv"
        file_path = os.path.join(self.hyperparameters.log_dir, file_name)
        
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        self.log_text(f"DataFrame 已保存至 {os.path.abspath(file_path)}")

class RecorderOutputFormat(KVWriter):
    """
    SB3 Logger output format，將所有數值指標轉發給 Recoder.log_scaler()。
    注入到 model.logger.output_formats 後，PPO 訓練參數和 eval 指標
    會在每次 logger.dump() 時自動寫入 recoder 的 TensorBoard。
    """

    def __init__(self, recorder: Recoder) -> None:
        self.recorder = recorder

    _EXCLUDED_KEYS = {"train/n_updates"}

    def write(
        self,
        key_values: Dict[str, Any],
        key_excluded: Dict[str, Any],
        step: int = 0,
    ) -> None:
        for key, value in key_values.items():
            if key in self._EXCLUDED_KEYS:
                continue
            if isinstance(value, (int, float)) and not (
                isinstance(value, float) and np.isnan(value)
            ):
                self.recorder.log_scaler(
                    tag=key,
                    scalar_value=float(value),
                    global_step=step,
                )

    def close(self) -> None:
        pass  # recorder.close() 由 Trainer 統一呼叫


if __name__ == '__main__':
    print("--- Recoder 範例使用 ---")

    from modules.params import Hyperparameters
    hp = Hyperparameters(
        experiment_name="recoder_demo",
        log_dir="logs",
        tensorboard_log_dir="runs/recoder_demo"
    )

    recoder = Recoder(hyperparameters=hp)

    recoder.log_text("Recoder 範例開始運行。", level="INFO")
    recoder.log_text("這是一個警告訊息。", level="WARNING")

    for i in range(10):
        loss = 10 / (i + 1)
        reward = i * 0.5
        recoder.log_scaler("Loss/train", loss, global_step=i, write_type="scalar")
        recoder.log_scaler("Reward/episode", reward, global_step=i, write_type="scalar")
        recoder.log_scaler("Metrics/Combined", tag_scalar_dict={'Loss': loss, 'Reward': reward}, global_step=i, write_type="scalars")
        recoder.log_text(f"Step {i}: Loss = {loss:.4f}, Reward = {reward:.2f}")

        if i == 0:
            recoder.log_csv(["Step", "Loss", "Reward"], header=["Step", "Loss", "Reward"])
        recoder.log_csv([i, f"{loss:.4f}", f"{reward:.2f}"])

    recoder.close()
    print("--- Recoder 範例結束 ---")
    print("您可以使用 'tensorboard --logdir runs' 命令來查看 TensorBoard 日誌。")
