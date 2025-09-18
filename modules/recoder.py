# modules/recoder.py

import os
import csv
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

class Recoder:
    """
    用於記錄訓練過程中的數據和狀態的類別。
    支援將資訊輸出到 TensorBoard、CSV 檔案和標準輸出。
    """
    def __init__(self, log_dir="runs", csv_path=None, enable_tensorboard=True):
        """
        初始化 Recoder。

        Args:
            log_dir (str): TensorBoard 日誌的目錄。
            csv_path (str, optional): CSV 檔案的路徑。如果為 None，則不記錄到 CSV。
            enable_tensorboard (bool): 是否啟用 TensorBoard 記錄。
        """
        self.enable_tensorboard = enable_tensorboard
        self.csv_path = csv_path
        self.csv_file = None
        self.csv_writer = None
        self.log_dir = log_dir

        if self.enable_tensorboard:
            # 確保 log_dir 存在
            os.makedirs(self.log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self.log_dir)
            print(f"TensorBoard 日誌將寫入到: {os.path.abspath(self.log_dir)}")

        if self.csv_path:
            # 確保 CSV 檔案的目錄存在
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_file)
            print(f"CSV 數據將寫入到: {os.path.abspath(self.csv_path)}")

    def log_scalar(self, tag, scalar_value, global_step=None):
        """
        記錄單一數值數據到 TensorBoard。

        Args:
            tag (str): 數據的標籤 (例如 'Loss/train', 'Reward/episode')。
            scalar_value (float): 要記錄的數值。
            global_step (int, optional): 全局步數。
        """
        if self.enable_tensorboard:
            self.writer.add_scalar(tag, scalar_value, global_step)

    def log_scalars(self, main_tag, tag_scalar_dict, global_step=None):
        """
        記錄多個數值數據到 TensorBoard。

        Args:
            main_tag (str): 主標籤 (例如 'Metrics')。
            tag_scalar_dict (dict): 包含多個標籤和數值的字典。
            global_step (int, optional): 全局步數。
        """
        if self.enable_tensorboard:
            self.writer.add_scalars(main_tag, tag_scalar_dict, global_step)

    def log_text(self, message, level="INFO"):
        """
        記錄文字訊息到標準輸出。

        Args:
            message (str): 要記錄的文字訊息。
            level (str): 日誌級別 (例如 "INFO", "WARNING", "ERROR")。
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")

    def log_csv(self, data_row, header=None):
        """
        記錄一行數據到 CSV 檔案。

        Args:
            data_row (list): 要寫入 CSV 的數據行。
            header (list, optional): CSV 檔案的標頭。如果提供，只會在第一次寫入時寫入標頭。
        """
        if self.csv_writer:
            if header and self.csv_file.tell() == 0:  # 檢查檔案是否為空
                self.csv_writer.writerow(header)
            self.csv_writer.writerow(data_row)
            self.csv_file.flush() # 確保數據被寫入檔案

    def close(self):
        """
        關閉所有記錄器。
        """
        if self.enable_tensorboard:
            self.writer.close()
            print("TensorBoard writer 已關閉。")
        if self.csv_file:
            self.csv_file.close()
            print("CSV 檔案已關閉。")

if __name__ == '__main__':
    # 範例使用
    print("--- Recoder 範例使用 ---")

    # 創建一個 Recoder 實例，啟用 TensorBoard 和 CSV 記錄
    # TensorBoard 日誌將在 'runs/recoder_demo' 下
    # CSV 檔案將在 'logs/recoder_data.csv'
    recoder = Recoder(
        log_dir="runs/recoder_demo",
        csv_path="logs/recoder_data.csv",
        enable_tensorboard=True
    )

    # 記錄文字訊息
    recoder.log_text("Recoder 範例開始運行。", level="INFO")
    recoder.log_text("這是一個警告訊息。", level="WARNING")

    # 記錄數值數據到 TensorBoard
    for i in range(10):
        loss = 10 / (i + 1)
        reward = i * 0.5
        recoder.log_scalar("Loss/train", loss, global_step=i)
        recoder.log_scalar("Reward/episode", reward, global_step=i)
        recoder.log_scalars("Metrics/Combined", {'Loss': loss, 'Reward': reward}, global_step=i)
        recoder.log_text(f"Step {i}: Loss = {loss:.4f}, Reward = {reward:.2f}")

        # 記錄數據到 CSV
        if i == 0:
            recoder.log_csv(["Step", "Loss", "Reward"], header=["Step", "Loss", "Reward"])
        recoder.log_csv([i, f"{loss:.4f}", f"{reward:.2f}"])

    # 關閉記錄器
    recoder.close()
    print("--- Recoder 範例結束 ---")
    print("您可以使用 'tensorboard --logdir runs' 命令來查看 TensorBoard 日誌。")
