from stable_baselines3.common.callbacks import EvalCallback

class DynamicDataEvalCallback(EvalCallback):
    """
    自定義的 EvalCallback，支援在評估前動態更新評估環境的數據。
    需要傳入 Trainer 實例以訪問數據更新方法。
    """
    def __init__(self, trainer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trainer = trainer

    def _on_step(self) -> bool:
        """
        在每個訓練步驟後調用，如果達到評估頻率，則更新評估環境數據並進行評估。
        """
        # 檢查是否達到評估頻率
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # 從 Trainer 獲取當前的驗證數據
            if hasattr(self.trainer, 'current_valid_data') and self.trainer.current_valid_data is not None:
                # 更新評估環境的數據
                self.trainer._update_env_data(self.eval_env, self.trainer.current_valid_data)
        return super()._on_step()
