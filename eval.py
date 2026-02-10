import torch
import yaml
from typing import Optional

from stable_baselines3.common.vec_env import DummyVecEnv 

from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from sb3_contrib.ppo_mask import MaskablePPO

from modules.arg_parser import parse_args
from modules.network import CustomActorCriticPolicy, TransformerFeaturesExtractor, LSTMFeaturesExtractor
from modules.performance_metrics import PerformanceMetrics
from modules.params import Hyperparameters
from modules.make_env import make_env
from modules.recoder import Recoder
from modules.load_data import DataLoader

class evaluate:
    # 定義動作常量
    Sell = 0
    Buy = 1
    Hold = 2
    # 定義交易結果常量
    Fail = 0
    Success = 1
    # 定義持倉狀態常量
    ShortPosition = -1
    NoPosition = 0
    BuyPosition = 1

    def __init__(self, hp: Hyperparameters, data: Optional[tuple] = None):
        self.hp = hp
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.recorder = Recoder(self.hp)

        # --- 1. 資料載入與預處理 ---
        if data:
            # 如果外部傳入了資料，直接使用
            self.recorder.log_text("使用外部傳入的已載入數據。")
            train_datas, valid_datas, test_datas = data
        else:
            self.recorder.log_text("未提供外部數據...")
            raise ValueError("未提供外部數據")
        
        # 載入模型設定檔
        with open('modules/Fit_Model.yaml', 'r') as f:
            fit_model_config = yaml.safe_load(f)
            
        # 根據 hp.fit_model 找到對應的設定
        config = next((item for item in fit_model_config['fit_model'] if item['Design_for'] == hp.fit_model), None)
        if config is None:
            raise ValueError(f"Fit_Model.yaml 中找不到 {hp.fit_model} 的設定")

        self.train_datas = train_datas 
        self.valid_datas = valid_datas
        self.test_datas = test_datas # 保存測試數據供 evaluate 方法使用

        if self.hp.mode != "evaluate":
            self.recorder.log_text("僅在評估模式下執行獨立評估。")
            return {}

        self.eval_data_dict = self.choose_evaluate_data()
        if not self.eval_data_dict:
            self.recorder.log_text("沒有可用的測試數據進行評估。")
            return {}

        self.env = DummyVecEnv([make_env(
            datas=self.eval_data_dict, mode="eval", config=config, hp=self.hp, trainer=self,
            Sell=self.Sell, Buy=self.Buy, Hold=self.Hold, Fail=self.Fail, Success=self.Success,
            render_mode="human",
        )])

        # 根據模型類型選擇特徵提取器
        if self.hp.nn_model_type == 'Transformer':
            features_extractor_class = TransformerFeaturesExtractor
            features_extractor_kwargs = {
                "num_encoder_layers": self.hp.transformer_num_layers,
                "d_model": self.hp.transformer_hidden_dim,
                "nhead": self.hp.transformer_num_heads,
                "dim_feedforward": self.hp.transformer_dim_feedforward,
                "dropout_rate": self.hp.transformer_dropout_rate,
            }
            net_arch = dict(pi=[hp.transformer_hidden_dim]*2, vf=[hp.transformer_hidden_dim]*2)
        elif self.hp.nn_model_type == 'LSTM':
            features_extractor_class = LSTMFeaturesExtractor
            features_extractor_kwargs = {
                "hidden_size": self.hp.lstm_hidden_size,
                "num_layers": self.hp.lstm_num_layers,
                "dropout_rate": self.hp.lstm_dropout_rate,
            }
            net_arch = dict(pi=[hp.lstm_hidden_size]*2, vf=[hp.lstm_hidden_size]*2)
        else:
            raise ValueError(f"不支援的網路模型: {self.hp.nn_model_type}")
        
        policy_kwargs = {
            "features_extractor_class": features_extractor_class,
            "features_extractor_kwargs": features_extractor_kwargs,
            "net_arch": net_arch,
        }

        self.model = MaskablePPO(
            CustomActorCriticPolicy,
            self.env,
            learning_rate=self.hp.learning_rate,
            n_steps=self.hp.n_steps,
            batch_size=self.hp.batch_size,
            n_epochs=self.hp.n_epochs,
            gamma=self.hp.gamma,
            gae_lambda=self.hp.gae_lambda,
            clip_range=self.hp.clip_range,
            ent_coef=self.hp.ent_coef,
            vf_coef=self.hp.vf_coef,
            max_grad_norm=self.hp.max_grad_norm,
            tensorboard_log=self.hp.tensorboard_log_dir,
            policy_kwargs=policy_kwargs,
            verbose=0,
            device=self.device,
            seed=self.hp.seed,
        )

        # 如果提供了模型路徑，則載入模型
        if self.hp.model_path:
            self.model.load(self.hp.model_path, device=self.device)
            self.recorder.log_text(f"已載入模型: {self.hp.model_path}")
        elif self.hp.mode == "evaluate":
            self.recorder.log_text("警告: 評估模式未提供模型路徑。")
        
        # 在環境創建後初始化 PerformanceMetrics
        self.performance_metrics = PerformanceMetrics(
            initial_cash=self.hp.initial_balance,
            hyperparameters=self.hp,
            Buy=self.Buy, Sell=self.Sell, Hold=self.Hold,
        )

    def evaluate_policy(self,
        symbol: str,
        deterministic: bool = True,
        use_masking: bool = True,
    ) -> tuple[float, float] | tuple[list[float], list[int]]:
        """
        Runs policy for ``n_eval_episodes`` episodes and returns average reward.
        If a vector env is passed in, this divides the episodes to evaluate onto the
        different elements of the vector env. This static division of work is done to
        remove bias. See https://github.com/DLR-RM/stable-baselines3/issues/402 for more
        details and discussion.

        """

        if use_masking and not is_masking_supported(self.env):
            raise ValueError("Environment does not support action masking. Consider using ActionMasker wrapper")

        is_monitor_wrapped = False

        observations = self.env.reset()
        while True:
            if use_masking:
                action_masks = get_action_masks(self.env)
                actions, state = self.model.predict(
                    observations, 
                    deterministic=deterministic,
                    action_masks=action_masks,
                )
            else:
                actions, states = self.model.predict(
                    observations,  
                    deterministic=deterministic,
                )
            observations, rewards, dones, infos = self.env.step(actions)
        
            if dones:
                info = infos[0]
                trade_log = info.get('final_trade_log', [])
                portfolio_value_history = info.get('final_portfolio_value_history', [])
                dates = info.get('final_dates', None)
                if trade_log and portfolio_value_history and dates is not None:
                    metrics = self.performance_metrics.calculate_metrics(
                        trade_log=trade_log,
                        portfolio_value_history=portfolio_value_history
                    )
                    print(f"--- Metrics for {symbol} ---")

                    for key, values in metrics.items():
                        if isinstance(metrics[key], (int, float)):
                            print(f"{key}: ={values:.3f}")
                break

    def choose_evaluate_data(self, ):
        if self.hp.evaluate_data == 'train':
            return self.train_datas
        elif self.hp.evaluate_data == 'validate':
            return self.valid_datas
        elif self.hp.evaluate_data == 'test':
            return self.test_datas
        else:
            raise ValueError(f"不支援的模式: {self.hp.evaluate_data}")

    def eval(self,):
        

        for episode, symbol in enumerate(self.eval_data_dict):
            self.env.env_method("set_active_data", symbol)

            self.evaluate_policy(
                symbol=symbol,
                deterministic=True,
                use_masking=True,
            )

        self.recorder.log_text("評估完成。")
        self.recorder.close()
        return {}

if __name__ == "__main__":
    
    # 1. 解析命令行參數
    args = parse_args()

    # 2. 載入超參數 (從 args 創建 Hyperparameters 實例)
    hp = Hyperparameters.from_args(args)
    print("超參數載入完成。")
    data_loader = DataLoader(hp)
    datas = data_loader.prepare_all_data(hp.symbols)

    eval = evaluate(hp, data=datas)
    eval.eval()