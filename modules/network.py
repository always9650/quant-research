import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Type, Union, Dict, List, Optional

import gymnasium as gym
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.distributions import CategoricalDistribution, DiagGaussianDistribution
from stable_baselines3.common.utils import get_device
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    

class PositionalEncoding(nn.Module):
    """
    為 Transformer 序列輸入添加位置編碼。
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): 輸入張量 (batch_size, sequence_length, d_model)。
        Returns:
            torch.Tensor: 添加位置編碼後的張量。
        """
        x = x + self.pe[:, :x.size(1)]
        return x

class TransformerFeaturesExtractor(BaseFeaturesExtractor):
    """
    基於 Transformer 架構的特徵提取器。

    適用於處理序列數據，例如時間序列特徵。
    輸入形狀為 (batch_size, n_step, feature_dim)。
    """
    def __init__(self, observation_space: gym.Space, num_encoder_layers: int = 6,
                 d_model: int = 256, nhead: int = 8, dim_feedforward: int = 512, dropout_rate: float = 0.1):
        """
        初始化 Transformer 特徵提取器。

        Args:
            observation_space (gym.Space): 環境的觀察空間。預期為 Box 空間，形狀為 (n_step, feature_dim)。
            num_encoder_layers (int): Transformer 編碼器層的數量。
            d_model (int): 模型中的特徵維度。
            nhead (int): 多頭注意力機制中的頭數。
            dim_feedforward (int): 前饋網路的隱藏層維度。
            dropout_rate (float): Dropout 層的丟棄機率。
        """
        super().__init__(observation_space, features_dim=d_model) # features_dim 是最終輸出的特徵維度

        assert isinstance(observation_space, gym.spaces.Box), \
            "TransformerFeaturesExtractor 僅支持 Box 觀察空間。"
        assert len(observation_space.shape) == 2, \
            "觀察空間形狀應為 (n_step, feature_dim)。"

        n_step, feature_dim = observation_space.shape
        self.n_step = n_step
        self.feature_dim = feature_dim
        self.d_model = d_model

        # 將每個時間步的 feature_dim 映射到 d_model
        self.input_projection = nn.Linear(feature_dim, d_model)
        
        # 位置編碼
        self.positional_encoding = PositionalEncoding(d_model, max_len=n_step)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout_rate, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        前向傳播。

        Args:
            observations (torch.Tensor): 輸入觀察張量 (batch_size, n_step, feature_dim)。

        Returns:
            torch.Tensor: 提取的特徵向量 (batch_size, d_model)。
        """
        # 將 feature_dim 映射到 d_model
        x = self.input_projection(observations) # (batch_size, n_step, d_model)
        
        # 添加位置編碼
        x = self.positional_encoding(x) # (batch_size, n_step, d_model)

        # 傳遞給 Transformer 編碼器
        transformer_output = self.transformer_encoder(x) # (batch_size, n_step, d_model)
        
        # 對序列維度進行平均池化，將 (batch_size, n_step, d_model) 轉換為 (batch_size, d_model)
        # 這樣可以匯總所有時間步的資訊
        output_features = transformer_output.mean(dim=1) # (batch_size, d_model)

        return output_features

class LSTMFeaturesExtractor(BaseFeaturesExtractor):
    """
    基於 LSTM 架構的特徵提取器。

    適用於處理序列數據，作為一個比 Transformer 更簡單的基準模型。
    輸入形狀為 (batch_size, n_step, feature_dim)。
    """
    def __init__(self, observation_space: gym.Space, 
                 hidden_size: int = 256, num_layers: int = 2, dropout_rate: float = 0.2):
        """
        初始化 LSTM 特徵提取器。

        Args:
            observation_space (gym.Space): 環境的觀察空間。預期為 Box 空間，形狀為 (n_step, feature_dim)。
            hidden_size (int): LSTM 隱藏層的大小。
            num_layers (int): LSTM 層的數量。
            dropout_rate (float): Dropout 層的丟棄機率。
        """
        super().__init__(observation_space, features_dim=hidden_size) # features_dim 是最終輸出的特徵維度

        assert isinstance(observation_space, gym.spaces.Box), \
            "LSTMFeaturesExtractor 僅支持 Box 觀察空間。"
        assert len(observation_space.shape) == 2, \
            "觀察空間形狀應為 (n_step, feature_dim)。"

        n_step, feature_dim = observation_space.shape
        self.n_step = n_step
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True, # 輸入形狀為 (batch, seq, feature)
            dropout=dropout_rate if num_layers > 1 else 0 # 僅在多層 LSTM 中使用 dropout
        )
        
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """
        前向傳播。

        Args:
            observations (torch.Tensor): 輸入觀察張量 (batch_size, n_step, feature_dim)。

        Returns:
            torch.Tensor: 提取的特徵向量 (batch_size, hidden_size)。
        """
        # LSTM 輸出包含 (output, (h_n, c_n))
        # output 形狀: (batch_size, n_step, hidden_size)
        # h_n 形狀: (num_layers, batch_size, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(observations)

        # 我們使用最後一個時間步的隱藏狀態 h_n 的最後一層來做決策
        # h_n[-1] 的形狀是 (batch_size, hidden_size)
        last_hidden_state = h_n[-1]
        
        # 應用 Dropout
        last_hidden_state = self.dropout(last_hidden_state)

        return last_hidden_state

class CustomActorCriticPolicy(MaskableActorCriticPolicy):
    """
    自定義的 Actor-Critic 策略，使用 Transformer 或 LSTM 作為特徵提取器。

    Args:
        observation_space (gym.spaces.Space): 環境的觀察空間。
        action_space (gym.spaces.Space): 環境的動作空間。
        lr_schedule (Callable[[float], float]): 學習率調度函數。
        net_arch (Optional[List[Union[int, Dict[str, List[int]]]]]): 策略和價值網路的架構。
        activation_fn (Type[nn.Module]): 激活函數。
        ortho_init (bool): 是否使用正交初始化。
        use_sde (bool): 是否使用狀態相關探索。
        log_std_init (float): 初始對數標準差 (僅用於連續動作空間)。
        features_extractor_class (Type[BaseFeaturesExtractor]): 特徵提取器類。
        features_extractor_kwargs (Optional[Dict[str, Any]]): 特徵提取器類的關鍵字參數。
        share_features_extractor (bool): 策略和價值網路是否共享特徵提取器。
        normalize_images (bool): 是否將圖像觀察歸一化到 [0, 1]。
        optimizer_class (Type[torch.optim.Optimizer]): 優化器類。
        optimizer_kwargs (Optional[Dict[str, Any]]): 優化器類的關鍵字參數。
        squash_output (bool): 是否將連續動作空間的輸出壓縮到 [-1, 1]。
        full_std (bool): 是否使用完整的標準差向量 (僅用於連續動作空間)。
        use_expln (bool): 是否使用 exp(log_std) 而不是 softplus(log_std) (僅用於連續動作空間)。
        clip_std (float): 裁剪標準差 (僅用於連續動作空間)。
        device (Union[torch.device, str]): 設備 (cpu, cuda, cuda:0, ...)。
    """

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule,
        net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        ortho_init: bool = True,
        use_sde: bool = False,
        log_std_init: float = 0.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = TransformerFeaturesExtractor,
        features_extractor_kwargs: Optional[Dict[str, any]] = None,
        share_features_extractor: bool = True,
        normalize_images: bool = False,
        optimizer_class: Type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, any]] = None,
        squash_output: bool = False,
        full_std: bool = True,
        use_expln: bool = False,
        clip_std: float = -1,
        device: Union[torch.device, str] = "auto",
    ):
        if net_arch is None:
            net_arch = [dict(pi=[64, 64], vf=[64, 64])]

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            ortho_init,
            use_sde,
            log_std_init,
            features_extractor_class,
            features_extractor_kwargs,
            share_features_extractor,
            normalize_images,
            optimizer_class,
            optimizer_kwargs,
            squash_output,
            full_std,
            use_expln,
            clip_std,
            device,
        )
        # 確保動作空間是離散的，因為我們的網路設計是針對離散動作
        if isinstance(action_space, gym.spaces.Discrete):
            self.action_dist = CategoricalDistribution(action_space.n)
        elif isinstance(action_space, gym.spaces.Box):
            # 如果是連續動作空間，可以使用 DiagGaussianDistribution
            self.action_dist = DiagGaussianDistribution(action_space.shape[0])
        else:
            raise NotImplementedError("不支持的動作空間類型")

    def forward(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向傳播方法，返回動作、價值和對數機率。

        Args:
            obs (torch.Tensor): 觀察張量。
            deterministic (bool): 是否使用確定性動作。

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 動作、價值和對數機率。
        """
        # 提取特徵
        features = self.extract_features(obs, self.features_extractor)
        
        # 獲取策略和價值輸出
        latent_pi, latent_vf = self.mlp_extractor(features)

        # 創建動作分佈
        distribution = self._get_action_dist_from_latent(latent_pi)
        
        # 採樣動作
        actions = distribution.get_actions(deterministic=deterministic)
        
        # 計算對數機率
        log_prob = distribution.log_prob(actions)
        
        # 計算價值
        values = self.value_net(latent_vf)

        return actions, values, log_prob

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor) -> Union[CategoricalDistribution, DiagGaussianDistribution]:
        """
        從策略潛在表示中獲取動作分佈。
        """
        if isinstance(self.action_space, gym.spaces.Discrete):
            return self.action_dist.proba_distribution_from_latent(latent_pi)
        elif isinstance(self.action_space, gym.spaces.Box):
            return self.action_dist.proba_distribution_from_latent(latent_pi, self.log_std)
        else:
            raise NotImplementedError("不支持的動作空間類型")

    def _predict(self, observation: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        預測動作。
        """
        actions, _, _ = self.forward(observation, deterministic)
        return actions

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        評估給定動作的價值和對數機率。
        """
        features = self.extract_features(obs, self.features_extractor)
        latent_pi, latent_vf = self.mlp_extractor(features)
        
        distribution = self._get_action_dist_from_latent(latent_pi)
        
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        
        return values, log_prob, distribution.entropy()

# 範例使用
if __name__ == "__main__":
    # 模擬觀察空間和動作空間
    n_step = 10
    feature_dim = 5
    num_actions = 3
    observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(n_step, feature_dim), dtype=torch.float32)
    action_space = gym.spaces.Discrete(num_actions)

    # 測試 TransformerFeaturesExtractor 和 CustomActorCriticPolicy
    print("\n--- 測試 TransformerFeaturesExtractor 和 CustomActorCriticPolicy ---")
    
    # 創建 Transformer 特徵提取器實例
    transformer_features_extractor_kwargs = {
        "num_encoder_layers": 2,
        "d_model": 128,
        "nhead": 4,
        "dim_feedforward": 256,
        "dropout_rate": 0.1,
    }
    
    # 創建 CustomActorCriticPolicy 實例，使用 TransformerFeaturesExtractor
    transformer_policy = CustomActorCriticPolicy(
        observation_space=observation_space,
        action_space=action_space,
        lr_schedule=lambda _: 1e-3, # 模擬學習率調度
        features_extractor_class=TransformerFeaturesExtractor,
        features_extractor_kwargs=transformer_features_extractor_kwargs,
        net_arch=[dict(pi=[64, 64], vf=[64, 64])] # 策略和價值網路的 MLP 層
    )

    dummy_obs_transformer = torch.randn(1, n_step, feature_dim)
    actions_trans, values_trans, log_prob_trans = transformer_policy.forward(dummy_obs_transformer)
    print(f"Transformer 策略動作形狀: {actions_trans.shape}")
    print(f"Transformer 狀態價值形狀: {values_trans.shape}")
    print(f"Transformer 對數機率形狀: {log_prob_trans.shape}")
    assert actions_trans.shape == (1,) # 離散動作通常是 (batch_size,)
    assert values_trans.shape == (1, 1)
    assert log_prob_trans.shape == (1,)

    # 測試批次輸入
    print("\n--- 測試 Transformer 批次輸入 ---")
    batch_size = 4
    dummy_batch_obs_transformer = torch.randn(batch_size, n_step, feature_dim)
    actions_batch_trans, values_batch_trans, log_prob_batch_trans = transformer_policy.forward(dummy_batch_obs_transformer)
    print(f"Transformer 批次策略動作形狀: {actions_batch_trans.shape}")
    print(f"Transformer 批次狀態價值形狀: {values_batch_trans.shape}")
    print(f"Transformer 批次對數機率形狀: {log_prob_batch_trans.shape}")
    assert actions_batch_trans.shape == (batch_size,)
    assert values_batch_trans.shape == (batch_size, 1)
    assert log_prob_batch_trans.shape == (batch_size,)

    # 測試 LSTMFeaturesExtractor 和 CustomActorCriticPolicy
    print("\n--- 測試 LSTMFeaturesExtractor 和 CustomActorCriticPolicy ---")

    # 創建 LSTM 特徵提取器實例
    lstm_features_extractor_kwargs = {
        "hidden_size": 256,
        "num_layers": 2,
        "dropout_rate": 0.2,
    }

    # 創建 CustomActorCriticPolicy 實例，使用 LSTMFeaturesExtractor
    lstm_policy = CustomActorCriticPolicy(
        observation_space=observation_space,
        action_space=action_space,
        lr_schedule=lambda _: 1e-3, # 模擬學習率調度
        features_extractor_class=LSTMFeaturesExtractor,
        features_extractor_kwargs=lstm_features_extractor_kwargs,
        net_arch=[dict(pi=[64, 64], vf=[64, 64])] # 策略和價值網路的 MLP 層
    )

    dummy_obs_lstm = torch.randn(1, n_step, feature_dim)
    actions_lstm, values_lstm, log_prob_lstm = lstm_policy.forward(dummy_obs_lstm)
    print(f"LSTM 策略動作形狀: {actions_lstm.shape}")
    print(f"LSTM 狀態價值形狀: {values_lstm.shape}")
    print(f"LSTM 對數機率形狀: {log_prob_lstm.shape}")
    assert actions_lstm.shape == (1,)
    assert values_lstm.shape == (1, 1)
    assert log_prob_lstm.shape == (1,)

    # 測試批次輸入
    print("\n--- 測試 LSTM 批次輸入 ---")
    dummy_batch_obs_lstm = torch.randn(batch_size, n_step, feature_dim)
    actions_batch_lstm, values_batch_lstm, log_prob_batch_lstm = lstm_policy.forward(dummy_batch_obs_lstm)
    print(f"LSTM 批次策略動作形狀: {actions_batch_lstm.shape}")
    print(f"LSTM 批次狀態價值形狀: {values_batch_lstm.shape}")
    print(f"LSTM 批次對數機率形狀: {log_prob_batch_lstm.shape}")
    assert actions_batch_lstm.shape == (batch_size,)
    assert values_batch_lstm.shape == (batch_size, 1)
    assert log_prob_batch_lstm.shape == (batch_size,)
